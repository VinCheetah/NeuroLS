"""Execution engines for Local Search in NeuroLS.

Provides BatchedRunner (high-throughput vectorized GPU/CPU execution supporting
multiple instances, restarts, and multi-agent groups) and TraditionalRunner
(step-by-step single-agent inspection and debugging).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import torch

from neurols.core.device import resolve_device
from neurols.core.group import GroupConfig, GroupContext
from neurols.core.problem import BatchedProblem
from neurols.core.trajectory import Trajectory
from neurols.strategies.base import BaseStrategy
from neurols.types import DeviceType, SeedType, StepRecord, StoppingCriteria, TerminationReason


class BatchedRunner:
    """High-throughput vectorized local search runner.

    Coordinates batched rollouts across arbitrary combinations of:
    - Multiple problem instances (MultiNKLandscape or single instance)
    - Multiple independent restarts (different initial search states)
    - Multi-agent groups (groups of M agents sharing context on each instance & restart)
    - Precise and combinable stopping conditions (steps, time, evaluations/budget, stagnation).
    """

    def __init__(
        self,
        problem: BatchedProblem,
        strategy: BaseStrategy,
        max_steps: int | None = None,
        stopping_criteria: StoppingCriteria | None = None,
        group_config: GroupConfig | None = None,
        record_history: bool = True,
        record_states: bool = False,
        device: DeviceType | None = None,
    ) -> None:
        if device is None:
            self.device = problem.device
            self.problem = problem
        else:
            self.device = resolve_device(device)
            self.problem = problem.to(self.device)
        self.strategy = strategy

        if stopping_criteria is not None:
            self.stopping_criteria = stopping_criteria
        elif max_steps is not None:
            self.stopping_criteria = StoppingCriteria(max_steps=max_steps)
        else:
            self.stopping_criteria = StoppingCriteria(max_steps=200)

        self.max_steps = (
            self.stopping_criteria.max_steps
            if self.stopping_criteria.max_steps is not None
            else 1000000
        )
        self.group_config = group_config or GroupConfig(n_agents=1)
        self.record_history = record_history
        self.record_states = record_states

    def run(
        self,
        n_instances: int = 1,
        n_restarts: int = 1,
        initial_states: torch.Tensor | None = None,
        seed: SeedType = None,
        callback: Callable[[int, float, float, float], None] | None = None,
    ) -> Trajectory:
        """Execute batched local search rollout.

        Total batch size: B = n_instances * n_restarts * n_agents.

        Args:
            n_instances: Number of distinct problem instances in parallel.
            n_restarts: Number of independent restarts per instance.
            initial_states: Optional pre-sampled starting states of shape (B, N).
            seed: Optional seed for RNG and trajectory sampling.
            callback: Optional hook called per step: callback(step, mean_fit, best_fit, diversity).

        Returns:
            Trajectory containing initial, final, and best states, fitness curves, and diagnostics.
        """
        start_time = time.perf_counter()
        n_agents = self.group_config.n_agents
        total_batch_size = n_instances * n_restarts * n_agents
        N = self.problem.dimension

        # RNG generator
        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)

        # 1. Sample or validate initial states
        if initial_states is not None:
            states = initial_states.to(self.device)
            if states.shape[0] != total_batch_size:
                # Attempt to infer n_restarts from provided initial states
                per_inst = n_instances * n_agents
                if states.shape[0] % per_inst == 0:
                    n_restarts = states.shape[0] // per_inst
                    total_batch_size = states.shape[0]
                else:
                    raise ValueError(
                        f"Expected initial_states shape ({total_batch_size}, {N}), got {states.shape}"
                    )
            if states.shape != (total_batch_size, N):
                raise ValueError(
                    f"Expected initial_states shape ({total_batch_size}, {N}), got {states.shape}"
                )
        else:
            states = self.problem.sample_initial_states((total_batch_size,), generator=gen)

        # 2. Evaluate starting fitness
        current_fitness = self.problem.evaluate(states)  # (B,)
        best_fitness = current_fitness.clone()
        best_states = states.clone()

        # 3. Setup multi-agent group context
        group_ctx = GroupContext(
            config=self.group_config,
            n_instances=n_instances,
            n_restarts=n_restarts,
            device=self.device,
        )

        # Reset strategy
        self.strategy.reset(batch_size=total_batch_size, device=self.device, seed=seed)

        # Tracking arrays
        steps_taken = torch.zeros(total_batch_size, dtype=torch.int64, device=self.device)
        active_mask = torch.ones(total_batch_size, dtype=torch.bool, device=self.device)

        mean_fit_history: list[float] = [float(current_fitness.mean().item())]
        best_fit_history: list[float] = [float(best_fitness.max().item())]
        diversity_history: list[float] = []
        step_records: list[StepRecord] = []

        initial_states_saved = states.clone()
        initial_fitness_saved = current_fitness.clone()

        total_evaluations = total_batch_size
        stagnation_steps = 0
        prev_best_overall = float(best_fitness.max().item())
        termination_reason: str = TerminationReason.MAX_STEPS.value

        # 4. Local Search Iteration Loop
        for step in range(self.max_steps):
            elapsed = time.perf_counter() - start_time
            best_fit = float(best_fitness.max().item())
            mean_fit = float(current_fitness.mean().item())

            # Check combined stopping criteria
            should_stop, stop_reason = self.stopping_criteria.check(
                step=step,
                evaluations=total_evaluations,
                elapsed_seconds=elapsed,
                best_fitness=best_fit,
                stagnation_steps=stagnation_steps,
            )
            if should_stop and stop_reason is not None:
                termination_reason = stop_reason.value
                break

            if not active_mask.any():
                termination_reason = TerminationReason.LOCAL_OPTIMUM.value
                break

            # Compute group metrics
            group_metrics = group_ctx.update(
                states=states,
                current_fitness=current_fitness,
                best_fitness=best_fitness,
                best_states=best_states,
            )
            if n_agents > 1:
                diversity_history.append(group_metrics.group_diversity)

            # Compute neighborhood deltas (N evaluations per active batch member)
            deltas = self.problem.get_neighborhood_deltas(states)  # (B, N)
            total_evaluations += total_batch_size * N

            # Strategy selects move
            move_res = self.strategy.select_move(
                states=states,
                deltas=deltas,
                current_fitness=current_fitness,
                best_fitness=best_fitness,
                group_context=group_ctx,
                group_metrics=group_metrics,
                step=step,
            )

            chosen_moves = move_res.chosen_moves  # (B,)
            if move_res.stop_mask is not None:
                active_mask &= ~move_res.stop_mask

            # Compute neighbor rank of chosen moves (set -1 for inactive / invalid moves)
            valid_idx = chosen_moves.clamp(min=0, max=N - 1).unsqueeze(1)
            chosen_deltas = deltas.gather(1, valid_idx).squeeze(1)
            action_ranks = (deltas > chosen_deltas.unsqueeze(1)).sum(dim=1)
            action_ranks = torch.where((chosen_moves >= 0) & active_mask, action_ranks, -1)

            # Keep pre-move states snapshot if record_states is enabled
            pre_move_states = states.clone() if self.record_states else None

            # Apply moves only for active agents with valid move index (>= 0)
            valid_moves = (chosen_moves >= 0) & active_mask
            prev_fitness = current_fitness.clone()

            if valid_moves.any():
                new_states = self.problem.apply_moves(states, chosen_moves)
                # Update states only where valid_moves is True
                states = torch.where(valid_moves.unsqueeze(1), new_states, states)

                # Re-evaluate fitness
                new_fitness = self.problem.evaluate(states)
                total_evaluations += int(valid_moves.sum().item())
                current_fitness = torch.where(valid_moves, new_fitness, current_fitness)

                # Update best so far
                improved = current_fitness > best_fitness
                if improved.any():
                    best_fitness = torch.where(improved, current_fitness, best_fitness)
                    best_states = torch.where(improved.unsqueeze(1), states, best_states)

            # Steps taken tracking
            steps_taken[active_mask] += 1

            # Metric recording
            delta_fit = current_fitness - prev_fitness
            mean_fit = float(current_fitness.mean().item())
            best_fit = float(best_fitness.max().item())
            mean_fit_history.append(mean_fit)
            best_fit_history.append(best_fit)

            # Stagnation tracking: reset if batch best improved or if any active agent improved
            any_active_improved = (
                (delta_fit > 1e-6)[active_mask].any().item() if active_mask.any() else False
            )
            if any_active_improved or best_fit > prev_best_overall + 1e-6:
                stagnation_steps = 0
                prev_best_overall = max(prev_best_overall, best_fit)
            else:
                stagnation_steps += 1

            if self.record_history:
                step_records.append(
                    StepRecord(
                        step=step,
                        current_fitness=current_fitness.clone(),
                        best_fitness=best_fitness.clone(),
                        chosen_moves=chosen_moves.clone(),
                        delta_fitness=delta_fit.clone(),
                        group_diversity=torch.tensor(
                            group_metrics.group_diversity, device=self.device
                        ),
                        states=pre_move_states,
                        action_ranks=action_ranks.clone(),
                    )
                )

            if callback is not None:
                callback(step, mean_fit, best_fit, group_metrics.group_diversity)

        elapsed = time.perf_counter() - start_time

        return Trajectory(
            batch_size=total_batch_size,
            dimension=N,
            max_steps=self.max_steps,
            initial_states=initial_states_saved,
            final_states=states,
            best_states=best_states,
            initial_fitness=initial_fitness_saved,
            final_fitness=current_fitness,
            best_fitness=best_fitness,
            steps_taken=steps_taken,
            termination_reason=termination_reason,
            total_evaluations=total_evaluations,
            elapsed_seconds=elapsed,
            step_history=step_records,
            mean_fitness_history=mean_fit_history,
            best_fitness_history=best_fit_history,
            diversity_history=diversity_history,
            metadata={
                "strategy": self.strategy.name,
                "n_agents": n_agents,
                "share_info": self.group_config.share_info,
                "hyperparameters": self.strategy.hyperparameters,
                "elapsed_seconds": elapsed,
                "steps_per_second": (total_batch_size * max(steps_taken.float().mean().item(), 1.0))
                / max(elapsed, 1e-6),
            },
        )


class TraditionalRunner:
    """Sequential step-by-step local search runner for single instances and debugging.

    Provides a clean, transparent interface without batching overhead, ideal
    for inspecting individual trajectory steps, intermediate state transitions,
    and testing custom heuristics.
    """

    def __init__(
        self,
        problem: BatchedProblem,
        strategy: BaseStrategy,
        stopping_criteria: StoppingCriteria | None = None,
        device: DeviceType | None = None,
    ) -> None:
        if device is None:
            self.device = problem.device
            self.problem = problem
        else:
            self.device = resolve_device(device)
            self.problem = problem.to(self.device)
        self.strategy = strategy
        self.stopping_criteria = stopping_criteria or StoppingCriteria(max_steps=200)
        self.state: torch.Tensor | None = None
        self.fitness: float = 0.0
        self.best_fitness: float = 0.0
        self.best_state: torch.Tensor | None = None
        self.step_idx: int = 0
        self.total_evaluations: int = 0
        self.start_time: float = 0.0

    def reset(self, initial_state: torch.Tensor | None = None, seed: SeedType = None) -> float:
        """Reset runner to initial state."""
        self.strategy.reset(batch_size=1, device=self.device, seed=seed)
        if initial_state is not None:
            self.state = initial_state.to(self.device).view(1, -1)
        else:
            self.state = self.problem.sample_initial_states((1,))
        fit_tensor = self.problem.evaluate(self.state)
        self.fitness = float(fit_tensor.item())
        self.best_fitness = self.fitness
        self.best_state = self.state.clone()
        self.step_idx = 0
        self.total_evaluations = 1
        self.start_time = time.perf_counter()
        return self.fitness

    def step(self) -> StepRecord:
        """Execute a single local search transition."""
        if self.state is None:
            self.reset()
        assert self.state is not None

        deltas = self.problem.get_neighborhood_deltas(self.state)
        self.total_evaluations += self.problem.neighborhood_size
        curr_fit_t = torch.tensor([self.fitness], device=self.device)
        best_fit_t = torch.tensor([self.best_fitness], device=self.device)

        move_res = self.strategy.select_move(
            states=self.state,
            deltas=deltas,
            current_fitness=curr_fit_t,
            best_fitness=best_fit_t,
            step=self.step_idx,
        )

        chosen = int(move_res.chosen_moves[0].item())
        delta_val = float(deltas[0, chosen].item()) if chosen >= 0 else 0.0

        if chosen >= 0 and not (move_res.stop_mask is not None and move_res.stop_mask[0].item()):
            self.state = self.problem.apply_moves(self.state, move_res.chosen_moves)
            self.fitness = float(self.problem.evaluate(self.state).item())
            self.total_evaluations += 1
            if self.fitness > self.best_fitness:
                self.best_fitness = self.fitness
                self.best_state = self.state.clone()

        record = StepRecord(
            step=self.step_idx,
            current_fitness=torch.tensor([self.fitness], device=self.device),
            best_fitness=torch.tensor([self.best_fitness], device=self.device),
            chosen_moves=move_res.chosen_moves,
            delta_fitness=torch.tensor([delta_val], device=self.device),
        )
        self.step_idx += 1
        return record
