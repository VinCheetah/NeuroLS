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
        problem_n_instances = int(getattr(self.problem, "n_instances", 1))
        if n_instances == 1 and problem_n_instances > 1:
            n_instances = problem_n_instances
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

        # Reset strategy and align step budget for time-normalized features
        prev_strategy_max_steps = getattr(self.strategy, "max_steps", None)
        has_strategy_max_steps = hasattr(self.strategy, "max_steps")
        if has_strategy_max_steps and self.stopping_criteria.max_steps is not None:
            self.strategy.max_steps = self.stopping_criteria.max_steps

        self.strategy.reset(batch_size=total_batch_size, device=self.device, seed=seed)

        # Tracking arrays
        n_groups = max(n_instances * n_restarts, 1)
        steps_taken = torch.zeros(total_batch_size, dtype=torch.int64, device=self.device)
        active_mask = torch.ones(total_batch_size, dtype=torch.bool, device=self.device)

        init_group_best_mean = float(
            best_fitness.view(n_groups, n_agents).max(dim=-1).values.mean().item()
        )
        mean_fit_history: list[float] = [float(current_fitness.mean().item())]
        best_fit_history: list[float] = [float(best_fitness.max().item())]
        mean_best_fit_history: list[float] = [init_group_best_mean]
        diversity_history: list[float] = []
        step_records: list[StepRecord] = []

        initial_states_saved = states.clone()
        initial_fitness_saved = current_fitness.clone()

        total_evaluations = total_batch_size
        evaluations_per_group = n_agents
        stagnation_steps = 0
        prev_best_overall = float(best_fitness.max().item())
        termination_reason: str = TerminationReason.MAX_STEPS.value

        need_target_check = self.stopping_criteria.target_fitness is not None
        need_stagnation_check = self.stopping_criteria.max_stagnation_steps is not None
        need_step_stats = self.record_history or callback is not None
        need_group_metrics = n_agents > 1 and (
            (self.strategy.uses_group_information and self.group_config.share_info)
            or self.record_history
            or callback is not None
        )

        # 4. Local Search Iteration Loop
        try:
            for step in range(self.max_steps):
                elapsed = time.perf_counter() - start_time
                best_fit_for_check = (
                    float(best_fitness.max().item()) if need_target_check else prev_best_overall
                )

                # Check combined stopping criteria (evaluation budget is per group/restart)
                should_stop, stop_reason = self.stopping_criteria.check(
                    step=step,
                    evaluations=evaluations_per_group,
                    elapsed_seconds=elapsed,
                    best_fitness=best_fit_for_check,
                    stagnation_steps=stagnation_steps,
                )
                if should_stop and stop_reason is not None:
                    termination_reason = stop_reason.value
                    break

                if not active_mask.any():
                    termination_reason = TerminationReason.LOCAL_OPTIMUM.value
                    break

                # Compute group metrics only when needed
                if need_group_metrics:
                    group_metrics = group_ctx.update(
                        states=states,
                        current_fitness=current_fitness,
                        best_fitness=best_fitness,
                        best_states=best_states,
                    )
                    diversity_val = group_metrics.group_diversity
                    if self.record_history:
                        diversity_history.append(diversity_val)
                else:
                    group_metrics = None
                    diversity_val = 0.0

                # Compute neighborhood deltas (only charge active agents)
                deltas = self.problem.get_neighborhood_deltas(states)  # (B, N)
                active_count = int(active_mask.sum().item())
                step_evals = active_count * N
                total_evaluations += step_evals
                evaluations_per_group = int(round(total_evaluations / n_groups))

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

                if self.record_history:
                    # Compute neighbor rank of chosen moves (set -1 for inactive / invalid moves)
                    valid_idx = chosen_moves.clamp(min=0, max=N - 1).unsqueeze(1)
                    chosen_deltas = deltas.gather(1, valid_idx).squeeze(1)
                    action_ranks = (deltas > chosen_deltas.unsqueeze(1)).sum(dim=1)
                    action_ranks = torch.where((chosen_moves >= 0) & active_mask, action_ranks, -1)
                    pre_move_states = states.clone() if self.record_states else None
                else:
                    action_ranks = None
                    pre_move_states = None

                # Apply moves only for active agents with valid move index (>= 0)
                valid_moves = (chosen_moves >= 0) & active_mask
                prev_fitness = (
                    current_fitness.clone()
                    if self.record_history
                    else current_fitness
                )
                any_best_improved = False

                if valid_moves.all():
                    states = self.problem.apply_moves(states, chosen_moves)
                    current_fitness = self.problem.evaluate(states)
                    improved = current_fitness > best_fitness + 1e-12
                    if improved.any():
                        any_best_improved = True
                        best_fitness = torch.where(improved, current_fitness, best_fitness)
                        best_states = torch.where(improved.unsqueeze(1), states, best_states)
                elif valid_moves.any():
                    new_states = self.problem.apply_moves(states, chosen_moves)
                    states = torch.where(valid_moves.unsqueeze(1), new_states, states)
                    new_fitness = self.problem.evaluate(states)
                    current_fitness = torch.where(valid_moves, new_fitness, current_fitness)
                    improved = current_fitness > best_fitness + 1e-12
                    if improved.any():
                        any_best_improved = True
                        best_fitness = torch.where(improved, current_fitness, best_fitness)
                        best_states = torch.where(improved.unsqueeze(1), states, best_states)

                # Steps taken tracking
                steps_taken += active_mask.long()

                # Metric recording & stagnation tracking
                delta_fit = current_fitness - prev_fitness if self.record_history else None

                if need_step_stats:
                    mean_fit = float(current_fitness.mean().item())
                    best_fit = float(best_fitness.max().item())
                    mean_group_best = float(
                        best_fitness.view(n_groups, n_agents).max(dim=-1).values.mean().item()
                    )
                    mean_fit_history.append(mean_fit)
                    best_fit_history.append(best_fit)
                    mean_best_fit_history.append(mean_group_best)
                else:
                    mean_fit = 0.0
                    best_fit = prev_best_overall

                if need_stagnation_check:
                    if not need_step_stats:
                        best_fit = float(best_fitness.max().item())
                    if any_best_improved or best_fit > prev_best_overall + 1e-6:
                        stagnation_steps = 0
                        prev_best_overall = max(prev_best_overall, best_fit)
                    else:
                        stagnation_steps += 1

                if self.record_history and delta_fit is not None:
                    step_records.append(
                        StepRecord(
                            step=step,
                            current_fitness=current_fitness.clone(),
                            best_fitness=best_fitness.clone(),
                            chosen_moves=chosen_moves.clone(),
                            delta_fitness=delta_fit.clone(),
                            group_diversity=torch.tensor(diversity_val, device=self.device),
                            states=pre_move_states,
                            action_ranks=action_ranks.clone() if action_ranks is not None else None,
                        )
                    )

                if callback is not None:
                    callback(step, mean_fit, best_fit, diversity_val)
        finally:
            if has_strategy_max_steps:
                self.strategy.max_steps = prev_strategy_max_steps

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
            evaluations_per_group=evaluations_per_group,
            elapsed_seconds=elapsed,
            step_history=step_records,
            mean_fitness_history=mean_fit_history,
            best_fitness_history=best_fit_history,
            mean_best_fitness_history=mean_best_fit_history,
            diversity_history=diversity_history,
            metadata={
                "strategy": self.strategy.name,
                "n_instances": n_instances,
                "n_restarts": n_restarts,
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
