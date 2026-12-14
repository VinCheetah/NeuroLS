"""Trajectory tracking and run results for Local Search executions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from neurols.types import StepRecord


@dataclass
class Trajectory:
    """Complete record of a local search rollout across a batch of agents.

    Attributes:
        batch_size: Total number of agents in the batch B.
        dimension: Search space dimensionality N.
        max_steps: Total allocated step budget.
        initial_states: Starting states tensor, shape (B, N).
        final_states: Final states tensor upon completion, shape (B, N).
        best_states: Best states found by each agent, shape (B, N).
        initial_fitness: Fitness at step 0, shape (B,).
        final_fitness: Fitness at final step, shape (B,).
        best_fitness: Best fitness achieved across the run, shape (B,).
        steps_taken: Actual number of steps completed per agent, shape (B,).
        step_history: Optional detailed per-step records.
        mean_fitness_history: Evolution of batch mean fitness across steps.
        best_fitness_history: Evolution of batch best fitness across steps.
        diversity_history: Evolution of multi-agent diversity across steps.
        metadata: Additional diagnostic info (strategy name, hyperparameters, timing).
    """

    batch_size: int
    dimension: int
    max_steps: int
    initial_states: torch.Tensor
    final_states: torch.Tensor
    best_states: torch.Tensor
    initial_fitness: torch.Tensor
    final_fitness: torch.Tensor
    best_fitness: torch.Tensor
    steps_taken: torch.Tensor
    termination_reason: str = "max_steps"
    total_evaluations: int = 0
    evaluations_per_group: int = 0
    elapsed_seconds: float = 0.0
    step_history: list[StepRecord] = field(default_factory=list[StepRecord])
    mean_fitness_history: list[float] = field(default_factory=list[float])
    best_fitness_history: list[float] = field(default_factory=list[float])
    mean_best_fitness_history: list[float] = field(default_factory=list[float])
    diversity_history: list[float] = field(default_factory=list[float])
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])

    @property
    def final_mean_fitness(self) -> float:
        """Average final fitness across all agents."""
        return float(self.final_fitness.mean().item())

    @property
    def best_overall_fitness(self) -> float:
        """Highest fitness reached by any agent in the batch."""
        return float(self.best_fitness.max().item())

    @property
    def average_best_fitness(self) -> float:
        """Average of each agent's best-so-far fitness."""
        return float(self.best_fitness.mean().item())

    @property
    def group_best_fitness(self) -> torch.Tensor:
        """Maximum fitness found during the entire run for each multi-agent group, shape (G,)."""
        m = self.get_n_agents()
        if m > 1 and self.best_fitness.numel() % m == 0:
            return self.best_fitness.view(-1, m).max(dim=-1).values
        return self.best_fitness

    @property
    def average_group_best_fitness(self) -> float:
        """Average across groups/restarts of the maximum fitness found by each group."""
        return float(self.group_best_fitness.mean().item())

    def get_n_agents(self) -> int:
        """Return number of agents per group recorded in trajectory metadata."""
        return int(self.metadata.get("n_agents", 1))

    def get_states_matrix(self, agent_idx: int = 0) -> np.ndarray:
        """Extract sequence of states visited by an agent as a 2D array of shape (T, N)."""
        states_list = [
            rec.states[agent_idx].detach().cpu().numpy()
            for rec in self.step_history
            if rec.states is not None
        ]
        if states_list:
            states_list.append(self.final_states[agent_idx].detach().cpu().numpy())
        else:
            states_list = [
                self.initial_states[agent_idx].detach().cpu().numpy(),
                self.final_states[agent_idx].detach().cpu().numpy(),
            ]
        return np.vstack(states_list)

    def get_all_agents_states_matrix(self, n_agents: int | None = None) -> np.ndarray:
        """Extract visited states for all agents in group 0 as shape (M, T, N)."""
        m = n_agents if n_agents is not None else self.get_n_agents()
        m = max(1, min(m, self.batch_size))
        return np.stack([self.get_states_matrix(agent_idx=i) for i in range(m)], axis=0)

    def get_action_ranks(self, agent_idx: int = 0) -> np.ndarray:
        """Extract action rank of chosen move at each step for an agent."""
        ranks: list[int] = []
        for rec in self.step_history:
            if rec.action_ranks is not None:
                ranks.append(int(rec.action_ranks[agent_idx].item()))
        return np.array(ranks, dtype=np.int64)

    def get_chosen_moves(self, agent_idx: int = 0) -> np.ndarray:
        """Extract chosen move index at each step for an agent."""
        moves: list[int] = []
        for rec in self.step_history:
            moves.append(int(rec.chosen_moves[agent_idx].item()))
        return np.array(moves, dtype=np.int64)

    def get_chosen_deltas(self, agent_idx: int = 0) -> np.ndarray:
        """Extract delta fitness of chosen moves across steps for an agent."""
        deltas: list[float] = []
        for rec in self.step_history:
            deltas.append(float(rec.delta_fitness[agent_idx].item()))
        return np.array(deltas, dtype=np.float64)

    def get_agent_fitness_history(self, agent_idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Extract (current_fitness, best_fitness) across steps for an agent."""
        curr = [float(self.initial_fitness[agent_idx].item())]
        best = [curr[0]]
        for rec in self.step_history:
            curr.append(float(rec.current_fitness[agent_idx].item()))
            best.append(float(rec.best_fitness[agent_idx].item()))
        return np.array(curr, dtype=np.float64), np.array(best, dtype=np.float64)

    def get_summary(self) -> dict[str, Any]:
        """Compute key summary statistics (retaining each group's max fitness when n_agents > 1)."""
        best_arr = self.group_best_fitness.detach().cpu().numpy()
        indiv_arr = self.best_fitness.detach().cpu().numpy()
        steps_arr = self.steps_taken.detach().cpu().numpy()
        return {
            "mean_best_fitness": float(np.mean(best_arr)),
            "mean_individual_best_fitness": float(np.mean(indiv_arr)),
            "std_best_fitness": float(np.std(best_arr)),
            "max_best_fitness": float(np.max(best_arr)),
            "min_best_fitness": float(np.min(best_arr)),
            "median_best_fitness": float(np.median(best_arr)),
            "mean_steps": float(np.mean(steps_arr)),
            "termination_reason": self.termination_reason,
            "total_evaluations": self.total_evaluations,
            "evaluations_per_group": self.evaluations_per_group or self.total_evaluations,
            "elapsed_seconds": self.elapsed_seconds,
        }
