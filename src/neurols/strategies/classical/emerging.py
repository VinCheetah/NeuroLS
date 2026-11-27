"""Emerging Local Search strategy.

Selects the median element among strictly improving moves (delta_f > 0).
When no strictly improving move exists, selects the worst available move
(argmin_j delta_f(x, j)) to escape local optima.
"""

from __future__ import annotations

from typing import Any

import torch

from neurols.core.group import GroupContext, GroupMetrics
from neurols.strategies.base import BaseStrategy
from neurols.types import HyperparameterSpec, MoveResult, SeedType


class Emerging(BaseStrategy):
    """Emerging Local Search strategy.

    When strictly positive deltas exist, sorts them in ascending order and picks
    the median element at index `(P - 1) // 2` (lower median).
    When no positive delta exists, selects the worst move `argmin_j delta_f(x, j)`.
    """

    def __init__(self, name: str = "Emerging") -> None:
        super().__init__(name=name, state_dependent_deterministic=False, seed=None)

    @property
    def is_deterministic(self) -> bool:
        return True

    @property
    def hyperparameter_specs(self) -> list[HyperparameterSpec]:
        return []

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {}

    def reset(self, batch_size: int, device: torch.device, seed: SeedType = None) -> None:
        super().reset(batch_size=batch_size, device=device, seed=seed)

    def select_move(
        self,
        states: torch.Tensor,
        deltas: torch.Tensor,
        current_fitness: torch.Tensor,
        best_fitness: torch.Tensor,
        group_context: GroupContext | None = None,
        group_metrics: GroupMetrics | None = None,
        step: int = 0,
    ) -> MoveResult:
        B, _ = deltas.shape
        device = deltas.device

        pos_mask = deltas > 0.0
        pos_count = pos_mask.sum(dim=-1)
        is_improving = pos_count > 0

        inf_fill = torch.tensor(float("inf"), device=device, dtype=deltas.dtype)
        pos_only = torch.where(pos_mask, deltas, inf_fill)
        _, sorted_indices = torch.sort(pos_only, dim=-1, descending=False, stable=True)

        median_pos_idx = (pos_count - 1).clamp_min(0) // 2
        median_moves = sorted_indices.gather(1, median_pos_idx.unsqueeze(1)).squeeze(1)

        worst_moves = torch.argmin(deltas, dim=-1)
        chosen_moves = torch.where(is_improving, median_moves, worst_moves)

        chosen_deltas = deltas.gather(1, chosen_moves.unsqueeze(1)).squeeze(1)
        stop_mask = torch.zeros(B, dtype=torch.bool, device=device)

        return MoveResult(
            chosen_moves=chosen_moves,
            is_improving=is_improving,
            stop_mask=stop_mask,
            metadata={"chosen_delta": chosen_deltas},
        )
