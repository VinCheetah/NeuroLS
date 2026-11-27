"""Worst Improvement Local Search strategy.

Evaluates the full neighborhood and selects the strictly improving move
(delta_f > 0) with the smallest positive improvement. Terminates or stays when
no strictly improving move exists (local optimum reached).
"""

from __future__ import annotations

from typing import Any

import torch

from neurols.core.group import GroupContext, GroupMetrics
from neurols.strategies.base import BaseStrategy
from neurols.types import HyperparameterSpec, MoveResult, SeedType


class WorstImprovement(BaseStrategy):
    """Worst Improvement Hill Climber.

    Picks the strictly positive move with the smallest positive delta:
    argmin_{j : delta_f(x, j) > 0} delta_f(x, j).
    Strictly deterministic with deterministic tie-breaking (first index).
    """

    def __init__(
        self,
        stop_at_local_optimum: bool = True,
        name: str = "WorstImprovement",
    ) -> None:
        super().__init__(name=name, state_dependent_deterministic=False, seed=None)
        self.stop_at_local_optimum = stop_at_local_optimum

    @property
    def is_deterministic(self) -> bool:
        return True

    @property
    def hyperparameter_specs(self) -> list[HyperparameterSpec]:
        return [
            HyperparameterSpec(
                name="stop_at_local_optimum",
                param_type="bool",
                default=True,
                description="Whether to signal stop when at a local optimum (no positive delta).",
            )
        ]

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {"stop_at_local_optimum": self.stop_at_local_optimum}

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
        pos_mask = deltas > 0.0
        is_improving = pos_mask.any(dim=-1)

        inf_fill = torch.tensor(float("inf"), device=deltas.device, dtype=deltas.dtype)
        masked_deltas = torch.where(pos_mask, deltas, inf_fill)
        worst_pos_deltas, worst_pos_moves = torch.min(masked_deltas, dim=-1)

        chosen_moves = torch.where(
            is_improving,
            worst_pos_moves,
            torch.tensor(-1, device=deltas.device, dtype=torch.int64),
        )
        stop_mask = ~is_improving if self.stop_at_local_optimum else torch.zeros_like(is_improving)
        min_pos_delta = torch.where(
            is_improving, worst_pos_deltas, torch.zeros_like(worst_pos_deltas)
        )

        return MoveResult(
            chosen_moves=chosen_moves,
            is_improving=is_improving,
            stop_mask=stop_mask,
            metadata={"min_positive_delta": min_pos_delta},
        )
