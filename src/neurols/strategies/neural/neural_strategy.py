"""Neural Local Search Strategy.

Integrates neural policy networks with feature extraction and local search loops.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from neurols.core.device import resolve_device
from neurols.core.group import GroupContext, GroupMetrics
from neurols.strategies.base import BaseStrategy
from neurols.strategies.neural.features import FeatureConfig, FeatureExtractor
from neurols.strategies.neural.policy import BaseNeuralPolicy, create_policy
from neurols.types import DeviceType, HyperparameterSpec, MoveResult, SeedType


class NeuralLocalSearchStrategy(BaseStrategy):
    """Local Search strategy driven by a neural network policy with deterministic argmax selection."""

    def __init__(
        self,
        policy: BaseNeuralPolicy | None = None,
        policy_type: Literal["linear", "mlp", "invariant"] = "mlp",
        features: str | list[str] | None = None,
        feature_config: FeatureConfig | None = None,
        n_agents: int = 1,
        hidden_layers: tuple[int, ...] = (10, 5),
        remix: bool = True,
        rescale: bool = True,
        max_steps: int | None = 500,
        state_dependent_deterministic: bool = False,
        stop_at_local_optimum: bool = False,
        seed: SeedType = None,
        name: str | None = None,
        device: DeviceType | None = None,
    ) -> None:
        self.policy_type = policy_type.strip().lower()
        super().__init__(
            name=name or f"Neural_{self.policy_type}",
            state_dependent_deterministic=state_dependent_deterministic,
            seed=seed,
        )
        self.n_agents = n_agents
        self.hidden_layers = tuple(hidden_layers)
        self.remix = remix
        self.rescale = rescale

        self.feature_config = (
            feature_config if feature_config is not None else FeatureConfig.from_specs(features)
        )
        self.extractor = FeatureExtractor(self.feature_config, n_agents=self.n_agents)
        self.max_steps = max_steps
        self.stop_at_local_optimum = stop_at_local_optimum

        if policy is not None:
            self.policy = policy
        else:
            num_feats = self.feature_config.get_num_features(self.n_agents)
            self.policy = create_policy(
                policy_type=self.policy_type,
                num_features=num_feats,
                hidden_layers=self.hidden_layers,
                remix=self.remix,
                rescale=self.rescale,
            )

        self.policy.to(resolve_device(device))
        self._stagnation_counter: torch.Tensor | None = None
        self._prev_best_fitness: torch.Tensor | None = None

    def to(self, device: DeviceType) -> NeuralLocalSearchStrategy:
        """Move the underlying policy and internal tensors to `device`."""
        target = resolve_device(device)
        self.policy.to(target)
        if self._stagnation_counter is not None:
            self._stagnation_counter = self._stagnation_counter.to(target)
        if self._prev_best_fitness is not None:
            self._prev_best_fitness = self._prev_best_fitness.to(target)
        return self

    @property
    def is_deterministic(self) -> bool:
        return True

    @property
    def uses_group_information(self) -> bool:
        """Whether this neural strategy uses multi-agent group features."""
        return self.n_agents > 1 and self.feature_config.uses_group_information

    @property
    def hyperparameter_specs(self) -> list[HyperparameterSpec]:
        return [
            HyperparameterSpec(
                name="stop_at_local_optimum",
                param_type="bool",
                default=False,
                description="Whether to terminate when no improving neighbor exists.",
            ),
        ]

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "features": self.feature_config.features,
            "hidden_layers": list(self.hidden_layers),
            "stop_at_local_optimum": self.stop_at_local_optimum,
        }

    def reset(self, batch_size: int, device: torch.device, seed: SeedType = None) -> None:
        super().reset(batch_size=batch_size, device=device, seed=seed)
        self.policy.to(device)
        self._stagnation_counter = torch.zeros(batch_size, dtype=torch.int64, device=device)
        self._prev_best_fitness = None

    def get_weights_vector(self) -> np.ndarray:
        """Export flat policy parameters for CMA-ES optimizer."""
        return self.policy.get_flat_weights()

    def set_weights_vector(self, weights: np.ndarray) -> None:
        """Import flat parameter vector into neural policy."""
        self.policy.set_flat_weights(weights)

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
        B, N = deltas.shape
        device = deltas.device

        # Ensure policy and state trackers match incoming tensor device
        first_param = next(self.policy.parameters(), None)
        if first_param is not None and first_param.device != device:
            self.policy.to(device)

        if self._stagnation_counter is None or self._stagnation_counter.shape[0] != B:
            self._stagnation_counter = torch.zeros(B, dtype=torch.int64, device=device)
            self._prev_best_fitness = best_fitness.clone()
        else:
            if self._stagnation_counter.device != device:
                self._stagnation_counter = self._stagnation_counter.to(device)
            if self._prev_best_fitness is None or self._prev_best_fitness.shape[0] != B:
                self._prev_best_fitness = best_fitness.clone()
            else:
                if self._prev_best_fitness.device != device:
                    self._prev_best_fitness = self._prev_best_fitness.to(device)
                improved = best_fitness > self._prev_best_fitness
                self._stagnation_counter[improved] = 0
                self._stagnation_counter[~improved] += 1
                self._prev_best_fitness = best_fitness.clone()

        if group_context is not None and group_context.n_agents != self.n_agents:
            self.n_agents = group_context.n_agents
            self.extractor.n_agents = self.n_agents

        features = self.extractor.extract(
            states=states,
            deltas=deltas,
            current_fitness=current_fitness,
            best_fitness=best_fitness,
            group_ctx=group_context,
            group_metrics=group_metrics,
            step=step,
            max_steps=self.max_steps if self.max_steps is not None else 0,
            stagnation_counter=self._stagnation_counter,
        )

        with torch.no_grad():
            logits = self.policy(features)

        chosen = torch.argmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)

        chosen_deltas = torch.gather(deltas, dim=1, index=chosen.unsqueeze(1)).squeeze(1)
        is_improving = chosen_deltas > 0.0

        if self.stop_at_local_optimum:
            is_optimum = (deltas <= 0.0).all(dim=-1)
            stop_mask = is_optimum
            chosen = torch.where(stop_mask, torch.tensor(-1, device=device), chosen)
        else:
            stop_mask = torch.zeros(B, dtype=torch.bool, device=device)

        return MoveResult(
            chosen_moves=chosen,
            is_improving=is_improving,
            probabilities=probs,
            logits=logits,
            stop_mask=stop_mask,
            metadata={
                "features": features,
                "stagnation": self._stagnation_counter.clone(),
            },
        )
