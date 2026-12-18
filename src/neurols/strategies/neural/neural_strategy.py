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
        memory_horizon: int | None = None,
        problem_dim: int | None = None,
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

        if feature_config is not None:
            if (memory_horizon is not None and feature_config.memory_horizon is None) or (
                problem_dim is not None and feature_config.problem_dim is None
            ):
                self.feature_config = FeatureConfig(
                    features=list(feature_config.features),
                    memory_horizon=(
                        memory_horizon
                        if memory_horizon is not None
                        else feature_config.memory_horizon
                    ),
                    problem_dim=(
                        problem_dim if problem_dim is not None else feature_config.problem_dim
                    ),
                )
            else:
                self.feature_config = feature_config
        else:
            self.feature_config = FeatureConfig.from_specs(
                features,
                memory_horizon=memory_horizon,
                problem_dim=problem_dim,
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
        self._last_flip_step: torch.Tensor | None = None
        self._action_history: torch.Tensor | None = None

    def to(self, device: DeviceType) -> NeuralLocalSearchStrategy:
        """Move the underlying policy and internal tensors to `device`."""
        target = resolve_device(device)
        self.policy.to(target)
        if self._stagnation_counter is not None:
            self._stagnation_counter = self._stagnation_counter.to(target)
        if self._prev_best_fitness is not None:
            self._prev_best_fitness = self._prev_best_fitness.to(target)
        if self._last_flip_step is not None:
            self._last_flip_step = self._last_flip_step.to(target)
        if self._action_history is not None:
            self._action_history = self._action_history.to(target)
        return self

    @property
    def is_deterministic(self) -> bool:
        return not self.feature_config.uses_random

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
            "memory_horizon": self.feature_config.memory_horizon,
            "hidden_layers": list(self.hidden_layers),
            "stop_at_local_optimum": self.stop_at_local_optimum,
        }

    def reset(self, batch_size: int, device: torch.device, seed: SeedType = None) -> None:
        super().reset(batch_size=batch_size, device=device, seed=seed)
        self.policy.to(device)
        self._stagnation_counter = torch.zeros(batch_size, dtype=torch.int64, device=device)
        self._prev_best_fitness = None
        self._last_flip_step = None
        self._action_history = None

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
                self._stagnation_counter = torch.where(
                    improved, 0, self._stagnation_counter + 1
                )
                self._prev_best_fitness.copy_(best_fitness)

        if group_context is not None and group_context.n_agents != self.n_agents:
            self.n_agents = group_context.n_agents
            self.extractor.n_agents = self.n_agents

        if self.feature_config.uses_memory:
            hist_horizon = self.feature_config.resolve_memory_horizon(problem_dim=N)
            if self._last_flip_step is None or self._last_flip_step.shape != (B, N):
                self._last_flip_step = torch.full((B, N), -1, dtype=torch.int64, device=device)
            elif self._last_flip_step.device != device:
                self._last_flip_step = self._last_flip_step.to(device)

            if self._action_history is None or self._action_history.shape != (B, hist_horizon):
                self._action_history = torch.full(
                    (B, hist_horizon), -1, dtype=torch.int64, device=device
                )
            elif self._action_history.device != device:
                self._action_history = self._action_history.to(device)

        random_values: torch.Tensor | None = None
        generator: torch.Generator | None = None
        if self.feature_config.uses_random:
            if self.state_dependent_deterministic:
                row_seeds = self._get_row_seeds(states, step).unsqueeze(1)
                bit_idx = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0)
                mixed = (row_seeds * 1103515245 + bit_idx * 2246822519 + 12345) & 0x7FFFFFFF
                random_values = mixed.float() / float(0x80000000)
            else:
                generator = self._resolve_generator(device)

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
            last_flip_step=self._last_flip_step,
            action_history=self._action_history,
            random_values=random_values,
            generator=generator,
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
            chosen = torch.where(stop_mask, -1, chosen)
        else:
            stop_mask = torch.zeros(B, dtype=torch.bool, device=device)

        if self.feature_config.uses_memory:
            valid_chosen = chosen >= 0
            if self._last_flip_step is not None and valid_chosen.any():
                row_idx = torch.arange(B, device=device)[valid_chosen]
                self._last_flip_step[row_idx, chosen[valid_chosen]] = step
            if self._action_history is not None:
                if self._action_history.shape[1] > 1:
                    self._action_history = torch.cat(
                        [chosen.unsqueeze(1), self._action_history[:, :-1]], dim=1
                    )
                else:
                    self._action_history = chosen.unsqueeze(1).clone()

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
