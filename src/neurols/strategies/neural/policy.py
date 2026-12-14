"""Neural network policy architectures and unified policy factory for Local Search.

Provides three clean, permutation-equivariant policy architectures:
1. LinearScorer ('linear'):
   Directly interpretable linear scoring over candidate move features: z_j = w^T x_j + b.
2. MLPPolicy ('mlp'):
   Feedforward MLP scoring each candidate move independently with Tanh activations.
3. InvariantNNet ('invariant'):
   Permutation-equivariant DeepSets network (InvariantModule) scoring all candidate moves
   jointly by mixing individual action signals with global neighborhood context.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class BaseNeuralPolicy(nn.Module, ABC):
    """Abstract base class for all neural local search policies."""

    @abstractmethod
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute action logits / scores for candidate moves.

        Args:
            features: Tensor of shape (B, N, num_features).

        Returns:
            Logits tensor of shape (B, N).
        """

    def get_flat_weights(self) -> np.ndarray:
        """Flatten all trainable parameters into a 1D NumPy array for CMA-ES."""
        params = [p.detach().cpu().numpy().flatten() for p in self.parameters()]
        return np.concatenate(params) if params else np.empty(0, dtype=np.float32)

    def set_flat_weights(self, flat_weights: np.ndarray) -> None:
        """Load flat parameter vector back into PyTorch parameters."""
        params = list(self.parameters())
        if not params:
            return
        first_p = params[0]
        np_dtype = np.float64 if first_p.dtype == torch.float64 else np.float32
        flat_tensor = torch.from_numpy(np.ascontiguousarray(flat_weights, dtype=np_dtype)).to(
            first_p.device
        )
        offset = 0
        with torch.no_grad():
            for p in params:
                numel = p.numel()
                slice_t = flat_tensor[offset : offset + numel].view_as(p)
                if slice_t.device != p.device or slice_t.dtype != p.dtype:
                    slice_t = slice_t.to(p.device, dtype=p.dtype)
                p.copy_(slice_t)
                offset += numel

    @property
    def num_parameters(self) -> int:
        """Total number of scalar parameters in the policy."""
        return sum(p.numel() for p in self.parameters())


class Net(nn.Module):
    """Standard Multi-Layer Perceptron with Tanh activations."""

    def __init__(self, layers_size: list[int] | tuple[int, ...]) -> None:
        super().__init__()
        self.layers_size = list(layers_size)
        layers: list[nn.Module] = []

        for i in range(len(self.layers_size) - 1):
            layers.append(nn.Linear(self.layers_size[i], self.layers_size[i + 1]))
            if i != len(self.layers_size) - 2:
                layers.append(nn.Tanh())

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

    def reset_parameters(self) -> None:
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()


def InvariantModule(
    module_class: type[nn.Module],
    remix: bool = True,
    rescale: bool = True,
) -> type[nn.Module]:
    """Higher-order meta-module wrapping a PyTorch module to mix elements across dim=1.

    For input tensor of shape (batch, N, features):
    - Computes individual branch: ind_module(x)
    - Computes mean branch: mean_module(mean(x, dim=1, keepdim=True))
    - Combines them equivariantly:
        if rescale: (N / (N + 1)) * ind + (1 / (N + 1)) * mean
        else: ind + mean

    Satisfies exact permutation equivariance over arbitrary neighborhood size N.
    """

    class _InvariantModuleClass(nn.Module):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self._ind_module = module_class(*args, **kwargs)
            self._remix = remix
            self._rescale = rescale
            if remix:
                self._mean_module = module_class(*args, **kwargs)

        def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
            if not self._remix:
                return self._ind_module(*inputs)

            red_inputs = [torch.mean(x, dim=1, keepdim=True) for x in inputs]
            ind_out = self._ind_module(*inputs)
            mean_out = self._mean_module(*red_inputs)

            if self._rescale:
                return 0.5 * (ind_out + mean_out)
            return ind_out + mean_out

        def reset_parameters(self) -> None:
            if hasattr(self._ind_module, "reset_parameters"):
                self._ind_module.reset_parameters()
            if self._remix and hasattr(self._mean_module, "reset_parameters"):
                self._mean_module.reset_parameters()

    return _InvariantModuleClass


class LinearScorer(BaseNeuralPolicy):
    """Interpretable bias-free linear policy scoring candidate moves: z_j = w^T x_j.

    A scalar bias is omitted because any constant shift cancels out identically
    under argmax and softmax move selection.
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.num_features = num_features
        self.linear = nn.Linear(num_features, 1, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features.float()).squeeze(-1)

    def set_flat_weights(self, flat_weights: np.ndarray) -> None:
        """Load flat parameter vector, gracefully ignoring legacy trailing bias if present."""
        arr = np.asarray(flat_weights)
        if arr.size == self.num_features + 1:
            arr = arr[: self.num_features]
        super().set_flat_weights(arr)

    def get_feature_weights(self, feature_names: list[str]) -> dict[str, float]:
        """Return a mapping of feature names to their learned linear weights."""
        weights = self.linear.weight.squeeze(0).detach().cpu().numpy()
        return {name: float(w) for name, w in zip(feature_names, weights, strict=False)}

    def get_normalized_feature_weights(self, feature_names: list[str]) -> dict[str, float]:
        """Return L1-normalized effective weights (zeroing action-constant features).

        Since argmax(w^T x_j) is scale-invariant and invariant to action-constant shifts,
        L1-normalized action weights allow direct cross-model comparison.
        """
        from neurols.strategies.neural.features import is_constant_over_actions

        raw = self.get_feature_weights(feature_names)
        effective = {k: (0.0 if is_constant_over_actions(k) else v) for k, v in raw.items()}
        norm = sum(abs(v) for v in effective.values())
        if norm <= 1e-12:
            return effective
        return {k: v / norm for k, v in effective.items()}

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()


class MLPPolicy(BaseNeuralPolicy):
    """Feedforward MLP policy scoring each candidate action independently."""

    def __init__(
        self,
        num_features: int,
        hidden_layers: tuple[int, ...] | list[int] = (10, 5),
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.hidden_layers = tuple(hidden_layers)
        self.net = Net([num_features, *self.hidden_layers, 1])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float()).squeeze(-1)

    def reset_parameters(self) -> None:
        self.net.reset_parameters()


class InvariantNNet(BaseNeuralPolicy):
    """Permutation-equivariant DeepSets neural network over all candidate actions.

    Chains InvariantModule layers with Tanh activations, operating on tensors of shape
    (batch, N, num_features) and outputting action scores of shape (batch, N).
    """

    def __init__(
        self,
        num_features: int,
        hidden_layers: tuple[int, ...] | list[int] = (10, 5),
        remix: bool = True,
        rescale: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.hidden_layers = tuple(hidden_layers)
        self.remix = remix
        self.rescale = rescale
        self.layers_size = [num_features, *self.hidden_layers, 1]

        invariant_linear = InvariantModule(nn.Linear, remix=self.remix, rescale=self.rescale)
        layers: list[nn.Module] = []
        for i in range(len(self.layers_size) - 1):
            is_last = i == len(self.layers_size) - 2
            if is_last:
                # Final scalar output: a global mean shift cancels out in argmax/softmax
                layers.append(nn.Linear(self.layers_size[i], self.layers_size[i + 1], bias=False))
            else:
                layers.append(invariant_linear(self.layers_size[i], self.layers_size[i + 1]))
                layers.append(nn.Tanh())

        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features.float()).squeeze(-1)

    def reset_parameters(self) -> None:
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()


@dataclass(frozen=True)
class PolicySpec:
    """Metadata for a registered neural policy architecture."""

    name: str
    policy_cls: type[BaseNeuralPolicy]
    description: str
    uses_neighborhood_context: bool = False


POLICY_REGISTRY: dict[str, PolicySpec] = {
    "linear": PolicySpec(
        name="linear",
        policy_cls=LinearScorer,
        description="Interpretable linear scorer per move: z_j = w^T x_j + b",
        uses_neighborhood_context=False,
    ),
    "mlp": PolicySpec(
        name="mlp",
        policy_cls=MLPPolicy,
        description="Feedforward MLP with Tanh activations scoring each move independently",
        uses_neighborhood_context=False,
    ),
    "invariant": PolicySpec(
        name="invariant",
        policy_cls=InvariantNNet,
        description="Permutation-equivariant DeepSets network mixing per-move and neighborhood mean signals",
        uses_neighborhood_context=True,
    ),
}


def create_policy(
    policy_type: str,
    num_features: int,
    hidden_layers: tuple[int, ...] = (10, 5),
    remix: bool = True,
    rescale: bool = True,
) -> BaseNeuralPolicy:
    """Instantiate a registered neural policy architecture."""
    key = policy_type.strip().lower()
    if key not in POLICY_REGISTRY:
        available = ", ".join(POLICY_REGISTRY.keys())
        raise ValueError(f"Unknown policy_type '{policy_type}'. Available: {available}")

    if key == "linear":
        return LinearScorer(num_features=num_features)
    if key == "mlp":
        return MLPPolicy(
            num_features=num_features,
            hidden_layers=hidden_layers,
        )
    return InvariantNNet(
        num_features=num_features,
        hidden_layers=hidden_layers,
        remix=remix,
        rescale=rescale,
    )
