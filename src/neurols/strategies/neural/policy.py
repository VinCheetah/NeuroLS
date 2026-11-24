"""Neural network policy architectures and action scorers for Local Search.

Provides two clean, streamlined architectures:
1. MLPPolicy (Classical Multi-Layer Perceptron):
   Scores each candidate action independently based on its feature vector.
   Configurable hidden layer sizes, default (10, 5).
   Supports linear scoring when hidden_layers=() or via LinearScorer.
2. InvariantNNet (Permutation-Equivariant DeepSets Network):
   Scores all candidate moves jointly using permutation-equivariant linear layers
   (InvariantModule) that combine individual action signals with global neighborhood context.
   Configurable hidden layer sizes, default (10, 5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class BaseNeuralPolicy(nn.Module, ABC):
    """Abstract base class for all neural local search policies and scorers."""

    @abstractmethod
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute action logits / scores for candidate moves.

        Args:
            features: Tensor of shape (B, N, num_features).

        Returns:
            Logits tensor of shape (B, N).
        """
        pass

    def get_flat_weights(self) -> np.ndarray:
        """Flatten all trainable parameters into a 1D NumPy array for CMA-ES."""
        params: list[np.ndarray] = []
        for p in self.parameters():
            params.append(p.detach().cpu().numpy().flatten())
        return np.concatenate(params) if params else np.empty(0, dtype=np.float32)

    def set_flat_weights(self, flat_weights: np.ndarray) -> None:
        """Load flat parameter vector back into PyTorch parameters."""
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                numel = p.numel()
                slice_arr = flat_weights[offset : offset + numel]
                p.copy_(torch.from_numpy(slice_arr).view_as(p).to(p.device, dtype=p.dtype))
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
    n_elements: int | None = None,
    remix: bool = True,
    rescale: bool = True,
) -> type[nn.Module]:
    """Higher-order meta-module that wraps a PyTorch module to mix elements across dimension 1.

    For input tensor of shape (batch, N, features):
    - Computes individual branch: ind_module(x)
    - Computes mean branch: mean_module(mean(x, dim=1, keepdim=True))
    - Combines them equivariantly:
        if rescale: (N / (N + 1)) * ind + (1 / (N + 1)) * mean
        else: ind + mean

    Satisfies exact permutation equivariance over the N neighborhood elements (DeepSets).
    Uses dynamic dimension N so the model generalizes across arbitrary neighborhood sizes.
    """

    class _InvariantModuleClass(nn.Module):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self._ind_module = module_class(*args, **kwargs)
            self._remix = remix
            self._rescale = rescale
            self._n = n_elements
            if remix:
                self._mean_module = module_class(*args, **kwargs)

        def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
            if self._remix:
                red_inputs = [torch.mean(x, dim=1, keepdim=True) for x in inputs]
                ind_out = self._ind_module(*inputs)
                mean_out = self._mean_module(*red_inputs)

                if self._rescale:
                    n = inputs[0].shape[1] if inputs and inputs[0].dim() > 1 else (self._n or 1)
                    return (n * ind_out / (n + 1)) + (mean_out / (n + 1))
                else:
                    return ind_out + mean_out
            else:
                return self._ind_module(*inputs)

        def reset_parameters(self) -> None:
            if hasattr(self._ind_module, "reset_parameters"):
                self._ind_module.reset_parameters()
            if self._remix and hasattr(self._mean_module, "reset_parameters"):
                self._mean_module.reset_parameters()

    return _InvariantModuleClass


class LinearScorer(BaseNeuralPolicy):
    """Interpretable linear policy scoring candidate moves.

    Logit for move j is a direct linear combination of its features:
    z_j = sum_{f} w_f * x_{j, f} + bias.
    Directly inspectable to analyze learned heuristic rules.
    """

    def __init__(self, num_features: int, init_heuristic: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.linear = nn.Linear(num_features, 1, bias=True)
        if init_heuristic:
            self.init_heuristic_weights()

    def init_heuristic_weights(self) -> None:
        """Initialize with greedy steepest-ascent behavior: positive weight on delta."""
        with torch.no_grad():
            nn.init.zeros_(self.linear.weight)
            self.linear.weight[0, 0] = 5.0
            if self.linear.bias is not None:
                nn.init.zeros_(self.linear.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features.float()).squeeze(-1)

    def get_feature_weights(self, feature_names: list[str]) -> dict[str, float]:
        """Return a mapping of feature names to their learned linear weights."""
        weights = self.linear.weight.squeeze(0).detach().cpu().numpy()
        return {name: float(w) for name, w in zip(feature_names, weights, strict=False)}

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()


class MLPPolicy(BaseNeuralPolicy):
    """Classical Multi-Layer Perceptron policy scoring candidate actions.

    Evaluates each candidate action independently: score(b, j) = MLP(features(b, j)).
    Configurable hidden layer sizes, default (10, 5).
    """

    def __init__(
        self,
        num_features: int,
        hidden_layers: list[int] | tuple[int, ...] = (10, 5),
        init_heuristic: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.hidden_layers = tuple(hidden_layers)
        layers_size = [num_features, *self.hidden_layers, 1]
        self.net = Net(layers_size)
        if init_heuristic:
            self.init_heuristic_weights()

    def init_heuristic_weights(self) -> None:
        """Initialize weights so that candidate actions with positive delta get positive scores initially."""
        with torch.no_grad():
            for layer in self.net.layers:
                if isinstance(layer, nn.Linear):
                    layer.weight.data.zero_()
                    if layer.bias is not None:
                        layer.bias.data.zero_()
            if len(self.net.layers) > 0:
                first = self.net.layers[0]
                if isinstance(first, nn.Linear):
                    first.weight.data[:, 0] = 1.0
                for layer in self.net.layers[1:-1]:
                    if isinstance(layer, nn.Linear):
                        dim = min(layer.in_features, layer.out_features)
                        layer.weight.data[:dim, :dim] = torch.eye(dim)
                last = self.net.layers[-1]
                if isinstance(last, nn.Linear):
                    last.weight.data.fill_(1.0 / max(last.in_features, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float()).squeeze(-1)

    def reset_parameters(self) -> None:
        self.net.reset_parameters()


# Alias for backward compatibility
PerActionScorer = MLPPolicy


class InvariantNNet(BaseNeuralPolicy):
    """Permutation-equivariant DeepSets neural network over all candidate actions.

    Chains InvariantModule layers with Tanh activations, operating on
    tensors of shape (batch, N, num_features) and outputting action scores of shape (batch, N).
    Permuting candidate actions permutes output scores identically.
    Configurable hidden layer sizes, default (10, 5).
    """

    def __init__(
        self,
        n_actions: int = 20,
        num_features: int = 1,
        hidden_layers: list[int] | tuple[int, ...] = (10, 5),
        remix: bool = True,
        rescale: bool = True,
        layers_size: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.remix = remix
        self.rescale = rescale
        if layers_size is not None:
            self.layers_size = list(layers_size)
        else:
            self.layers_size = [num_features, *hidden_layers, 1]

        InvariantLinear = InvariantModule(nn.Linear, self.n_actions, self.remix, self.rescale)
        layers: list[nn.Module] = []

        for i in range(len(self.layers_size) - 1):
            layers.append(InvariantLinear(self.layers_size[i], self.layers_size[i + 1]))
            if i != len(self.layers_size) - 2:
                layers.append(nn.Tanh())

        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        out = self.layers(features.float())
        return out.squeeze(-1)

    def reset_parameters(self) -> None:
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
