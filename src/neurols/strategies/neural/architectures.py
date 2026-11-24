"""Architectures and scorers module for NeuroLS.

Provides the two core neural architectures:
- MLPPolicy (classical feedforward network with default hidden layers (10, 5))
- InvariantNNet (clean DeepSets permutation-equivariant network with default hidden layers (10, 5))
Along with LinearScorer for direct interpretability.
"""

from neurols.strategies.neural.policy import (
    BaseNeuralPolicy,
    InvariantModule,
    InvariantNNet,
    LinearScorer,
    MLPPolicy,
    Net,
    PerActionScorer,
)

__all__ = [
    "BaseNeuralPolicy",
    "Net",
    "InvariantModule",
    "InvariantNNet",
    "LinearScorer",
    "MLPPolicy",
    "PerActionScorer",
]
