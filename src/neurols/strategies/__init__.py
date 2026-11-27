"""Strategies package for NeuroLS."""

from neurols.strategies.base import BaseStrategy
from neurols.strategies.classical import (
    Emerging,
    FirstImprovement,
    HillClimber,
    RandomWalk,
    TabuSearch,
    WorstImprovement,
)
from neurols.strategies.neural import (
    POLICY_REGISTRY,
    BaseNeuralPolicy,
    FeatureConfig,
    FeatureExtractor,
    InvariantModule,
    InvariantNNet,
    LinearScorer,
    MLPPolicy,
    NeuralLocalSearchStrategy,
    PolicySpec,
    create_policy,
)
from neurols.strategies.registry import (
    CLASSICAL_REGISTRY,
    create_classical_strategy,
    format_strategy_name,
    is_classical_strategy,
    parse_hidden_layers,
    resolve_strategy,
)
from neurols.strategies.tuning import HyperparameterTuner, TuningResult, TuningTrial

__all__ = [
    "BaseStrategy",
    "HillClimber",
    "FirstImprovement",
    "WorstImprovement",
    "Emerging",
    "RandomWalk",
    "TabuSearch",
    "NeuralLocalSearchStrategy",
    "FeatureConfig",
    "FeatureExtractor",
    "BaseNeuralPolicy",
    "LinearScorer",
    "MLPPolicy",
    "InvariantNNet",
    "InvariantModule",
    "POLICY_REGISTRY",
    "PolicySpec",
    "create_policy",
    "CLASSICAL_REGISTRY",
    "create_classical_strategy",
    "is_classical_strategy",
    "format_strategy_name",
    "parse_hidden_layers",
    "resolve_strategy",
    "HyperparameterTuner",
    "TuningResult",
    "TuningTrial",
]
