"""NeuroLS: A Modular Local Search and Neuroevolution Framework in PyTorch.

Enables studying local search heuristics, metaheuristics, multi-agent dynamics,
and neuroevolution (CMA-ES) on combinatorial and continuous landscapes.
"""

from neurols.analysis.experiment import ComparisonResult, ExperimentLogger
from neurols.analysis.interpretability import (
    FeatureInspectionInfo,
    ModelInspector,
    RealNKSession,
    SensitivityCurveResult,
    SensitivitySurfaceResult,
    SingleActionEvaluation,
    compute_feature_sensitivities,
    explain_decision,
    get_feature_metadata,
    sample_feature_value,
)
from neurols.analysis.metrics import (
    compute_auc,
    compute_success_rate,
    compute_time_to_target,
    summarize_trajectory,
)
from neurols.analysis.multi_agent_study import (
    DEFAULT_MULTIAGENT_MODELS,
    ModelSpec,
    MultiAgentRunRecord,
    MultiAgentStudy,
    MultiAgentStudyResult,
)
from neurols.analysis.plotting import (
    plot_convergence_curves,
    plot_final_fitness_boxplots,
    plot_fitness_vs_agents,
    plot_multiagent_diversity,
    plot_neural_feature_importance,
    plot_training_convergence,
)
from neurols.cli.app import app, main
from neurols.core.device import (
    format_device,
    format_device_message,
    get_default_device,
    is_gpu_available,
    resolve_device,
)
from neurols.core.group import GroupConfig, GroupContext, GroupMetrics
from neurols.core.problem import BaseProblem, BatchedProblem
from neurols.core.runner import BatchedRunner, TraditionalRunner
from neurols.core.trajectory import Trajectory
from neurols.problems.nk_landscape import MultiNKLandscape, NKLandscape
from neurols.problems.onemax import OneMax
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
    Net,
    NeuralLocalSearchStrategy,
    PolicySpec,
    compute_action_peer_deltas,
    compute_normalized_ranks,
    create_policy,
)
from neurols.strategies.registry import (
    CLASSICAL_REGISTRY,
    create_classical_strategy,
    resolve_strategy,
)
from neurols.strategies.tuning import HyperparameterTuner, TuningResult, TuningTrial
from neurols.training.base import BaseOptimizer, GenerationRecord, TrainResult
from neurols.training.cma_es import CMAESOptimizer
from neurols.types import (
    Device,
    DeviceType,
    HyperparameterSpec,
    MoveResult,
    NeighborhoodType,
    StepRecord,
    StoppingCriteria,
    TerminationReason,
)

__version__ = "0.1.0"

__all__ = [
    # Problems
    "BaseProblem",
    "BatchedProblem",
    "NKLandscape",
    "MultiNKLandscape",
    "OneMax",
    "NeighborhoodType",
    # Core & Multi-Agent
    "GroupConfig",
    "GroupContext",
    "GroupMetrics",
    "BatchedRunner",
    "TraditionalRunner",
    "Trajectory",
    "StepRecord",
    "MoveResult",
    "Device",
    "DeviceType",
    "get_default_device",
    "resolve_device",
    "format_device",
    "format_device_message",
    "is_gpu_available",
    "StoppingCriteria",
    "TerminationReason",
    # Strategies & Registry
    "BaseStrategy",
    "HillClimber",
    "FirstImprovement",
    "WorstImprovement",
    "Emerging",
    "RandomWalk",
    "TabuSearch",
    "CLASSICAL_REGISTRY",
    "create_classical_strategy",
    "resolve_strategy",
    "HyperparameterSpec",
    "HyperparameterTuner",
    "TuningResult",
    "TuningTrial",
    # Neural Strategies & Policies
    "NeuralLocalSearchStrategy",
    "FeatureConfig",
    "FeatureExtractor",
    "compute_action_peer_deltas",
    "compute_normalized_ranks",
    "BaseNeuralPolicy",
    "LinearScorer",
    "MLPPolicy",
    "InvariantNNet",
    "Net",
    "InvariantModule",
    "POLICY_REGISTRY",
    "PolicySpec",
    "create_policy",
    # Training & Neuroevolution
    "BaseOptimizer",
    "CMAESOptimizer",
    "GenerationRecord",
    "TrainResult",
    "MultiAgentStudy",
    "MultiAgentStudyResult",
    "ModelSpec",
    "DEFAULT_MULTIAGENT_MODELS",
    "MultiAgentRunRecord",
    # Analysis & Plotting
    "ExperimentLogger",
    "ComparisonResult",
    "summarize_trajectory",
    "compute_auc",
    "compute_success_rate",
    "compute_time_to_target",
    "plot_convergence_curves",
    "plot_final_fitness_boxplots",
    "plot_fitness_vs_agents",
    "plot_multiagent_diversity",
    "plot_training_convergence",
    "plot_neural_feature_importance",
    "explain_decision",
    "compute_feature_sensitivities",
    "ModelInspector",
    "RealNKSession",
    "FeatureInspectionInfo",
    "SingleActionEvaluation",
    "SensitivityCurveResult",
    "SensitivitySurfaceResult",
    "get_feature_metadata",
    "sample_feature_value",
    # CLI
    "app",
    "main",
]
