"""Multi-agent and multi-model comparative experimental framework.

Compares neural local search architectures (LinearScorer, MLPPolicy, InvariantNNet)
and classical baselines across different agent population sizes, with and without
information sharing, under customizable stopping criteria.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from neurols.analysis.metrics import bootstrap_ci, compute_paired_rankings
from neurols.analysis.plotting import (
    plot_fitness_vs_agents,
    plot_multi_training_convergence,
    plot_multiagent_diversity,
    plot_sharing_gain_bars,
    plot_step_trajectories,
)
from neurols.core.device import resolve_device
from neurols.core.group import GroupConfig
from neurols.core.problem import BatchedProblem
from neurols.core.runner import BatchedRunner
from neurols.core.trajectory import Trajectory
from neurols.strategies.base import BaseStrategy
from neurols.strategies.neural.features import FEATURE_REGISTRY, FeatureConfig
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.strategies.registry import (
    create_classical_strategy,
    is_classical_strategy,
    parse_hidden_layers,
)
from neurols.training.base import GenerationRecord, TrainResult
from neurols.training.cma_es import CMAESOptimizer
from neurols.training.registry import load_model_checkpoint, save_model_checkpoint
from neurols.types import DeviceType, StoppingCriteria


@dataclass
class ModelSpec:
    """Specification of a strategy or neural model variant."""

    name: str
    model_type: Literal["neural", "classical"] = "neural"
    policy_type: str = "mlp"
    features: str | list[str] | None = None
    hidden_layers: tuple[int, ...] = (5, 5, 5)
    n_agents: int = 1
    memory_horizon: int | None = None
    problem_dim: int | None = None
    description: str = ""

    def to_strategy(
        self,
        n_agents: int = 1,
        steps: int = 100,
        seed: int | None = None,
        device: DeviceType | None = None,
        problem_dim: int | None = None,
    ) -> BaseStrategy:
        """Instantiate a runnable BaseStrategy from this ModelSpec."""
        agents = max(self.n_agents, n_agents)
        if self.model_type == "classical":
            return create_classical_strategy(
                self.name,
                max_steps=steps,
                seed=seed,
                display_name=self.name,
            )

        effective_dim = problem_dim if problem_dim is not None else self.problem_dim
        feat_cfg = FeatureConfig.from_specs(
            self.features,
            memory_horizon=self.memory_horizon,
            problem_dim=effective_dim,
        )
        return NeuralLocalSearchStrategy(
            name=self.name,
            policy_type=self.policy_type,  # type: ignore[arg-type]
            feature_config=feat_cfg,
            hidden_layers=self.hidden_layers,
            n_agents=agents,
            max_steps=steps,
            seed=seed,
            device=device,
        )

    @classmethod
    def parse(cls, spec_str: str, default_idx: int = 1) -> ModelSpec:
        """Parse a CLI model specification string into a ModelSpec.

        Supports:
        - Key-value format: "name=Net,policy=mlp,features=@basic,agents=4"
        - Classical name: "HillClimber", "TabuSearch"
        - Saved checkpoint reference: "exp:model", "path/to/ckpt.json"
        """
        raw = spec_str.strip()
        if "=" in raw:
            tokens = [t.strip() for t in raw.replace(";", ",").split(",") if t.strip()]
            params: dict[str, str] = {}
            features_list: list[str] = []
            last_key: str | None = None
            for token in tokens:
                if "=" in token:
                    k, v = token.split("=", 1)
                    k_clean = k.strip().lower()
                    v_clean = v.strip()
                    last_key = k_clean
                    if k_clean in ("feature", "features", "feat"):
                        features_list.append(v_clean)
                    else:
                        params[k_clean] = v_clean
                elif last_key in ("hidden", "hidden_layers"):
                    params[last_key] = f"{params[last_key]},{token}"
                else:
                    features_list.append(token)

            name = params.get("name", f"Model_{default_idx}")
            agents_str = params.get("agents", params.get("m", params.get("n_agents", "1")))
            try:
                model_agents = max(1, int(agents_str))
            except ValueError:
                model_agents = 1

            m_type = params.get("type", params.get("model_type", "neural")).lower()
            if m_type == "classical" or is_classical_strategy(name):
                return cls(
                    name=name,
                    model_type="classical",
                    n_agents=model_agents,
                    description=params.get("description", "Classical strategy"),
                )

            policy_type = params.get("policy", params.get("policy_type", "mlp"))
            hidden_raw = params.get("hidden", params.get("hidden_layers", "10,5"))
            hidden_layers = parse_hidden_layers(hidden_raw) or (10, 5)
            features_str = ",".join(features_list) if features_list else None
            horizon_raw = params.get("memory_horizon", params.get("horizon"))
            memory_horizon: int | None = None
            if horizon_raw is not None:
                try:
                    memory_horizon = max(1, int(horizon_raw))
                except ValueError:
                    memory_horizon = None
            return cls(
                name=name,
                model_type="neural",
                policy_type=policy_type,
                features=features_str,
                hidden_layers=hidden_layers,
                n_agents=model_agents,
                memory_horizon=memory_horizon,
                description=params.get("description", f"{policy_type} neural policy"),
            )

        if is_classical_strategy(raw):
            return cls(name=raw, model_type="classical", description="Classical baseline")

        if raw.endswith(".json"):
            return cls(
                name=raw,
                model_type="neural",
                description=f"Saved checkpoint: {raw}",
            )

        if ":" in raw or "/" in raw:
            return cls(
                name=raw,
                model_type="neural",
                description=f"Saved model: {raw}",
            )

        return cls(
            name=raw,
            model_type="neural",
            policy_type="mlp",
            description=f"Model or checkpoint query: {raw}",
        )


BASELINES_SUITE: list[ModelSpec] = [
    ModelSpec(
        name="HillClimber",
        model_type="classical",
        description="Steepest ascent greedy hill climber.",
    ),
    ModelSpec(
        name="FirstImprovement",
        model_type="classical",
        description="First improving neighbor local search.",
    ),
    ModelSpec(
        name="TabuSearch",
        model_type="classical",
        description="Tabu Search with short-term tenure memory.",
    ),
    ModelSpec(
        name="RandomWalk",
        model_type="classical",
        description="Unbiased random walk exploration.",
    ),
]

FEATURES_STUDY_SUITE: list[ModelSpec] = [
    ModelSpec(
        name="MLP_Sharing",
        model_type="neural",
        policy_type="mlp",
        features="@basic,peer_deltas",
        description="MLP (10, 5) with dual-pole delta ranks and peer distance deltas.",
    ),
    ModelSpec(
        name="MLP_RankedDelta",
        model_type="neural",
        policy_type="mlp",
        features="ranked_delta",
        description="MLP (10, 5) using dual-pole normalized ranks only.",
    ),
    ModelSpec(
        name="MLP_DeltaOnly",
        model_type="neural",
        policy_type="mlp",
        features="delta",
        description="MLP (10, 5) using raw delta fitness only.",
    ),
    ModelSpec(
        name="HillClimber",
        model_type="classical",
        description="Classical Greedy Steepest Ascent baseline.",
    ),
    ModelSpec(
        name="TabuSearch",
        model_type="classical",
        description="Classical Tabu Search baseline.",
    ),
]

ARCHITECTURES_SUITE: list[ModelSpec] = [
    ModelSpec(
        name="Linear_Basic",
        model_type="neural",
        policy_type="linear",
        features="@basic",
        description="Interpretable linear policy combining delta and ranked_delta.",
    ),
    ModelSpec(
        name="MLP_Basic",
        model_type="neural",
        policy_type="mlp",
        features="@basic",
        description="MLP (10, 5) scoring each candidate move independently.",
    ),
    ModelSpec(
        name="Invariant_Basic",
        model_type="neural",
        policy_type="invariant",
        features="@basic",
        description="Permutation-equivariant DeepSets network (10, 5).",
    ),
    ModelSpec(
        name="MLP_Sharing",
        model_type="neural",
        policy_type="mlp",
        features="@basic,peer_deltas",
        description="MLP (10, 5) with peer distance sharing.",
    ),
    ModelSpec(
        name="HillClimber",
        model_type="classical",
        description="Classical Greedy Steepest Ascent baseline.",
    ),
    ModelSpec(
        name="TabuSearch",
        model_type="classical",
        description="Tabu Search baseline.",
    ),
]

FULL_COMPARISON_SUITE: list[ModelSpec] = [
    ModelSpec(
        name="Linear_Basic",
        model_type="neural",
        policy_type="linear",
        features="@basic",
        description="Linear policy scoring delta and ranked_delta.",
    ),
    ModelSpec(
        name="MLP_Sharing",
        model_type="neural",
        policy_type="mlp",
        features="@basic,peer_deltas",
        description="MLP (10, 5) with peer distance delta sharing.",
    ),
    ModelSpec(
        name="Invariant_Sharing",
        model_type="neural",
        policy_type="invariant",
        features="@basic,peer_deltas",
        description="Invariant DeepSets network (10, 5) with peer distance sharing.",
    ),
    ModelSpec(
        name="MLP_RankedDelta",
        model_type="neural",
        policy_type="mlp",
        features="ranked_delta",
        description="Scale-invariant normalized ranks per action.",
    ),
    ModelSpec(
        name="HillClimber",
        model_type="classical",
        description="Greedy Steepest Ascent baseline.",
    ),
    ModelSpec(
        name="TabuSearch",
        model_type="classical",
        description="Tabu Search baseline.",
    ),
]

DEFAULT_MULTIAGENT_MODELS: list[ModelSpec] = [
    ModelSpec(
        name="MLP_Sharing",
        model_type="neural",
        policy_type="mlp",
        features="@basic,peer_deltas",
        description="MLP (10, 5) with peer distance sharing.",
    ),
    ModelSpec(
        name="Invariant_Sharing",
        model_type="neural",
        policy_type="invariant",
        features="@basic,peer_deltas",
        description="Invariant DeepSets network (10, 5) with peer distance sharing.",
    ),
    ModelSpec(
        name="Linear_Basic",
        model_type="neural",
        policy_type="linear",
        features="@basic",
        description="Linear neural model with delta and ranked_delta.",
    ),
    ModelSpec(
        name="HillClimber",
        model_type="classical",
        description="Greedy Steepest Ascent baseline.",
    ),
    ModelSpec(
        name="TabuSearch",
        model_type="classical",
        description="Tabu Search baseline.",
    ),
]


def get_study_suite(preset: str) -> list[ModelSpec]:
    """Retrieve predefined model suites by preset name."""
    p = preset.strip().lower().replace("-", "_")
    if p in ("baselines", "baseline"):
        return list(BASELINES_SUITE)
    if p in ("features", "ablation"):
        return list(FEATURES_STUDY_SUITE)
    if p in ("architectures", "arch"):
        return list(ARCHITECTURES_SUITE)
    if p in ("full", "all"):
        return list(FULL_COMPARISON_SUITE)
    if p in ("multiagent", "multi"):
        return list(DEFAULT_MULTIAGENT_MODELS)
    return list(ARCHITECTURES_SUITE)


@dataclass
class MultiAgentRunRecord:
    """Record of a single experimental condition."""

    model_name: str
    n_agents: int
    share_info: bool
    is_group_aware: bool
    mean_team_best_fitness: float
    std_team_best_fitness: float
    mean_agent_fitness: float
    mean_diversity: float
    mean_steps: float
    mean_evaluations: int
    mean_elapsed_seconds: float
    termination_reasons: dict[str, int] = field(default_factory=dict)
    evaluations_per_group: int = 0
    ci95_low: float = 0.0
    ci95_high: float = 0.0
    mean_rank: float | None = None
    first_place_rate: float | None = None
    strict_first_place_rate: float | None = None
    always_first: bool = False
    p_value_vs_best: float | None = None


@dataclass
class MultiAgentStudyResult:
    """Complete results of a multi-agent comparative study."""

    experiment_name: str
    problem_dimension: int
    agent_counts: list[int]
    sharing_modes: list[bool]
    stopping_criteria: dict[str, Any]
    records: list[MultiAgentRunRecord]
    trajectories: dict[str, Trajectory] = field(default_factory=dict)
    training_histories: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    paired_rankings_by_agents: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "problem_dimension": self.problem_dimension,
            "agent_counts": self.agent_counts,
            "sharing_modes": self.sharing_modes,
            "stopping_criteria": self.stopping_criteria,
            "records": [asdict(r) for r in self.records],
            "paired_rankings_by_agents": self.paired_rankings_by_agents,
            "training_histories": self.training_histories,
        }

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


class MultiAgentStudy:
    """Orchestrates comparative multi-model, multi-agent experiments."""

    def __init__(
        self,
        train_problem: BatchedProblem,
        test_problem: BatchedProblem,
        agent_counts: list[int] | None = None,
        sharing_modes: list[bool] | None = None,
        models: list[ModelSpec] | None = None,
        stopping_criteria: StoppingCriteria | None = None,
        train_generations: int = 8,
        train_popsize: int = 10,
        train_eval_steps: int = 40,
        train_eval_restarts: int = 6,
        train_sigma0: float = 0.5,
        test_restarts: int = 12,
        seed: int = 42,
        device: DeviceType | None = None,
    ) -> None:
        if device is not None:
            target = resolve_device(device)
            train_problem = train_problem.to(target)
            test_problem = test_problem.to(target)
        self.train_problem = train_problem
        self.test_problem = test_problem
        self.agent_counts = agent_counts or [1, 4, 10]
        self.sharing_modes = sharing_modes if sharing_modes is not None else [True, False]
        self.models = models or DEFAULT_MULTIAGENT_MODELS
        self.stopping_criteria = stopping_criteria or StoppingCriteria(max_steps=50)
        self.train_generations = train_generations
        self.train_popsize = train_popsize
        self.train_eval_steps = train_eval_steps
        self.train_eval_restarts = train_eval_restarts
        self.train_sigma0 = train_sigma0
        self.test_restarts = test_restarts
        self.seed = seed

    def _train_model(
        self,
        spec: ModelSpec,
        n_agents: int,
        share_info: bool,
        train_callback: Callable[[GenerationRecord], None] | None = None,
    ) -> tuple[BaseStrategy, TrainResult | None]:
        """Instantiate and optionally pre-train the model with CMA-ES."""
        if spec.model_type == "classical":
            return spec.to_strategy(n_agents=n_agents, seed=self.seed), None

        if self.train_generations == 0:
            try:
                loaded_strat, _ = load_model_checkpoint(
                    spec.name,
                    override_n_agents=n_agents,
                    device=self.test_problem.device,
                )
                return loaded_strat, None
            except FileNotFoundError:
                pass

        group_cfg = GroupConfig(n_agents=n_agents, share_info=share_info)
        feat_cfg = FeatureConfig.from_specs(
            spec.features,
            memory_horizon=spec.memory_horizon,
            problem_dim=spec.problem_dim or self.train_problem.dimension,
        )

        strategy = NeuralLocalSearchStrategy(
            name=f"{spec.name}_M{n_agents}",
            policy_type=spec.policy_type,  # type: ignore[arg-type]
            feature_config=feat_cfg,
            hidden_layers=spec.hidden_layers,
            n_agents=n_agents,
            max_steps=self.train_eval_steps,
            seed=self.seed,
            device=self.train_problem.device,
        )

        if self.train_generations > 0:
            optimizer = CMAESOptimizer(
                strategy=strategy,
                problem=self.train_problem,
                eval_restarts=self.train_eval_restarts,
                eval_steps=self.train_eval_steps,
                population_size=self.train_popsize,
                sigma0=self.train_sigma0,
                group_config=group_cfg,
                seed=self.seed + n_agents * 100,
            )
            res = optimizer.train(
                n_generations=self.train_generations,
                callback=train_callback,
            )
            return strategy, res

        return strategy, None

    def run(
        self,
        output_dir: Path | str = "experiments/multi_agent_study",
        progress_callback: Callable[[str, int, int], None] | None = None,
        train_callback: Callable[[str, int, int, GenerationRecord], None] | None = None,
        save_checkpoints: bool = True,
    ) -> MultiAgentStudyResult:
        """Run the full comparative study across all conditions."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        records: list[MultiAgentRunRecord] = []
        trajectories: dict[str, Trajectory] = {}
        training_histories: dict[str, list[dict[str, Any]]] = {}
        raw_training_histories: dict[str, list[GenerationRecord]] = {}

        conditions: list[tuple[ModelSpec, int, bool, bool]] = []
        for spec in self.models:
            for m in self.agent_counts:
                feat_cfg = FeatureConfig.from_specs(spec.features)
                is_group_aware = (
                    spec.model_type == "neural"
                    and m > 1
                    and any(
                        FEATURE_REGISTRY[f].is_multi_agent
                        for f in feat_cfg.features
                        if f in FEATURE_REGISTRY
                    )
                )

                if not is_group_aware:
                    conditions.append((spec, m, False, False))
                else:
                    for share in self.sharing_modes:
                        conditions.append((spec, m, share, True))

        total_conditions = len(conditions)

        for cond_idx, (spec, m, share, is_group_aware) in enumerate(conditions, 1):
            cond_desc = (
                f"{spec.name} | M={m} | Sharing={'✓' if share else '✗'}"
                if is_group_aware
                else f"{spec.name} | M={m} | (Agnostic)"
            )
            if progress_callback:
                progress_callback(cond_desc, cond_idx, total_conditions)

            def _inner_train_cb(rec: GenerationRecord, current_desc: str = cond_desc) -> None:
                if train_callback is not None:
                    train_callback(current_desc, rec.generation + 1, self.train_generations, rec)

            strategy, train_res = self._train_model(
                spec,
                n_agents=m,
                share_info=share,
                train_callback=_inner_train_cb if train_callback else None,
            )

            if train_res is not None and train_res.history:
                hist_key = f"{spec.name}_M{m}_{'sharing' if share else 'noshare'}"
                training_histories[hist_key] = [asdict(h) for h in train_res.history]
                raw_training_histories[hist_key] = train_res.history
                if save_checkpoints and isinstance(strategy, NeuralLocalSearchStrategy):
                    save_model_checkpoint(
                        strategy=strategy,
                        train_result=train_res,
                        experiment_name="multiagent_study",
                        model_name=hist_key,
                        problem_config={
                            "n": self.train_problem.dimension,
                            "k": getattr(self.train_problem, "k", 0),
                            "seed": self.seed,
                        },
                        training_config={
                            "optimizer": "cma_es",
                            "eval_steps": self.train_eval_steps,
                            "eval_restarts": self.train_eval_restarts,
                            "generations": self.train_generations,
                            "popsize": self.train_popsize,
                            "sigma0": self.train_sigma0,
                            "n_agents": m,
                            "share_info": share,
                            "seed": self.seed,
                        },
                        base_dir=out_path / "checkpoints",
                    )

            group_cfg = GroupConfig(n_agents=m, share_info=share)
            runner = BatchedRunner(
                problem=self.test_problem,
                strategy=strategy,
                stopping_criteria=self.stopping_criteria,
                group_config=group_cfg,
                record_history=True,
            )

            test_n_instances = int(getattr(self.test_problem, "n_instances", 1))
            g_test = torch.Generator(device=self.test_problem.device)
            if self.seed is not None:
                g_test.manual_seed(self.seed + m * 1000)
            init_s = self.test_problem.sample_initial_states(
                (test_n_instances * self.test_restarts * m,), generator=g_test
            )

            traj = runner.run(
                n_instances=test_n_instances,
                n_restarts=self.test_restarts,
                initial_states=init_s,
                seed=self.seed + m * 1000,
            )
            traj_key = (
                f"{spec.name}_M{m}_{'sharing' if share else 'noshare'}"
                if is_group_aware
                else f"{spec.name}_M{m}"
            )
            trajectories[traj_key] = traj

            team_best_per_group = traj.group_best_fitness.detach().cpu().numpy()

            mean_team_best = float(np.mean(team_best_per_group))
            std_team_best = float(np.std(team_best_per_group))
            ci_low, ci_high = bootstrap_ci(team_best_per_group)
            mean_agent_fit = float(traj.final_mean_fitness)
            mean_div = float(np.mean(traj.diversity_history)) if traj.diversity_history else 0.0
            mean_steps_val = float(traj.steps_taken.float().mean().item())

            m_label = f"{re.sub(r'_M\d+$', '', spec.name)}_M{m}"
            records.append(
                MultiAgentRunRecord(
                    model_name=m_label,
                    n_agents=m,
                    share_info=share,
                    is_group_aware=is_group_aware,
                    mean_team_best_fitness=mean_team_best,
                    std_team_best_fitness=std_team_best,
                    mean_agent_fitness=mean_agent_fit,
                    mean_diversity=mean_div,
                    mean_steps=mean_steps_val,
                    mean_evaluations=traj.total_evaluations,
                    evaluations_per_group=traj.evaluations_per_group or traj.total_evaluations,
                    mean_elapsed_seconds=traj.elapsed_seconds,
                    termination_reasons={traj.termination_reason: 1},
                    ci95_low=ci_low,
                    ci95_high=ci_high,
                )
            )

        # Compute paired per-start rankings within each agent count M
        paired_by_m: dict[str, dict[str, Any]] = {}
        record_key_pairs: list[tuple[MultiAgentRunRecord, str]] = list(
            zip(records, trajectories.keys(), strict=False)
        )
        for m_val in sorted({r.n_agents for r in records}):
            sub_trajs = {
                t_key: trajectories[t_key]
                for rec, t_key in record_key_pairs
                if rec.n_agents == m_val
            }
            if len(sub_trajs) >= 2:
                pr = compute_paired_rankings(sub_trajs)
                paired_by_m[f"M{m_val}"] = pr
                per_s = pr.get("per_strategy", {})
                for rec, t_key in record_key_pairs:
                    if rec.n_agents == m_val and t_key in per_s:
                        info = per_s[t_key]
                        rec.mean_rank = info["mean_rank"]
                        rec.first_place_rate = info["first_place_rate"]
                        rec.strict_first_place_rate = info["strict_first_place_rate"]
                        rec.always_first = info["always_first"]
                        rec.p_value_vs_best = info["p_value_vs_best"]

        result = MultiAgentStudyResult(
            experiment_name="MultiAgent_Architecture_Comparison",
            problem_dimension=self.test_problem.dimension,
            agent_counts=self.agent_counts,
            sharing_modes=self.sharing_modes,
            stopping_criteria=asdict(self.stopping_criteria),
            records=records,
            trajectories=trajectories,
            training_histories=training_histories,
            paired_rankings_by_agents=paired_by_m,
        )

        result.save(out_path / "study_results.json")

        unique_agent_counts = {r.n_agents for r in records}
        has_multiagent = any(r.n_agents > 1 for r in records)
        has_sharing_pairs = any(
            any(r.model_name == mod and r.n_agents == m and r.share_info for r in records)
            and any(r.model_name == mod and r.n_agents == m and not r.share_info for r in records)
            for mod in {r.model_name for r in records if r.is_group_aware}
            for m in unique_agent_counts
            if m > 1
        )

        if len(unique_agent_counts) > 1:
            plot_fitness_vs_agents(
                records=records,
                save_path=out_path / "fitness_vs_agents.png",
                title=f"Best fitness vs. number of agents (N={self.test_problem.dimension})",
            )
        if has_sharing_pairs:
            plot_sharing_gain_bars(
                records=records,
                save_path=out_path / "sharing_gain.png",
                title="Gain from information sharing by group size",
            )
        plot_step_trajectories(
            trajectories=trajectories,
            save_path=out_path / "step_convergence.png",
            title="Convergence across conditions",
        )
        if has_multiagent:
            plot_multiagent_diversity(
                trajectories=trajectories,
                save_path=out_path / "diversity_dynamics.png",
                title="Group diversity across models",
            )
        if raw_training_histories:
            plot_multi_training_convergence(
                histories=raw_training_histories,
                save_path=out_path / "training_curves.png",
                title="Training progress across models",
            )

        return result
