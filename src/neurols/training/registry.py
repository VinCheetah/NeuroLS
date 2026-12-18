"""Model Checkpoint Registry and Experiment Storage for NeuroLS.

Provides structured saving, loading, listing, and deletion of trained neural
local search strategies with full reproducibility manifests.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.training.base import GenerationRecord, TrainResult
from neurols.types import DeviceType

DEFAULT_CHECKPOINT_ROOT = Path("checkpoints")


@dataclass
class ModelManifest:
    """Full reproducibility manifest for a trained neural strategy."""

    experiment_name: str
    model_name: str
    created_at: str
    problem_config: dict[str, Any]
    strategy_config: dict[str, Any]
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    weights: list[float]
    training_history: list[dict[str, Any]] = field(default_factory=list)
    file_path: Path | None = None

    @property
    def best_fitness(self) -> float:
        return float(self.metrics.get("best_fitness", 0.0))

    @property
    def policy_type(self) -> str:
        return str(self.strategy_config.get("policy_type", "unknown"))

    @property
    def features_summary(self) -> str:
        feats = self.strategy_config.get("features")
        if isinstance(feats, list):
            return ",".join(feats)
        return str(feats or "default")

    @property
    def n(self) -> int:
        return int(self.problem_config.get("n", 0))

    @property
    def k(self) -> int:
        return int(self.problem_config.get("k", 0))

    @property
    def n_agents(self) -> int:
        return int(self.strategy_config.get("n_agents", 1))

    @property
    def stopping_conditions(self) -> dict[str, Any]:
        return self.strategy_config.get("stopping_conditions", {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": "2.0",
            "experiment_name": self.experiment_name,
            "model_name": self.model_name,
            "created_at": self.created_at,
            "problem_config": self.problem_config,
            "strategy_config": self.strategy_config,
            "training_config": self.training_config,
            "metrics": self.metrics,
            "weights": self.weights,
            "training_history": self.training_history,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], file_path: Path | None = None) -> ModelManifest:
        if "strategy_config" not in data or "weights" not in data:
            raise ValueError(f"Invalid model manifest format in {file_path or '<dict>'}")
        return cls(
            experiment_name=data.get("experiment_name", "default"),
            model_name=data.get("model_name", "unnamed_model"),
            created_at=data.get("created_at", datetime.datetime.now().isoformat()),
            problem_config=data.get("problem_config", {}),
            strategy_config=data["strategy_config"],
            training_config=data.get("training_config", {}),
            metrics=data.get("metrics", {}),
            weights=data["weights"],
            training_history=data.get("training_history", []),
            file_path=file_path,
        )


def save_model_checkpoint(
    strategy: NeuralLocalSearchStrategy,
    train_result: TrainResult,
    experiment_name: str = "default_experiment",
    model_name: str | None = None,
    problem_config: dict[str, Any] | None = None,
    training_config: dict[str, Any] | None = None,
    base_dir: str | Path = DEFAULT_CHECKPOINT_ROOT,
) -> Path:
    """Save a reproducible model checkpoint and manifest to the local registry."""
    base_path = Path(base_dir)
    exp_dir = base_path / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    name = model_name or strategy.name.replace(" ", "_")
    target_path = exp_dir / f"{name}.json"

    stopping_cond: dict[str, Any] = {
        "max_steps": strategy.max_steps,
        "stop_at_local_optimum": strategy.stop_at_local_optimum,
    }
    if training_config and "eval_steps" in training_config:
        stopping_cond["eval_steps"] = training_config["eval_steps"]

    strat_cfg: dict[str, Any] = {
        "strategy_type": "neural",
        "policy_type": strategy.policy_type,
        "features": list(strategy.feature_config.features),
        "memory_horizon": strategy.feature_config.memory_horizon,
        "problem_dim": strategy.feature_config.problem_dim,
        "hidden_layers": list(strategy.hidden_layers),
        "n_agents": strategy.n_agents,
        "stopping_conditions": stopping_cond,
        "remix": strategy.remix,
        "rescale": strategy.rescale,
    }

    prob_cfg = problem_config or {"problem_type": "nk_landscape", "n": 0, "k": 0}
    train_cfg = training_config or {
        "optimizer": "cma_es",
        "total_generations": train_result.total_generations,
        "total_evaluations": train_result.total_evaluations,
    }
    metrics = {
        "best_fitness": float(train_result.best_fitness),
        "total_generations": train_result.total_generations,
        "total_evaluations": train_result.total_evaluations,
        "total_time_seconds": float(train_result.total_time_seconds),
    }
    history_records = [
        asdict(rec) if isinstance(rec, GenerationRecord) else rec for rec in train_result.history
    ]

    manifest = ModelManifest(
        experiment_name=experiment_name,
        model_name=name,
        created_at=datetime.datetime.now().isoformat(),
        problem_config=prob_cfg,
        strategy_config=strat_cfg,
        training_config=train_cfg,
        metrics=metrics,
        weights=train_result.best_weights.tolist(),
        training_history=history_records,
        file_path=target_path,
    )

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)

    return target_path


def resolve_model_path(
    query: str | Path,
    base_dir: str | Path = DEFAULT_CHECKPOINT_ROOT,
) -> Path:
    """Resolve a query ('path.json', 'exp:model', 'exp/model', or 'model') to a checkpoint path."""
    p = Path(query)
    if p.exists() and p.is_file():
        return p

    base_path = Path(base_dir)
    query_str = str(query)

    if ":" in query_str:
        exp, model = query_str.split(":", 1)
        for candidate in (base_path / exp / f"{model}.json", base_path / exp / model):
            if candidate.exists() and candidate.is_file():
                return candidate

    if "/" in query_str:
        for candidate in (base_path / f"{query_str}.json", base_path / query_str):
            if candidate.exists() and candidate.is_file():
                return candidate

    for pattern in (f"**/{query_str}.json", f"**/{query_str}"):
        matches = [m for m in base_path.glob(pattern) if m.is_file()]
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not find model checkpoint for '{query}' in '{base_path.resolve()}'."
    )


def load_model_checkpoint(
    query_or_path: str | Path,
    base_dir: str | Path = DEFAULT_CHECKPOINT_ROOT,
    override_n_agents: int | None = None,
    device: DeviceType | None = None,
) -> tuple[NeuralLocalSearchStrategy, ModelManifest]:
    """Load a trained model checkpoint and recreate its NeuralLocalSearchStrategy with weights."""
    path = resolve_model_path(query_or_path, base_dir=base_dir)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    manifest = ModelManifest.from_dict(data, file_path=path)
    strat_cfg = manifest.strategy_config

    n_agents = override_n_agents or int(strat_cfg.get("n_agents", 1))
    saved_problem_dim = strat_cfg.get("problem_dim")
    if saved_problem_dim is None and manifest.n > 0:
        saved_problem_dim = manifest.n
    strategy = NeuralLocalSearchStrategy(
        policy_type=strat_cfg["policy_type"],
        features=strat_cfg.get("features"),
        memory_horizon=strat_cfg.get("memory_horizon"),
        problem_dim=saved_problem_dim,
        n_agents=n_agents,
        hidden_layers=tuple(strat_cfg.get("hidden_layers", (10, 5))),
        remix=bool(strat_cfg.get("remix", True)),
        rescale=bool(strat_cfg.get("rescale", True)),
        max_steps=strat_cfg.get("stopping_conditions", {}).get("max_steps", 500),
        stop_at_local_optimum=bool(
            strat_cfg.get("stopping_conditions", {}).get("stop_at_local_optimum", False)
        ),
        name=manifest.model_name,
        device=device,
    )

    weights = np.array(manifest.weights, dtype=np.float32)
    strategy.set_weights_vector(weights)
    return strategy, manifest


def list_saved_models(
    base_dir: str | Path = DEFAULT_CHECKPOINT_ROOT,
    experiment_name: str | None = None,
) -> list[ModelManifest]:
    """List all saved model manifests in the registry, optionally filtered by experiment."""
    base_path = Path(base_dir)
    if not base_path.exists():
        return []

    manifests: list[ModelManifest] = []
    pattern = f"{experiment_name}/*.json" if experiment_name else "**/*.json"

    for json_file in base_path.glob(pattern):
        try:
            with open(json_file, encoding="utf-8") as f:
                data = json.load(f)
            if "manifest_version" in data and "weights" in data:
                manifests.append(ModelManifest.from_dict(data, file_path=json_file))
        except Exception:
            continue

    manifests.sort(key=lambda m: m.created_at, reverse=True)
    return manifests


def delete_saved_model(
    query_or_path: str | Path,
    base_dir: str | Path = DEFAULT_CHECKPOINT_ROOT,
) -> bool:
    """Delete a saved model checkpoint from disk."""
    try:
        path = resolve_model_path(query_or_path, base_dir=base_dir)
        path.unlink()
        return True
    except FileNotFoundError:
        return False
