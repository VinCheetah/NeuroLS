"""Standardized storage for individual experiment run results and paired score arrays.

Each run lives in ``<runs_root>/<run_id>/`` with::

    <run_id>/
    ├── meta.json        # Full canonical config, signatures, metrics, status
    └── scores.npz       # Compact numpy arrays: group_best_fitness, mean_best_history, etc.

Because every run records canonical ``problem.signature``, ``budget.signature``,
``comparison_group``, and ``scaling_group`` alongside its per-group ``group_best_fitness``
vector, runs executed in separate Slurm jobs or separate campaigns can be cleanly
aggregated and statistically compared with exact paired Wilcoxon tests.
"""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from neurols.storage.model_store import _atomic_write_json
from neurols.storage.naming import resolve_workspace_root


@dataclass
class RunRecord:
    """Canonical record of a single strategy evaluation run."""

    run_id: str
    strategy_name: str
    strategy_type: str  # "classical" | "neural"
    comparison_group: str
    scaling_group: str
    problem: dict[str, Any]
    budget: dict[str, Any]
    execution: dict[str, Any]
    metrics: dict[str, Any]
    status: str = "completed"
    campaign_id: str | None = None
    job_id: int | None = None
    model_id: str | None = None
    policy_type: str | None = None
    features: list[str] = field(default_factory=list)
    hidden_layers: list[int] = field(default_factory=list)
    is_group_aware: bool = False
    training: dict[str, Any] | None = None
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    run_dir: Path | None = None

    @property
    def display_label(self) -> str:
        """Concise human-readable strategy label (distinguishing share/no-share when relevant)."""
        n_agents = int(self.execution.get("n_agents", 1))
        share = bool(self.execution.get("share_info", True))
        if n_agents > 1 and self.is_group_aware:
            suffix = "share" if share else "noshare"
            if not self.strategy_name.endswith(f"({suffix})"):
                return f"{self.strategy_name} ({suffix})"
        return self.strategy_name

    @property
    def n_agents(self) -> int:
        return int(self.execution.get("n_agents", 1))

    @property
    def share_info(self) -> bool:
        return bool(self.execution.get("share_info", True))

    @property
    def restarts(self) -> int:
        return int(self.execution.get("restarts", 1))

    @property
    def eval_seed(self) -> int:
        return int(self.execution.get("eval_seed", 42))

    @property
    def mean_best_fitness(self) -> float:
        return float(self.metrics.get("mean_best_fitness", 0.0))

    @property
    def std_best_fitness(self) -> float:
        return float(self.metrics.get("std_best_fitness", 0.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "campaign_id": self.campaign_id,
            "job_id": self.job_id,
            "status": self.status,
            "strategy_name": self.strategy_name,
            "strategy_type": self.strategy_type,
            "model_id": self.model_id,
            "policy_type": self.policy_type,
            "features": list(self.features),
            "hidden_layers": list(self.hidden_layers),
            "is_group_aware": bool(self.is_group_aware),
            "comparison_group": self.comparison_group,
            "scaling_group": self.scaling_group,
            "problem": self.problem,
            "budget": self.budget,
            "execution": self.execution,
            "metrics": self.metrics,
            "training": self.training,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], run_dir: Path | None = None) -> RunRecord:
        return cls(
            run_id=str(data["run_id"]),
            campaign_id=data.get("campaign_id"),
            job_id=data.get("job_id"),
            status=str(data.get("status", "completed")),
            strategy_name=str(data["strategy_name"]),
            strategy_type=str(data.get("strategy_type", "classical")),
            model_id=data.get("model_id"),
            policy_type=data.get("policy_type"),
            features=list(data.get("features") or []),
            hidden_layers=list(data.get("hidden_layers") or []),
            is_group_aware=bool(data.get("is_group_aware", False)),
            comparison_group=str(data["comparison_group"]),
            scaling_group=str(data["scaling_group"]),
            problem=dict(data.get("problem", {})),
            budget=dict(data.get("budget", {})),
            execution=dict(data.get("execution", {})),
            metrics=dict(data.get("metrics", {})),
            training=data.get("training"),
            created_at=str(data.get("created_at", "")),
            run_dir=run_dir,
        )


class RunStore:
    """Persistence manager for standardized run directories."""

    def __init__(self, root: str | Path | None = None) -> None:
        if root is None:
            self.root = resolve_workspace_root() / "runs"
        else:
            self.root = Path(root)

    def save_run(
        self,
        record: RunRecord,
        *,
        group_best_fitness: np.ndarray | list[float] | None = None,
        mean_best_history: np.ndarray | list[float] | None = None,
        mean_fitness_history: np.ndarray | list[float] | None = None,
        diversity_history: np.ndarray | list[float] | None = None,
        training_history: list[dict[str, Any]] | None = None,
    ) -> Path:
        """Atomically save a run's metadata and compact score arrays."""
        run_dir = self.root / record.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        record.run_dir = run_dir

        arrays: dict[str, np.ndarray] = {}
        if group_best_fitness is not None:
            arrays["group_best_fitness"] = np.asarray(group_best_fitness, dtype=np.float64)
        if mean_best_history is not None and len(mean_best_history) > 0:
            arrays["mean_best_history"] = np.asarray(mean_best_history, dtype=np.float64)
        if mean_fitness_history is not None and len(mean_fitness_history) > 0:
            arrays["mean_fitness_history"] = np.asarray(mean_fitness_history, dtype=np.float64)
        if diversity_history is not None and len(diversity_history) > 0:
            arrays["diversity_history"] = np.asarray(diversity_history, dtype=np.float64)

        if arrays:
            tmp_npz = run_dir / f".scores.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp_npz, **arrays)
            os.replace(tmp_npz, run_dir / "scores.npz")

        if training_history is not None:
            _atomic_write_json(run_dir / "training_history.json", training_history)

        _atomic_write_json(run_dir / "meta.json", record.to_dict())
        return run_dir

    @staticmethod
    def load_run(run_dir: str | Path) -> tuple[RunRecord, dict[str, np.ndarray]]:
        """Load a RunRecord and its score arrays from a run directory."""
        rdir = Path(run_dir)
        with open(rdir / "meta.json", encoding="utf-8") as f:
            data = json.load(f)
        record = RunRecord.from_dict(data, run_dir=rdir)

        arrays: dict[str, np.ndarray] = {}
        scores_path = rdir / "scores.npz"
        if scores_path.exists():
            with np.load(scores_path) as npz:
                for key in npz.files:
                    arrays[key] = np.asarray(npz[key], dtype=np.float64)
        return record, arrays

    @staticmethod
    def scan_runs(*roots: str | Path) -> list[tuple[RunRecord, dict[str, np.ndarray]]]:
        """Recursively discover all completed runs under one or more directories."""
        found: list[tuple[RunRecord, dict[str, np.ndarray]]] = []
        seen_dirs: set[Path] = set()

        for root in roots:
            root_path = Path(root)
            if not root_path.exists():
                continue
            for meta_file in sorted(root_path.glob("**/meta.json")):
                rdir = meta_file.parent.resolve()
                if rdir in seen_dirs:
                    continue
                try:
                    with open(meta_file, encoding="utf-8") as f:
                        data = json.load(f)
                    if "run_id" not in data or "comparison_group" not in data:
                        continue
                    rec, arrays = RunStore.load_run(rdir)
                    if rec.status == "completed":
                        found.append((rec, arrays))
                        seen_dirs.add(rdir)
                except Exception:
                    continue

        return found
