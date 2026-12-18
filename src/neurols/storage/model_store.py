"""Centralized, fast, Slurm-safe Model Store for NeuroLS neural strategies.

Layout under ``<workspace>/models/``::

    models/
    ├── index.json                 # Fast metadata catalog (reconstructible from manifests)
    └── <model_id>/
        ├── manifest.json          # Reproducibility metadata (no weight arrays)
        ├── weights.pt             # Compact float32 PyTorch tensor of policy weights
        └── history.json           # CMA-ES generation records

Atomic file replacement (write temp file + ``os.replace``) ensures safe concurrent
writes when multiple Slurm array jobs save models to a shared filesystem.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurols.storage.naming import (
    canonical_model_id,
    problem_signature,
    resolve_workspace_root,
    slugify,
)
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.training.base import GenerationRecord, TrainResult
from neurols.types import DeviceType


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON to ``path`` via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass
class ModelRecord:
    """Metadata manifest for a saved neural strategy in the ModelStore."""

    model_id: str
    experiment: str
    created_at: str
    problem_config: dict[str, Any]
    strategy_config: dict[str, Any]
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    tags: list[str] = field(default_factory=list)
    num_parameters: int = 0
    model_dir: Path | None = None

    @property
    def best_fitness(self) -> float:
        return float(self.metrics.get("best_fitness", 0.0))

    @property
    def policy_type(self) -> str:
        return str(self.strategy_config.get("policy_type", "unknown"))

    @property
    def features(self) -> list[str]:
        feats = self.strategy_config.get("features", [])
        return list(feats) if isinstance(feats, list) else []

    @property
    def features_summary(self) -> str:
        feats = self.features
        return ",".join(feats) if feats else "default"

    @property
    def hidden_layers(self) -> tuple[int, ...]:
        raw = self.strategy_config.get("hidden_layers", [])
        return tuple(int(x) for x in raw) if isinstance(raw, (list, tuple)) else ()

    @property
    def n(self) -> int:
        return int(self.problem_config.get("n", 0))

    @property
    def k(self) -> int:
        return int(self.problem_config.get("k", 0))

    @property
    def topology(self) -> str:
        return str(self.problem_config.get("topology", "random"))

    @property
    def n_instances(self) -> int:
        return int(self.problem_config.get("n_instances", 1))

    @property
    def problem_sig(self) -> str:
        sig = self.problem_config.get("signature")
        if sig:
            return str(sig)
        return problem_signature(
            n=self.n, k=self.k, topology=self.topology, n_instances=self.n_instances
        )

    @property
    def n_agents(self) -> int:
        return int(self.strategy_config.get("n_agents", 1))

    @property
    def share_info(self) -> bool:
        return bool(self.strategy_config.get("share_info", True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_version": "3.0",
            "model_id": self.model_id,
            "experiment": self.experiment,
            "created_at": self.created_at,
            "problem_config": self.problem_config,
            "strategy_config": self.strategy_config,
            "training_config": self.training_config,
            "metrics": self.metrics,
            "tags": list(self.tags),
            "num_parameters": int(self.num_parameters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], model_dir: Path | None = None) -> ModelRecord:
        if "strategy_config" not in data:
            raise ValueError(f"Invalid ModelRecord manifest in {model_dir or '<dict>'}")
        return cls(
            model_id=str(data.get("model_id") or data.get("model_name", "unnamed")),
            experiment=str(data.get("experiment") or data.get("experiment_name", "default")),
            created_at=str(data.get("created_at", datetime.datetime.now().isoformat())),
            problem_config=dict(data.get("problem_config", {})),
            strategy_config=dict(data["strategy_config"]),
            training_config=dict(data.get("training_config", {})),
            metrics=dict(data.get("metrics", {})),
            tags=list(data.get("tags", [])),
            num_parameters=int(data.get("num_parameters", 0)),
            model_dir=model_dir,
        )


class ModelStore:
    """Centralized neural strategy store with indexed metadata and binary weights."""

    def __init__(self, root: str | Path | None = None) -> None:
        if root is None:
            self.root = resolve_workspace_root() / "models"
        else:
            self.root = Path(root)

    @property
    def index_path(self) -> Path:
        return self.root / "index.json"

    def _read_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        try:
            with open(self.index_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("models"), dict):
                return data["models"]
        except Exception:
            pass
        return {}

    def _write_index(self, entries: dict[str, dict[str, Any]]) -> None:
        _atomic_write_json(
            self.index_path,
            {
                "store_version": "3.0",
                "updated_at": datetime.datetime.now().isoformat(),
                "count": len(entries),
                "models": entries,
            },
        )

    def rebuild_index(self) -> int:
        """Scan all ``<model_id>/manifest.json`` directories and rebuild ``index.json``."""
        self.root.mkdir(parents=True, exist_ok=True)
        entries: dict[str, dict[str, Any]] = {}
        for manifest_file in sorted(self.root.glob("*/manifest.json")):
            try:
                with open(manifest_file, encoding="utf-8") as f:
                    data = json.load(f)
                rec = ModelRecord.from_dict(data, model_dir=manifest_file.parent)
                entries[rec.model_id] = rec.to_dict()
            except Exception:
                continue
        self._write_index(entries)
        return len(entries)

    def save(
        self,
        strategy: NeuralLocalSearchStrategy,
        train_result: TrainResult,
        *,
        model_id: str | None = None,
        name: str | None = None,
        experiment: str = "default",
        problem_config: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        share_info: bool = True,
        update_index: bool = True,
    ) -> ModelRecord:
        """Save a trained neural strategy into ``<root>/<model_id>/``."""
        prob_cfg = dict(problem_config or {})
        n = int(prob_cfg.get("n", 0))
        k = int(prob_cfg.get("k", 0))
        topology = str(prob_cfg.get("topology", "random"))
        n_instances = int(prob_cfg.get("n_instances", 1))
        seed = prob_cfg.get("seed")
        prob_cfg.setdefault("problem_type", "nk_landscape")
        prob_cfg["signature"] = problem_signature(
            n=n, k=k, topology=topology, n_instances=n_instances
        )

        if model_id:
            final_id = slugify(model_id, max_len=120)
        else:
            final_id = canonical_model_id(
                name=name,
                policy_type=strategy.policy_type,
                hidden_layers=strategy.hidden_layers,
                features=list(strategy.feature_config.features),
                n=n,
                k=k,
                topology=topology,
                n_instances=n_instances,
                n_agents=strategy.n_agents,
                share_info=share_info,
                seed=int(seed) if seed is not None else None,
            )

        model_dir = self.root / final_id
        model_dir.mkdir(parents=True, exist_ok=True)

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
            "problem_dim": strategy.feature_config.problem_dim or (n if n > 0 else None),
            "hidden_layers": list(strategy.hidden_layers),
            "n_agents": strategy.n_agents,
            "share_info": share_info,
            "stopping_conditions": stopping_cond,
            "remix": strategy.remix,
            "rescale": strategy.rescale,
        }

        train_cfg = dict(
            training_config
            or {
                "optimizer": "cma_es",
                "total_generations": train_result.total_generations,
                "total_evaluations": train_result.total_evaluations,
            }
        )
        metrics = {
            "best_fitness": float(train_result.best_fitness),
            "total_generations": int(train_result.total_generations),
            "total_evaluations": int(train_result.total_evaluations),
            "total_time_seconds": float(train_result.total_time_seconds),
        }

        record = ModelRecord(
            model_id=final_id,
            experiment=slugify(experiment, max_len=64),
            created_at=datetime.datetime.now().isoformat(),
            problem_config=prob_cfg,
            strategy_config=strat_cfg,
            training_config=train_cfg,
            metrics=metrics,
            tags=sorted({slugify(t, max_len=32) for t in (tags or []) if t.strip()}),
            num_parameters=int(strategy.policy.num_parameters),
            model_dir=model_dir,
        )

        # 1. Save weights atomically as a compact float32 torch tensor
        weights_tensor = torch.as_tensor(
            np.asarray(train_result.best_weights, dtype=np.float32)
        ).cpu()
        tmp_weights = model_dir / f".weights.{os.getpid()}.tmp.pt"
        torch.save(weights_tensor, tmp_weights)
        os.replace(tmp_weights, model_dir / "weights.pt")

        # 2. Save training history separately
        history_records = [
            asdict(rec) if isinstance(rec, GenerationRecord) else rec
            for rec in train_result.history
        ]
        _atomic_write_json(model_dir / "history.json", history_records)

        # 3. Save lightweight manifest.json
        _atomic_write_json(model_dir / "manifest.json", record.to_dict())

        # 4. Update fast index.json (best-effort; rebuild_index() can always repair)
        if update_index:
            entries = self._read_index()
            entries[final_id] = record.to_dict()
            self._write_index(entries)

        return record

    def resolve_dir(self, query: str | Path) -> Path:
        """Resolve a model_id, prefix, or directory path to a stored model directory."""
        q_str = str(query).strip()
        if q_str.startswith("model:"):
            q_str = q_str[len("model:") :]

        direct = Path(q_str)
        if direct.is_dir() and (direct / "manifest.json").exists():
            return direct
        if direct.is_file() and direct.name == "manifest.json":
            return direct.parent

        exact = self.root / q_str
        if exact.is_dir() and (exact / "manifest.json").exists():
            return exact

        # Allow experiment:model_id syntax
        if ":" in q_str:
            exp_part, model_part = q_str.split(":", 1)
            for rec in self.list(experiment=exp_part):
                if rec.model_id == model_part or rec.model_id.startswith(model_part):
                    if rec.model_dir is not None:
                        return rec.model_dir

        # Allow unique prefix match on model_id
        if self.root.exists():
            matches = [
                d
                for d in sorted(self.root.iterdir())
                if d.is_dir()
                and (d / "manifest.json").exists()
                and d.name.startswith(q_str)
            ]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                names = ", ".join(m.name for m in matches[:5])
                raise FileNotFoundError(
                    f"Ambiguous model prefix '{query}' matches {len(matches)} models: {names}"
                )

        raise FileNotFoundError(f"Model '{query}' not found in ModelStore '{self.root.resolve()}'.")

    def get(self, query: str | Path) -> ModelRecord:
        """Load the ModelRecord metadata for a stored model without loading weights."""
        model_dir = self.resolve_dir(query)
        with open(model_dir / "manifest.json", encoding="utf-8") as f:
            data = json.load(f)
        return ModelRecord.from_dict(data, model_dir=model_dir)

    def load_history(self, query: str | Path) -> list[dict[str, Any]]:
        """Load the CMA-ES training history for a stored model."""
        model_dir = self.resolve_dir(query)
        hist_path = model_dir / "history.json"
        if not hist_path.exists():
            return []
        with open(hist_path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []

    def load(
        self,
        query: str | Path,
        *,
        override_n_agents: int | None = None,
        device: DeviceType | None = None,
    ) -> tuple[NeuralLocalSearchStrategy, ModelRecord]:
        """Load a trained neural strategy and its ModelRecord from the store."""
        model_dir = self.resolve_dir(query)
        record = self.get(model_dir)
        strat_cfg = record.strategy_config

        n_agents = override_n_agents or int(strat_cfg.get("n_agents", 1))
        saved_problem_dim = strat_cfg.get("problem_dim")
        if saved_problem_dim is None and record.n > 0:
            saved_problem_dim = record.n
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
            name=record.model_id,
            device=device,
        )

        weights_path = model_dir / "weights.pt"
        weights_tensor = torch.load(weights_path, map_location="cpu", weights_only=True)
        weights_np = weights_tensor.detach().cpu().numpy().astype(np.float32)
        strategy.set_weights_vector(weights_np)
        return strategy, record

    def list(
        self,
        *,
        experiment: str | None = None,
        policy_type: str | None = None,
        n: int | None = None,
        k: int | None = None,
        n_agents: int | None = None,
        tag: str | None = None,
        search: str | None = None,
    ) -> list[ModelRecord]:
        """List stored models using the fast index (auto-rebuilding if stale/missing)."""
        if not self.root.exists():
            return []

        entries = self._read_index()
        # If directories exist on disk that are not in index (e.g. after parallel Slurm jobs),
        # transparently rebuild index.
        disk_dirs = [
            d.name for d in self.root.iterdir() if d.is_dir() and (d / "manifest.json").exists()
        ]
        if set(disk_dirs) != set(entries.keys()):
            self.rebuild_index()
            entries = self._read_index()

        records: list[ModelRecord] = []
        search_lower = search.lower() if search else None

        for mid, data in entries.items():
            rec = ModelRecord.from_dict(data, model_dir=self.root / mid)
            if experiment is not None and rec.experiment != experiment:
                continue
            if policy_type is not None and rec.policy_type.lower() != policy_type.lower():
                continue
            if n is not None and rec.n != n:
                continue
            if k is not None and rec.k != k:
                continue
            if n_agents is not None and rec.n_agents != n_agents:
                continue
            if tag is not None and tag not in rec.tags:
                continue
            if search_lower is not None:
                haystack = f"{rec.model_id} {rec.experiment} {rec.features_summary} {' '.join(rec.tags)}".lower()
                if search_lower not in haystack:
                    continue
            records.append(rec)

        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def delete(self, query: str | Path) -> bool:
        """Delete a model directory and remove it from the index."""
        try:
            model_dir = self.resolve_dir(query)
        except FileNotFoundError:
            return False

        mid = model_dir.name
        shutil.rmtree(model_dir, ignore_errors=True)
        entries = self._read_index()
        if mid in entries:
            del entries[mid]
            self._write_index(entries)
        return True

    def rename(self, query: str | Path, new_id: str) -> ModelRecord:
        """Rename a stored model cleanly and update its manifest and index."""
        old_dir = self.resolve_dir(query)
        old_id = old_dir.name
        clean_new_id = slugify(new_id, max_len=120)
        new_dir = self.root / clean_new_id
        if new_dir.exists():
            raise FileExistsError(f"Target model ID '{clean_new_id}' already exists.")

        record = self.get(old_dir)
        old_dir.rename(new_dir)
        record.model_id = clean_new_id
        record.model_dir = new_dir
        _atomic_write_json(new_dir / "manifest.json", record.to_dict())

        entries = self._read_index()
        entries.pop(old_id, None)
        entries[clean_new_id] = record.to_dict()
        self._write_index(entries)
        return record

    def tag(
        self,
        query: str | Path,
        *,
        add: list[str] | None = None,
        remove: list[str] | None = None,
    ) -> ModelRecord:
        """Add or remove tags on a stored model."""
        model_dir = self.resolve_dir(query)
        record = self.get(model_dir)
        tag_set = set(record.tags)
        for t in add or []:
            if t.strip():
                tag_set.add(slugify(t, max_len=32))
        for t in remove or []:
            tag_set.discard(slugify(t, max_len=32))
        record.tags = sorted(tag_set)
        _atomic_write_json(model_dir / "manifest.json", record.to_dict())

        entries = self._read_index()
        entries[record.model_id] = record.to_dict()
        self._write_index(entries)
        return record
