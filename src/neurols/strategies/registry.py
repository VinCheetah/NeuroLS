"""Unified Strategy Registry and Factory for NeuroLS.

Centralizes construction and resolution of classical heuristics, neural policies,
and saved model checkpoints across the library and CLI.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from neurols.strategies.base import BaseStrategy
from neurols.strategies.classical import (
    Emerging,
    FirstImprovement,
    HillClimber,
    RandomWalk,
    TabuSearch,
    WorstImprovement,
)
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.types import DeviceType, SeedType

CLASSICAL_REGISTRY: dict[str, type[BaseStrategy]] = {
    "HillClimber": HillClimber,
    "FirstImprovement": FirstImprovement,
    "WorstImprovement": WorstImprovement,
    "Emerging": Emerging,
    "TabuSearch": TabuSearch,
    "RandomWalk": RandomWalk,
}

CLASSICAL_ALIASES: dict[str, str] = {
    "hillclimber": "HillClimber",
    "hill_climber": "HillClimber",
    "hc": "HillClimber",
    "steepest": "HillClimber",
    "steepest_ascent": "HillClimber",
    "firstimprovement": "FirstImprovement",
    "first_improvement": "FirstImprovement",
    "fi": "FirstImprovement",
    "worstimprovement": "WorstImprovement",
    "worst_improvement": "WorstImprovement",
    "wi": "WorstImprovement",
    "worst": "WorstImprovement",
    "emerging": "Emerging",
    "tabusearch": "TabuSearch",
    "tabu_search": "TabuSearch",
    "tabu": "TabuSearch",
    "randomwalk": "RandomWalk",
    "random_walk": "RandomWalk",
    "rw": "RandomWalk",
}


def _normalize_key(name: str) -> str:
    clean = re.sub(r"\s*\(baseline\)\s*$", "", name.strip(), flags=re.IGNORECASE)
    clean = re.sub(r"_M\d+$", "", clean)
    return clean.lower().replace("-", "_").replace(" ", "_")


def format_strategy_name(name: str, n_agents: int) -> str:
    """Format strategy name consistently as '{strategy_name}_M{n_agents}' without double underscores."""
    clean = re.sub(r"_+M\d+$", "", name.strip()).rstrip("_")
    return f"{clean}_M{n_agents}"


def parse_hidden_layers(spec: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Parse a hidden layer specification like '10,5' or (10, 5) into a tuple of ints."""
    if isinstance(spec, (tuple, list)):
        return tuple(int(x) for x in spec if int(x) > 0)
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    return tuple(int(p) for p in parts if int(p) > 0)


def is_classical_strategy(name: str) -> bool:
    """Return True if the given name matches a registered classical strategy."""
    return _normalize_key(name) in CLASSICAL_ALIASES


def create_classical_strategy(
    name: str,
    *,
    max_steps: int = 500,
    seed: SeedType = None,
    display_name: str | None = None,
    **kwargs: Any,
) -> BaseStrategy:
    """Instantiate a registered classical strategy by name or alias."""
    canonical = CLASSICAL_ALIASES.get(_normalize_key(name))
    if canonical is None:
        available = ", ".join(CLASSICAL_REGISTRY.keys())
        raise ValueError(f"Unknown classical strategy '{name}'. Available: {available}")

    final_name = display_name or canonical
    if canonical == "HillClimber":
        return HillClimber(
            stop_at_local_optimum=kwargs.get("stop_at_local_optimum", True),
            name=final_name,
        )
    if canonical == "FirstImprovement":
        return FirstImprovement(
            order=kwargs.get("order", "random"),
            stop_at_local_optimum=kwargs.get("stop_at_local_optimum", True),
            seed=seed,
            name=final_name,
        )
    if canonical == "WorstImprovement":
        return WorstImprovement(
            stop_at_local_optimum=kwargs.get("stop_at_local_optimum", True),
            name=final_name,
        )
    if canonical == "Emerging":
        return Emerging(name=final_name)
    if canonical == "TabuSearch":
        return TabuSearch(
            tenure=kwargs.get("tenure", 8),
            aspiration=kwargs.get("aspiration", True),
            name=final_name,
        )
    return RandomWalk(
        exploration_rate=kwargs.get("exploration_rate", 1.0),
        seed=seed,
        name=final_name,
    )


def resolve_strategy(
    query: str,
    *,
    policy_type: str = "mlp",
    features: str | list[str] | None = None,
    memory_horizon: int | None = None,
    problem_dim: int | None = None,
    hidden_layers: tuple[int, ...] = (10, 5),
    n_agents: int = 1,
    max_steps: int = 100,
    seed: SeedType = None,
    checkpoint_dir: str | Path | None = None,
    workspace: str | Path | None = None,
    device: DeviceType | None = None,
) -> BaseStrategy:
    """Resolve a strategy from a classical name, ModelStore, legacy checkpoint, or neural spec."""
    from neurols.storage.model_store import ModelStore
    from neurols.storage.naming import resolve_workspace_root
    from neurols.training.registry import DEFAULT_CHECKPOINT_ROOT, load_model_checkpoint

    clean = query.strip()
    ckpt_root = DEFAULT_CHECKPOINT_ROOT if checkpoint_dir is None else checkpoint_dir

    if is_classical_strategy(clean):
        return create_classical_strategy(clean, max_steps=max_steps, seed=seed)

    # 1. Try centralized ModelStore first
    store_root = resolve_workspace_root(workspace) / "models"
    store = ModelStore(store_root)
    try:
        strat, _ = store.load(clean, override_n_agents=n_agents, device=device)
        return strat
    except FileNotFoundError:
        pass

    # Also allow passing checkpoint_dir directly if it is a ModelStore directory
    if checkpoint_dir is not None and Path(checkpoint_dir) != store_root:
        alt_store = ModelStore(checkpoint_dir)
        try:
            strat, _ = alt_store.load(clean, override_n_agents=n_agents, device=device)
            return strat
        except FileNotFoundError:
            pass

    # 2. Fall back to legacy JSON checkpoint registry
    try:
        strat, _ = load_model_checkpoint(
            clean,
            base_dir=ckpt_root,
            override_n_agents=n_agents,
            device=device,
        )
        return strat
    except FileNotFoundError:
        pass

    if clean.lower() in ("neural", "nn"):
        return NeuralLocalSearchStrategy(
            policy_type=policy_type,  # type: ignore[arg-type]
            features=features,
            memory_horizon=memory_horizon,
            problem_dim=problem_dim,
            n_agents=n_agents,
            hidden_layers=hidden_layers,
            max_steps=max_steps,
            seed=seed,
            name=f"Neural_{policy_type}",
            device=device,
        )

    raise ValueError(f"Unknown strategy or saved model: '{query}'")
