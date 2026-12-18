"""Canonical naming, slugification, and comparison-group keys for NeuroLS.

Provides deterministic, filesystem-safe identifiers for problems, budgets,
neural architectures, saved models, individual runs, and comparable result groups.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

DEFAULT_WORKSPACE_ROOT = Path("workspace")

_TOPOLOGY_SHORT: dict[str, str] = {
    "random": "rand",
    "adjacent": "adj",
}

_POLICY_SHORT: dict[str, str] = {
    "linear": "lin",
    "mlp": "mlp",
    "invariant": "inv",
}


def slugify(text: str, max_len: int = 64) -> str:
    """Convert arbitrary text into a clean, filesystem-safe slug without double underscores."""
    cleaned = text.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.strip("_.-")
    if not cleaned:
        return "unnamed"
    if len(cleaned) > max_len:
        digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:6]
        cleaned = f"{cleaned[: max_len - 7].rstrip('_.-')}_{digest}"
    return cleaned


def problem_signature(
    n: int,
    k: int,
    topology: str = "random",
    n_instances: int = 1,
    problem_type: str = "nk",
) -> str:
    """Build a canonical signature identifying a problem distribution.

    Examples:
        - ``nk_N32_K4_rand``
        - ``nk_N32_K4_rand_I10``
        - ``nk_N64_K2_adj``
    """
    topo = _TOPOLOGY_SHORT.get(topology.strip().lower(), slugify(topology.lower(), 12))
    sig = f"{slugify(problem_type.lower(), 12)}_N{int(n)}_K{int(k)}_{topo}"
    if int(n_instances) > 1:
        sig += f"_I{int(n_instances)}"
    return sig


def budget_signature(
    steps: int | None = None,
    budget: int | None = None,
    max_time: float | None = None,
) -> str:
    """Build a canonical signature identifying stopping criteria / evaluation budget.

    Examples:
        - ``steps100``
        - ``evals5000``
        - ``steps100_evals5000``
        - ``time30s``
    """
    parts: list[str] = []
    if steps is not None:
        parts.append(f"steps{int(steps)}")
    if budget is not None:
        parts.append(f"evals{int(budget)}")
    if max_time is not None:
        t_str = f"{max_time:g}".replace(".", "p")
        parts.append(f"time{t_str}s")
    return "_".join(parts) if parts else "steps100"


def architecture_tag(policy_type: str, hidden_layers: Sequence[int] | None = None) -> str:
    """Build a compact architecture tag, e.g. ``lin``, ``mlp10x5``, ``inv16x8``."""
    p_short = _POLICY_SHORT.get(policy_type.strip().lower(), slugify(policy_type.lower(), 12))
    if p_short == "lin" or not hidden_layers:
        return p_short
    dims = "x".join(str(int(h)) for h in hidden_layers if int(h) > 0)
    return f"{p_short}{dims}" if dims else p_short


def features_tag(features: str | Sequence[str] | None, max_len: int = 28) -> str:
    """Build a compact, readable tag for a feature specification."""
    if features is None:
        return "default"
    if isinstance(features, str):
        raw = features.strip()
        if not raw:
            return "default"
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in features if str(t).strip()]

    if not tokens:
        return "default"

    abbrevs = {
        "@basic": "basic",
        "@all": "all",
        "@multi": "multi",
        "@multiagent": "multi",
        "@context": "ctx",
        "delta": "d",
        "ranked_delta": "rd",
        "peer_deltas": "peer",
        "peer_approach": "papp",
        "peer_distance": "pdist",
        "peer_min_distance": "pmind",
        "peer_mean_distance": "pmeand",
        "best_locus": "blocus",
        "step_ratio": "step",
        "stagnation": "stag",
    }
    short_tokens = [abbrevs.get(t, slugify(t.lstrip("@"), 12)) for t in tokens]
    joined = "+".join(short_tokens)
    if len(joined) <= max_len:
        return slugify(joined, max_len=max_len)
    digest = hashlib.sha1(",".join(sorted(tokens)).encode("utf-8")).hexdigest()[:6]
    return f"f{len(tokens)}_{digest}"


def canonical_model_id(
    *,
    name: str | None = None,
    policy_type: str = "mlp",
    hidden_layers: Sequence[int] | None = (10, 5),
    features: str | Sequence[str] | None = None,
    n: int = 32,
    k: int = 4,
    topology: str = "random",
    n_instances: int = 1,
    n_agents: int = 1,
    share_info: bool = True,
    seed: int | None = None,
) -> str:
    """Generate a clean, deterministic canonical model ID.

    If ``name`` is provided, it is cleaned (stripping redundant trailing ``_M<digits>``)
    and used as the prefix; otherwise an informative prefix is built from the
    architecture and feature set.
    """
    if name:
        base = re.sub(r"_+M\d+$", "", name.strip())
        prefix = slugify(base, max_len=40)
    else:
        arch = architecture_tag(policy_type, hidden_layers)
        ftag = features_tag(features)
        prefix = slugify(f"{arch}_{ftag}", max_len=40)

    prob = problem_signature(n=n, k=k, topology=topology, n_instances=n_instances)
    agent_part = f"M{int(n_agents)}"
    if int(n_agents) > 1:
        agent_part += "_sh" if share_info else "_nosh"

    parts = [prefix, prob, agent_part]
    if seed is not None:
        parts.append(f"s{int(seed)}")
    return "__".join(parts)


def comparison_group_key(
    problem_sig: str,
    budget_sig: str,
    n_agents: int,
) -> str:
    """Canonical key grouping strictly comparable runs (same problem, budget, and M)."""
    return f"{problem_sig}__{budget_sig}__M{int(n_agents)}"


def scaling_group_key(problem_sig: str, budget_sig: str) -> str:
    """Canonical key grouping runs across agent counts M for scaling analysis."""
    return f"{problem_sig}__{budget_sig}"


def canonical_run_id(
    *,
    strategy_name: str,
    problem_sig: str,
    budget_sig: str,
    n_agents: int,
    share_info: bool = True,
    seed: int = 42,
    is_group_aware: bool = False,
    tag: str | None = None,
) -> str:
    """Generate a deterministic, collision-free run ID for a single evaluation job."""
    clean_strat = re.sub(r"_+M\d+$", "", strategy_name.strip())
    strat_slug = slugify(clean_strat, max_len=44)
    m_part = f"M{int(n_agents)}"
    if int(n_agents) > 1 and is_group_aware:
        m_part += "_sh" if share_info else "_nosh"

    parts = [strat_slug, problem_sig, budget_sig, m_part, f"s{int(seed)}"]
    if tag:
        parts.append(slugify(tag, max_len=16))
    return "__".join(parts)


def resolve_workspace_root(workspace: str | Path | None = None) -> Path:
    """Resolve the NeuroLS workspace root directory (respecting NEUROLS_WORKSPACE)."""
    import os

    if workspace is not None:
        return Path(workspace)
    env_val = os.environ.get("NEUROLS_WORKSPACE")
    if env_val:
        return Path(env_val)
    return DEFAULT_WORKSPACE_ROOT
