"""Performance metrics, paired ranking analysis, and statistical tests for Local Search."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from neurols.core.trajectory import Trajectory


def compute_auc(fitness_curve: list[float] | np.ndarray) -> float:
    """Compute normalized Area Under the Convergence Curve (higher is faster & better)."""
    arr = np.asarray(fitness_curve, dtype=np.float64)
    if len(arr) < 2:
        return float(arr[0]) if len(arr) == 1 else 0.0
    # Trapezoidal rule normalized by number of intervals (NumPy 2.0+ uses trapezoid)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_fn is not None:
        return float(trapz_fn(arr) / (len(arr) - 1))
    return float(np.mean(arr))


def compute_time_to_target(
    trajectories: list[float] | np.ndarray,
    target_fitness: float,
) -> int | None:
    """Find the first step at which target fitness is reached or exceeded."""
    arr = np.asarray(trajectories)
    indices = np.where(arr >= target_fitness)[0]
    return int(indices[0]) if len(indices) > 0 else None


def compute_success_rate(
    final_fitness_values: np.ndarray,
    threshold: float,
) -> float:
    """Fraction of runs achieving final fitness >= threshold."""
    return float(np.mean(final_fitness_values >= threshold))


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n == 1 or float(np.std(arr)) == 0.0:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _average_ranks_ascending(values: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Assign 1-based average ranks to 1D values in ascending order (handling ties)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(sorted_vals[j + 1] - sorted_vals[i]) <= tol:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def wilcoxon_signed_rank_test(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    tol: float = 1e-12,
) -> tuple[float, float]:
    """Paired two-sided Wilcoxon signed-rank test (normal approximation with tie correction).

    Returns:
        Tuple ``(statistic, p_value)`` where ``statistic`` is ``min(W+, W-)`` and
        ``p_value`` is the two-sided p-value in ``[0, 1]``.
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    if len(a) != len(b) or len(a) == 0:
        return 0.0, 1.0

    diffs = a - b
    nonzero = np.abs(diffs) > tol
    diffs = diffs[nonzero]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0

    abs_diffs = np.abs(diffs)
    ranks = _average_ranks_ascending(abs_diffs, tol=tol)
    w_plus = float(ranks[diffs > 0].sum())
    w_minus = float(ranks[diffs < 0].sum())
    stat = min(w_plus, w_minus)

    # Exact p-value for small n <= 12 (2^n <= 4096) when no ties, otherwise normal approx
    _, counts = np.unique(np.round(abs_diffs, 12), return_counts=True)
    if n <= 12 and np.all(counts == 1):
        # Exact enumeration of signed rank sums
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
        sums = bits @ ranks
        extreme = np.sum(sums <= stat + 1e-12)
        p_val = min(1.0, 2.0 * float(extreme) / float(1 << n))
        return stat, p_val

    mean_w = n * (n + 1.0) / 4.0
    tie_term = float(np.sum(counts * (counts**2 - 1.0))) / 48.0
    var_w = (n * (n + 1.0) * (2.0 * n + 1.0) / 24.0) - tie_term
    if var_w <= 1e-15:
        return stat, 1.0

    # Continuity correction
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return stat, float(min(max(p_val, 0.0), 1.0))


def compute_paired_rankings(
    trajectories: dict[str, Trajectory],
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Compute paired per-start rankings, win rates, and Wilcoxon tests across strategies.

    Assumes all strategies were evaluated on the exact same sequence of paired initial
    states (same number of groups/restarts G).

    Returns:
        Dictionary with keys:
        - ``n_runs``: Number of paired starts/groups G.
        - ``reference_strategy``: Name of the highest-mean-fitness strategy.
        - ``per_strategy``: Per-strategy ranking & win-rate diagnostics.
        - ``pairwise``: Head-to-head win/tie/loss matrix and Wilcoxon p-values.
    """
    if not trajectories:
        return {"n_runs": 0, "reference_strategy": None, "per_strategy": {}, "pairwise": {}}

    names = list(trajectories.keys())
    scores_map = {
        name: traj.group_best_fitness.detach().cpu().numpy().astype(np.float64).ravel()
        for name, traj in trajectories.items()
    }
    lengths = {len(arr) for arr in scores_map.values()}
    if len(lengths) != 1 or next(iter(lengths)) == 0:
        return {"n_runs": 0, "reference_strategy": None, "per_strategy": {}, "pairwise": {}}

    n_runs = next(iter(lengths))
    n_strats = len(names)
    # Matrix shape (n_strats, n_runs)
    mat = np.stack([scores_map[name] for name in names], axis=0)

    # Compute 1-based descending ranks per run (1 = highest fitness; ties get average rank)
    ranks_mat = np.empty((n_strats, n_runs), dtype=np.float64)
    first_place = np.zeros((n_strats, n_runs), dtype=bool)
    strict_first = np.zeros((n_strats, n_runs), dtype=bool)
    last_place = np.zeros((n_strats, n_runs), dtype=bool)

    for r in range(n_runs):
        col = mat[:, r]
        # Descending average ranks = ascending ranks on -col
        ranks_mat[:, r] = _average_ranks_ascending(-col, tol=tol)
        max_val = float(np.max(col))
        min_val = float(np.min(col))
        is_max = (max_val - col) <= tol
        is_min = (col - min_val) <= tol
        first_place[:, r] = is_max
        if int(is_max.sum()) == 1:
            strict_first[:, r] = is_max
        last_place[:, r] = is_min

    # Reference strategy: highest mean_best_fitness
    ref_idx = int(np.argmax(mat.mean(axis=1)))
    ref_name = names[ref_idx]

    per_strategy: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(names):
        r_vec = ranks_mat[i]
        ci_low, ci_high = bootstrap_ci(mat[i])
        _, p_vs_ref = (
            (0.0, 1.0) if i == ref_idx else wilcoxon_signed_rank_test(mat[i], mat[ref_idx], tol=tol)
        )
        # Count rank occurrences (rounded to nearest 0.5 for ties, or int when exact)
        rank_hist: dict[str, int] = {}
        for rv in r_vec:
            key = str(int(rv)) if abs(rv - round(rv)) < 1e-6 else f"{rv:.1f}"
            rank_hist[key] = rank_hist.get(key, 0) + 1

        first_cnt = int(first_place[i].sum())
        strict_cnt = int(strict_first[i].sum())
        last_cnt = int(last_place[i].sum())
        per_strategy[name] = {
            "mean_rank": float(np.mean(r_vec)),
            "std_rank": float(np.std(r_vec)),
            "median_rank": float(np.median(r_vec)),
            "best_rank": float(np.min(r_vec)),
            "worst_rank": float(np.max(r_vec)),
            "first_place_count": first_cnt,
            "first_place_rate": float(first_cnt / n_runs),
            "strict_first_place_count": strict_cnt,
            "strict_first_place_rate": float(strict_cnt / n_runs),
            "always_first": bool(first_cnt == n_runs),
            "last_place_count": last_cnt,
            "last_place_rate": float(last_cnt / n_runs),
            "rank_distribution": rank_hist,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "p_value_vs_best": float(p_vs_ref),
        }

    pairwise: dict[str, dict[str, dict[str, Any]]] = {}
    for i, name_a in enumerate(names):
        pairwise[name_a] = {}
        for j, name_b in enumerate(names):
            if i == j:
                continue
            diff = mat[i] - mat[j]
            wins = int(np.sum(diff > tol))
            losses = int(np.sum(diff < -tol))
            ties = int(n_runs - wins - losses)
            _, p_val = wilcoxon_signed_rank_test(mat[i], mat[j], tol=tol)
            pairwise[name_a][name_b] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "win_rate": float(wins / n_runs),
                "non_loss_rate": float((wins + ties) / n_runs),
                "mean_diff": float(np.mean(diff)),
                "p_value": float(p_val),
            }

    return {
        "n_runs": n_runs,
        "reference_strategy": ref_name,
        "per_strategy": per_strategy,
        "pairwise": pairwise,
    }


def summarize_trajectory(traj: Trajectory) -> dict[str, float]:
    """Compute aggregate benchmark metrics for a single trajectory run.

    For multi-agent runs (n_agents > 1), each group's score is the maximum fitness
    discovered by any agent in that group throughout the entire run.
    AUC is computed on the anytime best-so-far group fitness curve when available.
    """
    best_arr = traj.group_best_fitness.detach().cpu().numpy()
    steps_arr = traj.steps_taken.detach().cpu().numpy()
    auc_curve = (
        traj.mean_best_fitness_history
        if traj.mean_best_fitness_history
        else traj.mean_fitness_history
    )
    auc_val = compute_auc(auc_curve)
    ci_low, ci_high = bootstrap_ci(best_arr)

    return {
        "mean_best_fitness": float(np.mean(best_arr)),
        "std_best_fitness": float(np.std(best_arr)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "median_best_fitness": float(np.median(best_arr)),
        "iqr_best_fitness": float(np.percentile(best_arr, 75) - np.percentile(best_arr, 25)),
        "max_best_fitness": float(np.max(best_arr)),
        "min_best_fitness": float(np.min(best_arr)),
        "auc_fitness": auc_val,
        "mean_steps": float(np.mean(steps_arr)),
        "evaluations_per_group": float(traj.evaluations_per_group or traj.total_evaluations),
        "elapsed_seconds": float(traj.elapsed_seconds),
        "final_mean_diversity": (
            float(traj.diversity_history[-1]) if traj.diversity_history else 0.0
        ),
    }
