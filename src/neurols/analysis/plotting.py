"""Plotting utilities for local search, multi-agent dynamics, and neuroevolution."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure writable matplotlib config directory
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from neurols.core.trajectory import Trajectory
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.strategies.neural.policy import LinearScorer
from neurols.training.base import GenerationRecord

# Palette of distinct colors for plots (colorblind-friendly order)
PALETTE = [
    "#1f77b4",  # Blue
    "#ff7f0e",  # Orange
    "#2ca02c",  # Green
    "#d62728",  # Red
    "#9467bd",  # Purple
    "#8c564b",  # Brown
    "#e377c2",  # Pink
    "#7f7f7f",  # Gray
    "#bcbd22",  # Olive
    "#17becf",  # Cyan
]

_BEST_LINE_COLOR = "#d97706"  # High-contrast amber for lines
_BEST_STAR_COLOR = "#f59e0b"  # Bright amber with dark edge for stars
_MEAN_LINE_COLOR = "#374151"  # Dark slate for team mean
_LEGEND_KW = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#dddddd"}


def _style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply clean, consistent styling to an axis."""
    ax.grid(True, linestyle="--", alpha=0.3, axis=grid_axis)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _effective_n_agents(trajectory: Trajectory, n_agents: int | None = None) -> int:
    """Resolve effective agent count per group for a trajectory."""
    if n_agents is not None:
        return max(1, min(int(n_agents), trajectory.batch_size))
    meta_m = trajectory.metadata.get("n_agents")
    if meta_m is not None:
        return max(1, min(int(meta_m), trajectory.batch_size))
    return 1


def _has_meaningful_diversity(trajectories: Trajectory | dict[str, Trajectory]) -> bool:
    """Return True if at least one trajectory has multi-agent diversity data."""
    traj_list = [trajectories] if isinstance(trajectories, Trajectory) else list(trajectories.values())
    for traj in traj_list:
        meta_m = traj.metadata.get("n_agents")
        if meta_m is not None and int(meta_m) <= 1:
            continue
        if traj.diversity_history and any(abs(d) > 1e-12 for d in traj.diversity_history):
            return True
    return False


def _short_label(name: str, max_len: int = 24) -> str:
    """Truncate overly long labels cleanly for legends."""
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


# ----------------------------------------------------------------------------
# 2D projection helpers
# ----------------------------------------------------------------------------


def _project_2d_pca_with_var(states: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Project binary states (T, N) to 2D via PCA and return explained variance ratios."""
    if len(states) < 2:
        return np.zeros((len(states), 2)), (0.0, 0.0)

    arr = states.astype(np.float64)
    centered = arr - arr.mean(axis=0, keepdims=True)
    if np.allclose(centered, 0.0):
        return np.zeros((len(states), 2)), (0.0, 0.0)

    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(s**2))
    var1 = float((s[0] ** 2) / total_var) if total_var > 0 and len(s) >= 1 else 0.0
    var2 = float((s[1] ** 2) / total_var) if total_var > 0 and len(s) >= 2 else 0.0

    if vt.shape[0] < 2:
        coords = np.zeros((len(states), 2))
        coords[:, 0] = centered @ vt[0]
        return coords, (var1, 0.0)

    return centered @ vt[:2].T, (var1, var2)


def project_2d_pca(states: np.ndarray) -> np.ndarray:
    """Project binary states (T, N) to 2D using PCA (SVD)."""
    coords, _ = _project_2d_pca_with_var(states)
    return coords


def _project_2d_mds_with_var(states: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Project binary states (T, N) to 2D via Classical MDS on exact Hamming distances.

    Deduplicates repeated states before eigendecomposition so stagnant/oscillating steps
    (e.g. 2-cycles at local optima) do not dominate the embedding geometry, then maps
    all T trajectory steps back to their exact projected coordinates.
    Returns ``(coords, (var1, var2))`` where ``var1, var2`` are the fractions of positive
    Hamming-metric variance captured by the first two axes.
    """
    t = len(states)
    if t < 2:
        return np.zeros((t, 2)), (0.0, 0.0)

    arr = states.astype(np.float64)
    uniq, inv_idx = np.unique(arr, axis=0, return_inverse=True)
    u = len(uniq)
    if u < 2:
        return np.zeros((t, 2)), (0.0, 0.0)

    # Exact pairwise Hamming distance on {0, 1}^N
    diff = np.abs(uniq[:, None, :] - uniq[None, :, :])
    d = np.sum(diff, axis=-1)

    h = np.eye(u) - np.ones((u, u)) / u
    b = -0.5 * (h @ (d**2) @ h)

    eigvals, eigvecs = np.linalg.eigh(b)
    idx = np.argsort(eigvals)[::-1]
    sorted_vals = eigvals[idx]
    pos_total = float(np.sum(np.maximum(sorted_vals, 0.0)))
    top_vals = np.maximum(sorted_vals[:2], 0.0)
    top_vecs = eigvecs[:, idx[:2]]

    var1 = float(top_vals[0] / pos_total) if pos_total > 1e-12 and len(top_vals) >= 1 else 0.0
    var2 = float(top_vals[1] / pos_total) if pos_total > 1e-12 and len(top_vals) >= 2 else 0.0

    uniq_coords = top_vecs * np.sqrt(top_vals)
    if uniq_coords.shape[1] < 2:
        uniq_coords = np.hstack([uniq_coords, np.zeros((u, 2 - uniq_coords.shape[1]))])
    return uniq_coords[inv_idx], (var1, var2)


def project_2d_mds(states: np.ndarray) -> np.ndarray:
    """Project binary states (T, N) to 2D using classical MDS on exact Hamming distances."""
    coords, _ = _project_2d_mds_with_var(states)
    return coords


# ----------------------------------------------------------------------------
# Single-run and multi-agent exploration plots
# ----------------------------------------------------------------------------


def plot_fitness_evolution(
    trajectory: Trajectory,
    save_path: str | Path,
    title: str = "Fitness over steps",
    agent_idx: int = 0,
    n_agents: int | None = None,
) -> Path:
    """Plot fitness evolution over steps (supports single-agent and multi-agent groups)."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    m = _effective_n_agents(trajectory, n_agents)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)

    if m > 1:
        curves = np.array([trajectory.get_agent_fitness_history(i)[0] for i in range(m)])
        steps = np.arange(curves.shape[1])
        team_best = np.maximum.accumulate(curves.max(axis=0))
        team_mean = curves.mean(axis=0)
        team_min = curves.min(axis=0)
        team_max = curves.max(axis=0)

        ax.fill_between(
            steps, team_min, team_max, color="#1f77b4", alpha=0.10, label="Agent range"
        )
        if m <= 8:
            for i in range(m):
                ax.plot(
                    steps,
                    curves[i],
                    color=PALETTE[i % len(PALETTE)],
                    alpha=0.45,
                    linewidth=1.1,
                    label=f"A{i + 1}",
                )

        ax.plot(
            steps,
            team_mean,
            label=f"Team mean ({team_mean[-1]:.3f})",
            color=_MEAN_LINE_COLOR,
            linewidth=1.8,
            linestyle="--",
        )
        ax.plot(
            steps,
            team_best,
            label=f"Team best ({team_best[-1]:.3f})",
            color=_BEST_LINE_COLOR,
            linewidth=2.4,
        )
        ax.legend(
            loc="lower right",
            fontsize=8,
            ncol=min(m + 3, 4) if m <= 8 else 3,
            **_LEGEND_KW,
        )
    else:
        curr_fit, best_fit = trajectory.get_agent_fitness_history(agent_idx=agent_idx)
        steps = np.arange(len(curr_fit))

        ax.axhline(
            curr_fit[0],
            color="#999999",
            linestyle=":",
            linewidth=1.2,
            label=f"Start ({curr_fit[0]:.3f})",
        )
        ax.plot(
            steps,
            best_fit,
            label=f"Best ({best_fit[-1]:.3f})",
            color="#2ca02c",
            linewidth=2.1,
        )
        ax.plot(
            steps,
            curr_fit,
            label=f"Current ({curr_fit[-1]:.3f})",
            color="#1f77b4",
            linewidth=1.5,
            alpha=0.85,
        )

        if len(best_fit) > 1:
            improved_mask = np.diff(best_fit, prepend=best_fit[0]) > 1e-6
            if improved_mask.any():
                ax.scatter(
                    steps[improved_mask],
                    best_fit[improved_mask],
                    color=_BEST_STAR_COLOR,
                    edgecolor="black",
                    linewidth=0.5,
                    s=38,
                    zorder=5,
                    label="New best",
                )
        ax.legend(loc="lower right", fontsize=9, **_LEGEND_KW)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Fitness", fontsize=10)
    _style_axis(ax)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_bitstring_evolution(
    states: np.ndarray,
    chosen_moves: np.ndarray | None,
    save_path: str | Path,
    title: str = "Bitstring evolution",
) -> Path:
    """Plot bit values over steps with an aligned per-bit flip count bar chart."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(states)
    if arr.ndim == 1:
        arr = arr[None, :]
    t, n = arr.shape

    heat_h = max(3.6, min(6.8, 0.08 * t + 2.0))
    fig, (ax_heat, ax_hist) = plt.subplots(
        2,
        1,
        figsize=(max(8.5, min(12.0, 0.14 * n + 3.0)), heat_h + 1.9),
        dpi=150,
        height_ratios=[3.5, 1.0],
        sharex=True,
    )

    ax_heat.imshow(arr, aspect="auto", cmap="Blues_r", origin="upper", interpolation="nearest")
    ax_heat.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax_heat.set_ylabel("Step", fontsize=10)

    flip_counts = np.zeros(n, dtype=int)
    if chosen_moves is not None and len(chosen_moves) > 0:
        for step_idx, locus in enumerate(chosen_moves):
            row_idx = step_idx + 1 if step_idx + 1 < t else step_idx
            if 0 <= locus < n and row_idx < t:
                ax_heat.scatter(
                    [locus],
                    [row_idx],
                    color="#d62728",
                    s=18,
                    marker="x",
                    linewidths=1.2,
                    zorder=5,
                )
                flip_counts[locus] += 1
    elif t > 1:
        flips = arr[1:] != arr[:-1]
        for step_idx in range(t - 1):
            for locus in np.where(flips[step_idx])[0]:
                ax_heat.scatter(
                    [locus],
                    [step_idx + 1],
                    color="#d62728",
                    s=18,
                    marker="x",
                    linewidths=1.2,
                    zorder=5,
                )
                flip_counts[locus] += 1

    # Add dummy handle for flip legend
    ax_heat.scatter([], [], color="#d62728", s=24, marker="x", linewidths=1.3, label="Bit flip")
    ax_heat.legend(loc="upper right", fontsize=8, **_LEGEND_KW)
    ax_heat.spines["top"].set_visible(False)
    ax_heat.spines["right"].set_visible(False)

    ax_hist.bar(np.arange(n), flip_counts, color="#1f77b4", alpha=0.85, width=0.8)
    ax_hist.set_ylabel("Flips", fontsize=9)
    ax_hist.set_xlabel("Bit index", fontsize=10)
    ax_hist.set_xlim(-0.5, n - 0.5)
    _style_axis(ax_hist, grid_axis="y")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _draw_2d_single(
    ax: plt.Axes,
    states: np.ndarray,
    fitness: np.ndarray,
    method: str,
    fig: plt.Figure,
    cbar_fontsize: int = 9,
) -> tuple[str, tuple[float, float]]:
    """Render single-agent 2D trajectory onto an axis and return (method_label, var_ratios)."""
    method_clean = method.lower().strip()
    if method_clean == "pca":
        coords, var_ratios = _project_2d_pca_with_var(states)
        method_label = "PCA"
    else:
        coords, var_ratios = _project_2d_mds_with_var(states)
        method_label = "Hamming MDS"

    t = len(coords)
    if t > 1:
        ax.plot(coords[:, 0], coords[:, 1], color="#7f7f7f", linewidth=1.2, alpha=0.5, zorder=2)
        skip = max(1, t // 15)
        for i in range(0, t - 1, skip):
            dx = coords[i + 1, 0] - coords[i, 0]
            dy = coords[i + 1, 1] - coords[i, 1]
            if np.hypot(dx, dy) > 1e-4:
                ax.annotate(
                    "",
                    xy=(coords[i + 1, 0], coords[i + 1, 1]),
                    xytext=(coords[i, 0], coords[i, 1]),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9, alpha=0.6),
                    zorder=3,
                )

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=fitness[:t],
        cmap="viridis",
        s=30,
        alpha=0.9,
        edgecolor="#333333",
        linewidth=0.4,
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Fitness", fontsize=cbar_fontsize)

    ax.scatter(
        coords[0, 0],
        coords[0, 1],
        color="#2ca02c",
        s=85,
        marker="o",
        edgecolor="black",
        label="Start",
        zorder=6,
    )
    ax.scatter(
        coords[-1, 0],
        coords[-1, 1],
        color="#d62728",
        s=85,
        marker="s",
        edgecolor="black",
        label=f"End (step {t - 1})",
        zorder=6,
    )
    if len(fitness) > 0:
        best_idx = int(np.argmax(fitness[:t]))
        ax.scatter(
            coords[best_idx, 0],
            coords[best_idx, 1],
            color=_BEST_STAR_COLOR,
            s=140,
            marker="*",
            edgecolor="black",
            label=f"Best ({fitness[best_idx]:.3f})",
            zorder=7,
        )
    return method_label, var_ratios


def _draw_2d_multiagent(
    ax: plt.Axes,
    all_states: np.ndarray,
    all_fitness: np.ndarray,
    method: str,
) -> tuple[str, tuple[float, float]]:
    """Project and draw all M agents' trajectories in a shared 2D space."""
    m, t, n = all_states.shape
    flat_states = all_states.reshape(m * t, n)

    method_clean = method.lower().strip()
    if method_clean == "pca":
        flat_coords, var_ratios = _project_2d_pca_with_var(flat_states)
        method_label = "PCA"
    else:
        flat_coords, var_ratios = _project_2d_mds_with_var(flat_states)
        method_label = "Hamming MDS"

    coords = flat_coords.reshape(m, t, 2)

    for i in range(m):
        color = PALETTE[i % len(PALETTE)]
        c_i = coords[i]
        label = f"A{i + 1} ({all_fitness[i].max():.3f})" if m <= 8 else None
        ax.plot(c_i[:, 0], c_i[:, 1], color=color, linewidth=1.6, alpha=0.75, label=label, zorder=3)
        if t > 1:
            skip = max(1, t // 8)
            for s_idx in range(0, t - 1, skip):
                dx = c_i[s_idx + 1, 0] - c_i[s_idx, 0]
                dy = c_i[s_idx + 1, 1] - c_i[s_idx, 1]
                if np.hypot(dx, dy) > 1e-4:
                    ax.annotate(
                        "",
                        xy=(c_i[s_idx + 1, 0], c_i[s_idx + 1, 1]),
                        xytext=(c_i[s_idx, 0], c_i[s_idx, 1]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.9, alpha=0.65),
                        zorder=3,
                    )
        ax.scatter(
            c_i[0, 0],
            c_i[0, 1],
            color=color,
            s=55,
            marker="o",
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )
        ax.scatter(
            c_i[-1, 0],
            c_i[-1, 1],
            color=color,
            s=55,
            marker="s",
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )

    # Team centroid path
    if m >= 2 and t > 1:
        centroid = coords.mean(axis=0)
        ax.plot(
            centroid[:, 0],
            centroid[:, 1],
            color="#222222",
            linestyle="--",
            linewidth=1.3,
            alpha=0.65,
            label="Team centroid",
            zorder=4,
        )

    # Legend markers for start/end shapes and global team best
    ax.scatter([], [], color="white", edgecolor="black", marker="o", s=50, label="Start")
    ax.scatter([], [], color="white", edgecolor="black", marker="s", s=50, label="End")

    best_flat_idx = int(np.argmax(all_fitness))
    bi, bt = divmod(best_flat_idx, t)
    ax.scatter(
        coords[bi, bt, 0],
        coords[bi, bt, 1],
        color=_BEST_STAR_COLOR,
        s=180,
        marker="*",
        edgecolor="black",
        linewidth=0.9,
        label=f"Team best (A{bi + 1}: {all_fitness[bi, bt]:.3f})",
        zorder=8,
    )
    return method_label, var_ratios


def _set_2d_axis_labels(
    ax: plt.Axes, method_label: str, var_ratios: tuple[float, float], fontsize: int = 10
) -> None:
    """Set informative 2D axis labels including explained variance for PCA."""
    if method_label == "PCA" and (var_ratios[0] > 0 or var_ratios[1] > 0):
        ax.set_xlabel(f"PC1 ({var_ratios[0] * 100:.0f}%)", fontsize=fontsize)
        ax.set_ylabel(f"PC2 ({var_ratios[1] * 100:.0f}%)", fontsize=fontsize)
    else:
        ax.set_xlabel(f"{method_label} 1", fontsize=fontsize)
        ax.set_ylabel(f"{method_label} 2", fontsize=fontsize)


def plot_search_trajectory_2d(
    states: np.ndarray,
    fitness: np.ndarray,
    save_path: str | Path,
    method: str = "mds",
    title: str = "Search trajectory",
) -> Path:
    """Plot the 2D projection of visited states (supports (T, N) or (M, T, N))."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 6.0), dpi=150)

    arr = np.asarray(states)
    if arr.size == 0:
        ax.text(0.5, 0.5, "No trajectory data", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    if arr.ndim == 3:
        method_label, var_ratios = _draw_2d_multiagent(ax, arr, np.asarray(fitness), method)
    else:
        method_label, var_ratios = _draw_2d_single(ax, arr, np.asarray(fitness), method, fig)

    ax.set_title(f"{title} ({method_label})", fontsize=12, fontweight="bold", pad=8)
    _set_2d_axis_labels(ax, method_label, var_ratios, fontsize=10)
    _style_axis(ax)
    ax.legend(loc="best", fontsize=8, **_LEGEND_KW)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_trajectory_2d(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    method: str = "mds",
    title: str = "Multi-agent trajectory",
) -> Path:
    """Plot all M agents' search trajectories in a shared 2D projection."""
    m = _effective_n_agents(trajectory, n_agents)
    all_states = trajectory.get_all_agents_states_matrix(n_agents=m)
    all_fitness = np.stack([trajectory.get_agent_fitness_history(i)[0] for i in range(m)], axis=0)
    t = min(all_states.shape[1], all_fitness.shape[1])
    return plot_search_trajectory_2d(
        all_states[:, :t, :],
        all_fitness[:, :t],
        save_path=save_path,
        method=method,
        title=title,
    )


def plot_action_ranks(
    ranks: np.ndarray,
    save_path: str | Path,
    title: str = "Move ranks",
) -> Path:
    """Plot the distribution and timeline of chosen move ranks (1D or (M, T))."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150, width_ratios=[1, 1.4])
    arr = np.asarray(ranks)
    valid = arr[arr >= 0]

    if valid.size == 0:
        ax1.text(0.5, 0.5, "No rank data", ha="center", va="center")
        ax2.text(0.5, 0.5, "No rank data", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    # 1. Rank distribution across all valid moves
    counts = [
        int(np.sum(valid == 0)),
        int(np.sum(valid == 1)),
        int(np.sum(valid == 2)),
        int(np.sum(valid >= 3)),
    ]
    categories = ["Rank 0\n(Best)", "Rank 1", "Rank 2", "Rank ≥ 3"]
    total_moves = len(valid)
    pcts = [100.0 * c / max(1, total_moves) for c in counts]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    bars = ax1.bar(categories, pcts, color=colors, alpha=0.85, edgecolor="#333333", linewidth=0.6)
    for bar, pct, cnt in zip(bars, pcts, counts, strict=False):
        if cnt > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{pct:.1f}%\n({cnt})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax1.set_ylim(0, max(pcts, default=10) * 1.25 + 6)
    ax1.set_title("Rank distribution", fontsize=11, fontweight="bold")
    ax1.set_ylabel("% of moves", fontsize=10)
    _style_axis(ax1, grid_axis="y")

    # 2. Rank timeline
    if arr.ndim == 2:
        m, t = arr.shape
        steps = np.arange(t)
        masked = np.where(arr >= 0, arr.astype(float), np.nan)
        mean_r = np.nanmean(masked, axis=0)
        min_r = np.nanmin(masked, axis=0)
        max_r = np.nanmax(masked, axis=0)
        ax2.fill_between(steps, min_r, max_r, color="#1f77b4", alpha=0.14, label="Agent range")
        if m <= 4:
            for i in range(m):
                ax2.plot(
                    steps,
                    masked[i],
                    color=PALETTE[i % len(PALETTE)],
                    alpha=0.45,
                    linewidth=1.0,
                    label=f"A{i + 1}",
                )
        ax2.plot(steps, mean_r, color="#1f77b4", linewidth=2.0, label="Team mean")
        y_top = float(np.nanmax(max_r)) if not np.all(np.isnan(max_r)) else 1.0
    else:
        steps = np.arange(len(arr))
        masked = np.where(arr >= 0, arr.astype(float), np.nan)
        ax2.plot(steps, masked, color="#1f77b4", alpha=0.75, linewidth=1.4, label="Chosen rank")
        ax2.scatter(steps, masked, color="#1f77b4", s=16, alpha=0.85)
        y_top = float(np.nanmax(masked)) if not np.all(np.isnan(masked)) else 1.0

    ax2.axhline(0, color="#2ca02c", linestyle="--", linewidth=1.2, label="Rank 0 (Best)")
    ax2.set_ylim(-max(1.0, y_top * 0.06), max(1.5, y_top * 1.18))
    ax2.set_title("Rank over steps", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Step", fontsize=10)
    ax2.set_ylabel("Rank in neighborhood", fontsize=10)
    _style_axis(ax2)
    ax2.legend(loc="upper right", fontsize=8, **_LEGEND_KW)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_move_deltas(
    deltas: np.ndarray,
    save_path: str | Path,
    title: str = "Fitness change per step",
) -> Path:
    """Plot fitness changes (Δf) of chosen moves at each step (1D or (M, T))."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=150)
    arr = np.asarray(deltas)

    if arr.size == 0:
        ax.text(0.5, 0.5, "No delta data", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    if arr.ndim == 2:
        steps = np.arange(arr.shape[1])
        mean_d = arr.mean(axis=0)
        min_d = arr.min(axis=0)
        max_d = arr.max(axis=0)
        colors = [
            "#2ca02c" if d > 1e-6 else ("#d62728" if d < -1e-6 else "#999999") for d in mean_d
        ]
        ax.bar(steps, mean_d, color=colors, alpha=0.85, width=0.75, label="Team mean Δf")
        ax.vlines(steps, min_d, max_d, color="#444444", linewidth=0.9, alpha=0.55, label="Min-Max")
        improving = int(np.sum(arr > 1e-6))
        neutral = int(np.sum(np.abs(arr) <= 1e-6))
        worsening = int(np.sum(arr < -1e-6))
        ax.legend(loc="upper right", fontsize=8, **_LEGEND_KW)
    else:
        steps = np.arange(len(arr))
        colors = ["#2ca02c" if d > 1e-6 else ("#d62728" if d < -1e-6 else "#999999") for d in arr]
        ax.bar(steps, arr, color=colors, alpha=0.85, width=0.8)
        improving = int(np.sum(arr > 1e-6))
        neutral = int(np.sum(np.abs(arr) <= 1e-6))
        worsening = int(np.sum(arr < -1e-6))

    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_title(
        f"{title} (+{improving} improving, {neutral} neutral, {worsening} worsening)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Fitness change (Δf)", fontsize=10)
    _style_axis(ax, grid_axis="y")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_exploration_dashboard(
    trajectory: Trajectory,
    save_path: str | Path,
    agent_idx: int = 0,
    method: str = "mds",
    title: str = "Exploration summary",
    n_agents: int | None = None,
) -> Path:
    """Plot a 4-panel overview of a single-agent or multi-agent search run."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    m = _effective_n_agents(trajectory, n_agents)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    if m > 1:
        # Panel 1: Team & agent fitness trajectories
        curves = np.array([trajectory.get_agent_fitness_history(i)[0] for i in range(m)])
        steps = np.arange(curves.shape[1])
        team_best = np.maximum.accumulate(curves.max(axis=0))
        team_mean = curves.mean(axis=0)
        for i in range(min(m, 8)):
            ax1.plot(
                steps,
                curves[i],
                color=PALETTE[i % len(PALETTE)],
                alpha=0.45,
                linewidth=1.1,
                label=f"A{i + 1}",
            )
        ax1.plot(
            steps,
            team_mean,
            color=_MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.6,
            label=f"Mean ({team_mean[-1]:.3f})",
        )
        ax1.plot(
            steps,
            team_best,
            color=_BEST_LINE_COLOR,
            linewidth=2.3,
            label=f"Team best ({team_best[-1]:.3f})",
        )
        ax1.set_title(f"Team & agent fitness (M={m})", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Step", fontsize=9)
        ax1.set_ylabel("Fitness", fontsize=9)
        _style_axis(ax1)
        ax1.legend(loc="lower right", fontsize=7.5, ncol=min(m + 2, 4), **_LEGEND_KW)

        # Panel 2: Shared 2D projection of all M agents
        all_states = trajectory.get_all_agents_states_matrix(n_agents=m)
        t_len = min(all_states.shape[1], curves.shape[1])
        method_label, var_ratios = _draw_2d_multiagent(
            ax2, all_states[:, :t_len, :], curves[:, :t_len], method
        )
        ax2.set_title(f"Joint 2D trajectory ({method_label})", fontsize=11, fontweight="bold")
        _set_2d_axis_labels(ax2, method_label, var_ratios, fontsize=9)
        _style_axis(ax2)
        ax2.legend(loc="best", fontsize=7.5, **_LEGEND_KW)

        # Panel 3: Best bitstrings across agents (sorted by best fitness)
        bests = np.array([float(trajectory.best_fitness[i].item()) for i in range(m)])
        order = np.argsort(-bests)
        best_bits = trajectory.best_states[:m].detach().cpu().numpy()[order]
        ax3.imshow(best_bits, aspect="auto", cmap="Blues_r", origin="upper", interpolation="nearest")
        ax3.set_title("Team best bitstrings (sorted)", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Bit index", fontsize=9)
        ax3.set_yticks(range(m))
        ax3.set_yticklabels([f"A{idx + 1} ({bests[idx]:.3f})" for idx in order], fontsize=8)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

        # Panel 4: Per-agent move rank or delta behavior breakdown
        ranks_all = np.stack([trajectory.get_action_ranks(i) for i in range(m)], axis=0)
        if ranks_all.size > 0 and (ranks_all >= 0).any():
            r0_pct, r12_pct, r3_pct = [], [], []
            for i in range(m):
                r_i = ranks_all[i][ranks_all[i] >= 0]
                tot = max(1, len(r_i))
                r0_pct.append(100.0 * float(np.sum(r_i == 0)) / tot)
                r12_pct.append(100.0 * float(np.sum((r_i >= 1) & (r_i <= 2))) / tot)
                r3_pct.append(100.0 * float(np.sum(r_i >= 3)) / tot)
            y_pos = np.arange(m)
            ax4.barh(y_pos, r0_pct, color="#2ca02c", alpha=0.88, label="Rank 0 (Best)")
            ax4.barh(y_pos, r12_pct, left=r0_pct, color="#1f77b4", alpha=0.85, label="Rank 1-2")
            left_2 = np.array(r0_pct) + np.array(r12_pct)
            ax4.barh(y_pos, r3_pct, left=left_2, color="#d62728", alpha=0.85, label="Rank ≥ 3")
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
            ax4.invert_yaxis()
            ax4.set_xlim(0, 100)
            ax4.set_xlabel("% of moves", fontsize=9)
            ax4.set_title("Move rank profile by agent", fontsize=11, fontweight="bold")
            _style_axis(ax4, grid_axis="x")
            ax4.legend(loc="lower right", fontsize=8, **_LEGEND_KW)
        else:
            deltas_all = np.stack([trajectory.get_chosen_deltas(i) for i in range(m)], axis=0)
            if deltas_all.size > 0:
                y_pos = np.arange(m)
                imp = [100.0 * float(np.mean(deltas_all[i] > 1e-6)) for i in range(m)]
                neu = [100.0 * float(np.mean(np.abs(deltas_all[i]) <= 1e-6)) for i in range(m)]
                wor = [100.0 * float(np.mean(deltas_all[i] < -1e-6)) for i in range(m)]
                ax4.barh(y_pos, imp, color="#2ca02c", alpha=0.88, label="Improving")
                ax4.barh(y_pos, neu, left=imp, color="#999999", alpha=0.85, label="Neutral")
                ax4.barh(
                    y_pos,
                    wor,
                    left=np.array(imp) + np.array(neu),
                    color="#d62728",
                    alpha=0.85,
                    label="Worsening",
                )
                ax4.set_yticks(y_pos)
                ax4.set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
                ax4.invert_yaxis()
                ax4.set_xlim(0, 100)
                ax4.set_xlabel("% of moves", fontsize=9)
                ax4.set_title("Step outcome by agent", fontsize=11, fontweight="bold")
                _style_axis(ax4, grid_axis="x")
                ax4.legend(loc="lower right", fontsize=8, **_LEGEND_KW)
            else:
                ax4.text(0.5, 0.5, "No step data", ha="center", va="center")
                ax4.axis("off")

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(path)
        plt.close(fig)
        return path

    # Single-agent exploration dashboard
    states = trajectory.get_states_matrix(agent_idx=agent_idx)
    curr_fit, best_fit = trajectory.get_agent_fitness_history(agent_idx=agent_idx)
    ranks = trajectory.get_action_ranks(agent_idx=agent_idx)
    deltas = trajectory.get_chosen_deltas(agent_idx=agent_idx)
    chosen_moves = trajectory.get_chosen_moves(agent_idx=agent_idx)

    # 1. Fitness over steps
    steps_fit = np.arange(len(curr_fit))
    ax1.plot(
        steps_fit,
        best_fit,
        label=f"Best ({best_fit[-1]:.3f})",
        color="#2ca02c",
        linewidth=2.1,
    )
    ax1.plot(
        steps_fit,
        curr_fit,
        label=f"Current ({curr_fit[-1]:.3f})",
        color="#1f77b4",
        linewidth=1.5,
    )
    ax1.set_title("Fitness over steps", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Step", fontsize=9)
    ax1.set_ylabel("Fitness", fontsize=9)
    _style_axis(ax1)
    ax1.legend(loc="lower right", fontsize=8, **_LEGEND_KW)

    # 2. 2D trajectory
    method_label, var_ratios = _draw_2d_single(ax2, states, curr_fit, method, fig, cbar_fontsize=8)
    ax2.set_title(f"2D trajectory ({method_label})", fontsize=11, fontweight="bold")
    _set_2d_axis_labels(ax2, method_label, var_ratios, fontsize=9)
    ax2.legend(loc="best", fontsize=8, **_LEGEND_KW)
    _style_axis(ax2)

    # 3. Bit values
    ax3.imshow(states, aspect="auto", cmap="Blues_r", origin="upper", interpolation="nearest")
    if len(chosen_moves) > 0:
        for s_idx, m_idx in enumerate(chosen_moves):
            row_idx = s_idx + 1 if s_idx + 1 < len(states) else s_idx
            if 0 <= m_idx < states.shape[1] and row_idx < len(states):
                ax3.scatter([m_idx], [row_idx], color="#d62728", s=14, marker="x", linewidths=1.2)
    ax3.set_title("Bitstring evolution", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Bit index", fontsize=9)
    ax3.set_ylabel("Step", fontsize=9)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # 4. Action rank or step delta
    valid_ranks = ranks[ranks >= 0] if len(ranks) > 0 else np.array([])
    if len(valid_ranks) > 0:
        steps_r = np.arange(len(ranks))
        masked_r = np.where(ranks >= 0, ranks.astype(float), np.nan)
        ax4.plot(steps_r, masked_r, color="#1f77b4", linewidth=1.5, label="Chosen rank")
        ax4.axhline(0, color="#2ca02c", linestyle="--", linewidth=1.2, label="Rank 0 (Best)")
        y_top = float(np.nanmax(masked_r))
        ax4.set_ylim(-max(1.0, y_top * 0.06), max(1.5, y_top * 1.18))
        r0_pct = 100.0 * float(np.sum(valid_ranks == 0)) / len(valid_ranks)
        ax4.set_title(f"Chosen move rank (Rank 0: {r0_pct:.0f}%)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Step", fontsize=9)
        ax4.set_ylabel("Rank", fontsize=9)
        _style_axis(ax4)
        ax4.legend(loc="upper right", fontsize=8, **_LEGEND_KW)
    elif len(deltas) > 0:
        steps_d = np.arange(len(deltas))
        bar_cols = ["#2ca02c" if d > 1e-6 else ("#d62728" if d < -1e-6 else "#999999") for d in deltas]
        ax4.bar(steps_d, deltas, color=bar_cols, alpha=0.85)
        ax4.axhline(0, color="black", linewidth=0.8)
        ax4.set_title("Fitness change (Δf)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Step", fontsize=9)
        ax4.set_ylabel("Δf", fontsize=9)
        _style_axis(ax4, grid_axis="y")
    else:
        ax4.text(0.5, 0.5, "No rank or delta data", ha="center", va="center")
        ax4.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Benchmark and comparison plots
# ----------------------------------------------------------------------------


def plot_convergence_curves(
    trajectories: dict[str, Trajectory],
    save_path: str | Path,
    title: str = "Convergence comparison",
) -> Path:
    """Plot anytime group best-so-far fitness curves over steps with ±1 std bands."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)

    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        m = traj.get_n_agents()
        if (
            traj.step_history
            and len(traj.step_history) > 0
            and getattr(traj.step_history[0], "best_fitness", None) is not None
            and traj.step_history[0].best_fitness.ndim > 0
        ):
            step_means_list: list[float] = []
            step_stds_list: list[float] = []
            # Include step 0 from initial_fitness
            init_bf = traj.initial_fitness
            if m > 1 and init_bf.numel() % m == 0:
                init_g = init_bf.view(-1, m).max(dim=-1).values
            else:
                init_g = init_bf
            step_means_list.append(float(init_g.mean().item()))
            step_stds_list.append(
                float(init_g.std(unbiased=False).item()) if init_g.numel() > 1 else 0.0
            )
            for rec in traj.step_history:
                bf = rec.best_fitness
                if m > 1 and bf.numel() % m == 0:
                    g_bf = bf.view(-1, m).max(dim=-1).values
                else:
                    g_bf = bf
                step_means_list.append(float(g_bf.mean().item()))
                step_stds_list.append(
                    float(g_bf.std(unbiased=False).item()) if g_bf.numel() > 1 else 0.0
                )
            step_means = np.array(step_means_list)
            step_stds = np.array(step_stds_list)
            steps = np.arange(len(step_means))
            ax.plot(
                steps,
                step_means,
                label=f"{_short_label(name)} ({step_means[-1]:.3f})",
                color=color,
                linewidth=2.0,
            )
            ax.fill_between(
                steps,
                step_means - step_stds,
                step_means + step_stds,
                color=color,
                alpha=0.14,
                edgecolor="none",
            )
        else:
            curve = traj.mean_best_fitness_history or traj.mean_fitness_history
            if curve:
                steps = np.arange(len(curve))
                ax.plot(
                    steps,
                    curve,
                    label=f"{_short_label(name)} ({curve[-1]:.3f})",
                    color=color,
                    linewidth=2.0,
                )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Mean best-so-far fitness (±1 std)", fontsize=10)
    _style_axis(ax)
    ax.legend(fontsize=8.5, loc="lower right", **_LEGEND_KW)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_step_trajectories(
    trajectories: dict[str, Trajectory],
    save_path: str | Path,
    title: str = "Step trajectories",
    show_diversity: bool = True,
) -> Path:
    """Plot best and mean fitness curves (and diversity if multi-agent) over steps."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    has_diversity = show_diversity and _has_meaningful_diversity(trajectories)
    n_plots = 3 if has_diversity else 2

    fig, axes = plt.subplots(n_plots, 1, figsize=(9, 3.2 * n_plots), dpi=150, sharex=True)
    if n_plots == 1:
        axes = [axes]

    ax_best = axes[0]
    ax_mean = axes[1]
    ax_div = axes[2] if has_diversity else None

    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        lbl = _short_label(name)

        best_curve = traj.mean_best_fitness_history or traj.best_fitness_history
        if best_curve:
            steps_b = np.arange(len(best_curve))
            ax_best.plot(steps_b, best_curve, label=lbl, color=color, linewidth=2.0)

        if traj.mean_fitness_history:
            steps_m = np.arange(len(traj.mean_fitness_history))
            ax_mean.plot(steps_m, traj.mean_fitness_history, label=lbl, color=color, linewidth=1.8)

        if ax_div is not None and _has_meaningful_diversity(traj):
            steps_d = np.arange(len(traj.diversity_history))
            ax_div.plot(steps_d, traj.diversity_history, label=lbl, color=color, linewidth=1.8)

    ax_best.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax_best.set_ylabel("Mean best-so-far fitness", fontsize=10)
    _style_axis(ax_best)
    ax_best.legend(fontsize=8, loc="lower right", **_LEGEND_KW)

    ax_mean.set_ylabel("Mean fitness", fontsize=10)
    _style_axis(ax_mean)
    ax_mean.legend(fontsize=8, loc="lower right", **_LEGEND_KW)

    if ax_div is not None:
        ax_div.set_ylabel("Hamming dist (bits)", fontsize=10)
        _style_axis(ax_div)
        ax_div.legend(fontsize=8, loc="upper right", **_LEGEND_KW)
        ax_div.set_xlabel("Step", fontsize=10)
    else:
        ax_mean.set_xlabel("Step", fontsize=10)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_final_fitness_boxplots(
    trajectories: dict[str, Trajectory],
    save_path: str | Path,
    title: str = "Best fitness across restarts",
) -> Path:
    """Plot boxplots of final best fitness across restarts."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)

    names = list(trajectories.keys())
    data = [traj.group_best_fitness.detach().cpu().numpy() for traj in trajectories.values()]

    bplot = ax.boxplot(
        data,
        tick_labels=names,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.5),
    )

    for idx, patch in enumerate(bplot["boxes"]):
        patch.set_facecolor(PALETTE[idx % len(PALETTE)])
        patch.set_alpha(0.65)

    rng = np.random.default_rng(42)
    for idx, d in enumerate(data, 1):
        jitter = rng.normal(idx, 0.03, size=len(d))
        ax.scatter(jitter, d, alpha=0.45, color="#333333", s=14, zorder=3)

    # Clear legend for diamond/line markers
    ax.scatter([], [], marker="D", edgecolor="black", facecolor="white", s=28, label="Mean")
    ax.plot([], [], color="black", linewidth=1.5, label="Median")
    ax.legend(loc="lower right", fontsize=8, **_LEGEND_KW)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("Best fitness", fontsize=10)
    ax.set_xlabel("Strategy", fontsize=10)
    _style_axis(ax, grid_axis="y")
    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_diversity(
    trajectories: Trajectory | dict[str, Trajectory],
    save_path: str | Path,
    title: str = "Group diversity over steps",
) -> Path:
    """Plot mean pairwise Hamming distance (in bits) over steps."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    traj_dict: dict[str, Trajectory] = (
        {"Team": trajectories} if isinstance(trajectories, Trajectory) else trajectories
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)

    has_data = False
    for i, (name, traj) in enumerate(traj_dict.items()):
        if _has_meaningful_diversity(traj):
            has_data = True
            color = PALETTE[i % len(PALETTE)]
            steps = np.arange(len(traj.diversity_history))
            d_arr = np.asarray(traj.diversity_history)
            lbl = (
                f"{_short_label(name)} ({d_arr[0]:.1f}→{d_arr[-1]:.1f})"
                if len(traj_dict) <= 4
                else _short_label(name)
            )
            ax.plot(steps, d_arr, label=lbl, color=color, linewidth=2.0)

    if not has_data:
        ax.text(0.5, 0.5, "Requires multi-agent run (M > 1)", ha="center", va="center")
        ax.axis("off")
    else:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Step", fontsize=10)
        ax.set_ylabel("Mean Hamming distance (bits)", fontsize=10)
        _style_axis(ax)
        ax.legend(fontsize=8.5, loc="upper right", **_LEGEND_KW)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_agent_trajectories(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Agent fitness trajectories",
) -> Path:
    """Plot individual agent fitness, team mean, and team best over steps."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    m = _effective_n_agents(trajectory, n_agents)

    steps_count = len(trajectory.step_history)
    if steps_count > 0:
        curves = np.array([trajectory.get_agent_fitness_history(i)[0] for i in range(m)])
        steps = np.arange(curves.shape[1])

        for i in range(m):
            color = PALETTE[i % len(PALETTE)]
            lbl = f"A{i + 1}" if m <= 8 else None
            ax.plot(steps, curves[i], label=lbl, color=color, alpha=0.55, linewidth=1.3)

        team_best = np.maximum.accumulate(np.max(curves, axis=0))
        team_mean = np.mean(curves, axis=0)

        ax.plot(
            steps,
            team_best,
            label=f"Team best ({team_best[-1]:.3f})",
            color=_BEST_LINE_COLOR,
            linewidth=2.4,
            linestyle="-",
        )
        ax.plot(
            steps,
            team_mean,
            label=f"Team mean ({team_mean[-1]:.3f})",
            color=_MEAN_LINE_COLOR,
            linewidth=1.7,
            linestyle="--",
        )
        ax.legend(fontsize=8, loc="lower right", ncol=min(m + 2, 4), **_LEGEND_KW)
    else:
        ax.text(0.5, 0.5, "No step history available", ha="center", va="center")
        ax.axis("off")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Fitness", fontsize=10)
    _style_axis(ax)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _annotate_matrix(ax: plt.Axes, mat: np.ndarray, threshold: float = 0.5) -> None:
    """Annotate small heatmaps with readable distance numbers."""
    m = mat.shape[0]
    if m > 10:
        return
    fontsize = 8 if m <= 6 else 7
    for i in range(m):
        for j in range(m):
            val = mat[i, j]
            txt_color = "white" if val < threshold else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=fontsize)


def plot_multiagent_dispersion_heatmap(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Pairwise agent distance",
) -> Path:
    """Plot pairwise normalized Hamming distance heatmaps at start and end."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    m = max(2, _effective_n_agents(trajectory, n_agents))
    init_states = trajectory.initial_states[:m].float().cpu().numpy()
    final_states = trajectory.final_states[:m].float().cpu().numpy()

    dist_init = np.mean(np.abs(init_states[:, None, :] - init_states[None, :, :]), axis=-1)
    dist_final = np.mean(np.abs(final_states[:, None, :] - final_states[None, :, :]), axis=-1)

    for ax, mat, stage in ((axes[0], dist_init, "Initial"), (axes[1], dist_final, "Final")):
        triu = mat[np.triu_indices(m, 1)]
        mean_val = float(triu.mean()) if len(triu) > 0 else 0.0
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0)
        _annotate_matrix(ax, mat, threshold=0.5)
        ax.set_title(f"{stage} (mean: {mean_val:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Agent", fontsize=9)
        ax.set_ylabel("Agent", fontsize=9)
        ax.set_xticks(range(m))
        ax.set_yticks(range(m))
        ax.set_xticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
        ax.set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Distance / N")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_consensus(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Team bit consensus",
) -> Path:
    """Plot final/best bitstrings across all M agents and bitwise agreement."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    m = _effective_n_agents(trajectory, n_agents)
    n = trajectory.dimension
    bests = np.array([float(trajectory.best_fitness[i].item()) for i in range(m)])
    order = np.argsort(-bests)
    states = trajectory.best_states[:m].detach().cpu().numpy()[order]

    p_one = states.mean(axis=0)
    agreement = np.maximum(p_one, 1.0 - p_one) * 100.0
    full_consensus = int(np.sum(agreement >= 99.9))

    fig, (ax_mat, ax_bar) = plt.subplots(
        2,
        1,
        figsize=(max(9.0, min(12.0, 0.14 * n + 3.0)), max(4.6, 0.35 * m + 2.5)),
        dpi=150,
        height_ratios=[max(1.5, 0.28 * m), 1.3],
        sharex=True,
    )

    ax_mat.imshow(states, aspect="auto", cmap="Blues_r", origin="upper", interpolation="nearest")
    ax_mat.set_title(
        f"{title} ({full_consensus}/{n} bits in full agreement)",
        fontsize=12,
        fontweight="bold",
        pad=8,
    )
    ax_mat.set_ylabel("Agent (best fit)", fontsize=9)
    ax_mat.set_yticks(range(m))
    ax_mat.set_yticklabels([f"A{idx + 1} ({bests[idx]:.3f})" for idx in order], fontsize=8)
    ax_mat.spines["top"].set_visible(False)
    ax_mat.spines["right"].set_visible(False)

    bar_colors = [
        "#2ca02c" if a >= 99.9 else ("#1f77b4" if a >= 75.0 else "#999999") for a in agreement
    ]
    ax_bar.bar(np.arange(n), agreement, color=bar_colors, alpha=0.85, width=0.8)
    ax_bar.axhline(100.0, color="#2ca02c", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_bar.set_ylim(50, 108)
    ax_bar.set_ylabel("Agreement (%)", fontsize=9)
    ax_bar.set_xlabel("Bit index", fontsize=10)
    ax_bar.set_xlim(-0.5, n - 0.5)
    _style_axis(ax_bar, grid_axis="y")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_dashboard(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Multi-agent summary",
) -> Path:
    """Plot a 4-panel summary of multi-agent search dynamics."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    n = trajectory.dimension
    m = _effective_n_agents(trajectory, n_agents)
    steps_count = len(trajectory.step_history)

    # Panel 1: Agent curves + team best/mean
    team_best = None
    team_mean = None
    if steps_count > 0:
        curves = np.array([trajectory.get_agent_fitness_history(i)[0] for i in range(m)])
        steps = np.arange(curves.shape[1])

        for i in range(min(m, 8)):
            ax1.plot(
                steps,
                curves[i],
                label=f"A{i + 1}",
                color=PALETTE[i % len(PALETTE)],
                alpha=0.45,
                linewidth=1.2,
            )

        team_best = np.maximum.accumulate(np.max(curves, axis=0))
        team_mean = np.mean(curves, axis=0)
        ax1.plot(
            steps,
            team_mean,
            label=f"Team mean ({team_mean[-1]:.3f})",
            color=_MEAN_LINE_COLOR,
            linewidth=1.6,
            linestyle="--",
        )
        ax1.plot(
            steps,
            team_best,
            label=f"Team best ({team_best[-1]:.3f})",
            color=_BEST_LINE_COLOR,
            linewidth=2.4,
        )
        ax1.set_title("Agent & team fitness", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Step", fontsize=9)
        ax1.set_ylabel("Fitness", fontsize=9)
        _style_axis(ax1)
        ax1.legend(fontsize=7.5, loc="lower right", ncol=min(m + 2, 4), **_LEGEND_KW)
    else:
        ax1.text(0.5, 0.5, "No steps recorded", ha="center", va="center")
        ax1.axis("off")

    # Panel 2: Diversity over steps + Team best-mean fitness gap
    if _has_meaningful_diversity(trajectory):
        steps_div = np.arange(len(trajectory.diversity_history))
        l1 = ax2.plot(
            steps_div,
            trajectory.diversity_history,
            color="#0e7490",
            linewidth=2.0,
            label="Diversity (bits)",
        )
        ax2.set_title("Diversity & convergence gap", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Step", fontsize=9)
        ax2.set_ylabel("Mean Hamming dist (bits)", fontsize=9, color="#0e7490")
        _style_axis(ax2)

        lines = list(l1)
        if team_best is not None and team_mean is not None and len(team_best) > len(steps_div):
            gap = team_best[1 : len(steps_div) + 1] - team_mean[1 : len(steps_div) + 1]
            ax2_r = ax2.twinx()
            l2 = ax2_r.plot(
                steps_div,
                gap,
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.5,
                label="Best - Mean gap",
            )
            ax2_r.set_ylabel("Fitness gap", fontsize=9, color="#ff7f0e")
            ax2_r.spines["top"].set_visible(False)
            lines.extend(l2)
        labels = [ln.get_label() for ln in lines]
        ax2.legend(lines, labels, loc="upper right", fontsize=8, **_LEGEND_KW)
    else:
        ax2.text(0.5, 0.5, "No diversity history", ha="center", va="center")
        ax2.axis("off")

    # Panel 3: Start vs Best fitness per agent
    starts = [float(trajectory.initial_fitness[i].item()) for i in range(m)]
    bests = [float(trajectory.best_fitness[i].item()) for i in range(m)]
    x_pos = np.arange(1, m + 1)
    width = 0.36
    ax3.bar(
        x_pos - width / 2,
        starts,
        width=width,
        color="#cbd5e1",
        edgecolor="#475569",
        linewidth=0.6,
        label="Start",
    )
    ax3.bar(
        x_pos + width / 2,
        bests,
        width=width,
        color=[PALETTE[i % len(PALETTE)] for i in range(m)],
        alpha=0.88,
        edgecolor="#333333",
        linewidth=0.6,
        label="Best",
    )
    overall_best = max(bests)
    ax3.axhline(
        overall_best,
        color=_BEST_LINE_COLOR,
        linestyle="--",
        linewidth=1.8,
        label=f"Team best ({overall_best:.3f})",
    )
    y_min = min(starts + bests)
    y_max = max(starts + bests)
    margin = max(0.02, (y_max - y_min) * 0.15)
    ax3.set_ylim(max(0.0, y_min - margin), y_max + margin)
    ax3.set_title("Fitness gain by agent (Start → Best)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Agent", fontsize=9)
    ax3.set_ylabel("Fitness", fontsize=9)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"A{i}" for i in range(1, m + 1)], fontsize=8)
    _style_axis(ax3, grid_axis="y")
    ax3.legend(fontsize=8, loc="lower right", **_LEGEND_KW)

    # Panel 4: Final distance heatmap
    if m >= 2:
        final_states = trajectory.final_states[:m].float().cpu().numpy()
        dist_final = np.mean(np.abs(final_states[:, None, :] - final_states[None, :, :]), axis=-1)
        im4 = ax4.imshow(dist_final, cmap="magma", vmin=0.0, vmax=1.0)
        _annotate_matrix(ax4, dist_final, threshold=0.55)
        ax4.set_title(f"Final pairwise distance (N={n})", fontsize=11, fontweight="bold")
        ax4.set_xticks(range(m))
        ax4.set_yticks(range(m))
        ax4.set_xticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
        ax4.set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
        fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04, label="Distance / N")
    else:
        ax4.text(0.5, 0.5, "Single agent (M=1)", ha="center", va="center")
        ax4.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Neuroevolution training & policy interpretability plots
# ----------------------------------------------------------------------------


def plot_training_convergence(
    history: list[GenerationRecord],
    save_path: str | Path,
    title: str = "CMA-ES training",
    baseline_fitness: float | None = None,
    baseline_label: str = "HillClimber",
) -> Path:
    """Plot a 4-panel training diagnostic (fitness, gain, population spread, step size)."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=150)
    if not history:
        for ax in axes.ravel():
            ax.text(0.5, 0.5, "No training history", ha="center", va="center")
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    gens = np.array([rec.generation + 1 for rec in history])
    best_fits = np.array([rec.best_fitness for rec in history])
    gen_bests = np.array([rec.gen_best_fitness for rec in history])
    mean_fits = np.array([rec.gen_mean_fitness for rec in history])
    std_fits = np.array([rec.gen_std_fitness for rec in history])
    sigmas = np.array([rec.sigma for rec in history])

    gen_mins = np.array(
        [rec.metadata.get("gen_min_fitness", rec.gen_mean_fitness - rec.gen_std_fitness) for rec in history]
    )
    has_min = any("gen_min_fitness" in rec.metadata for rec in history)
    init_fit = history[0].metadata.get("initial_fitness", best_fits[0])

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    # 1. Fitness curves + baseline + improvement milestones
    if has_min:
        ax1.fill_between(gens, gen_mins, gen_bests, color="#94a3b8", alpha=0.14, label="Pop min–max")
    ax1.fill_between(
        gens,
        mean_fits - std_fits,
        mean_fits + std_fits,
        color="#ff7f0e",
        alpha=0.18,
        label="Gen mean ± 1 std",
    )
    ax1.plot(gens, mean_fits, label="Gen mean", color="#ff7f0e", linewidth=1.6)
    ax1.plot(gens, gen_bests, label="Gen best", color="#2ca02c", linewidth=1.6)
    ax1.plot(
        gens,
        best_fits,
        label=f"Best overall ({best_fits[-1]:.4f})",
        color="#1f77b4",
        linewidth=2.3,
    )

    imp_mask = np.diff(best_fits, prepend=best_fits[0] - 1.0) > 1e-6
    if imp_mask.any():
        ax1.scatter(gens[imp_mask], best_fits[imp_mask], color="#1f77b4", s=28, zorder=5)

    if "initial_fitness" in history[0].metadata:
        ax1.axhline(
            init_fit,
            color="#64748b",
            linestyle=":",
            linewidth=1.3,
            label=f"Initial ({init_fit:.4f})",
        )
    if baseline_fitness is not None:
        ax1.axhline(
            baseline_fitness,
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            label=f"{baseline_label} ({baseline_fitness:.4f})",
        )

    ax1.set_title("Fitness convergence", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Fitness", fontsize=9)
    ax1.set_xlabel("Generation", fontsize=9)
    _style_axis(ax1)
    ax1.legend(loc="best", fontsize=7.5, ncol=2, **_LEGEND_KW)

    # 2. Cumulative gain over initial fitness
    cum_gain = best_fits - float(init_fit)
    ax2.step(gens, cum_gain, where="mid", color="#2ca02c", linewidth=2.1, label="Net gain")
    ax2.fill_between(gens, 0.0, cum_gain, step="mid", color="#2ca02c", alpha=0.14)
    if imp_mask.any():
        ax2.scatter(
            gens[imp_mask],
            cum_gain[imp_mask],
            color=_BEST_STAR_COLOR,
            edgecolor="black",
            linewidth=0.6,
            s=40,
            zorder=5,
            label=f"Breakthroughs ({int(imp_mask.sum())})",
        )
    ax2.axhline(0.0, color="#666666", linewidth=0.8)
    pct_gain = (100.0 * cum_gain[-1] / abs(init_fit)) if abs(init_fit) > 1e-8 else 0.0
    ax2.set_title(
        f"Cumulative gain ({cum_gain[-1]:+.4f} / {pct_gain:+.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_ylabel("Δ Fitness vs initial", fontsize=9)
    ax2.set_xlabel("Generation", fontsize=9)
    _style_axis(ax2)
    ax2.legend(loc="lower right", fontsize=8, **_LEGEND_KW)

    # 3. Population diversity / spread across candidates
    gap = gen_bests - mean_fits
    ax3.plot(gens, std_fits, color="#1f77b4", linewidth=1.9, label="Pop std")
    ax3.plot(gens, gap, color="#ff7f0e", linestyle="--", linewidth=1.5, label="Gen best − mean")
    ax3.set_title("Candidate population spread", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Generation", fontsize=9)
    ax3.set_ylabel("Fitness spread", fontsize=9)
    _style_axis(ax3)
    ax3.legend(loc="upper right", fontsize=8, **_LEGEND_KW)

    # 4. CMA-ES step size (sigma) + concise stats box
    ax4.plot(gens, sigmas, label="Step size (σ)", color="#9467bd", linewidth=2.0)
    if np.all(sigmas > 0) and (np.max(sigmas) / max(np.min(sigmas), 1e-12) > 5.0):
        ax4.set_yscale("log")
    ax4.set_title("Mutation step size (σ)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Generation", fontsize=9)
    ax4.set_ylabel("σ", fontsize=9)
    _style_axis(ax4)

    best_gen = int(gens[int(np.argmax(best_fits))])
    total_time = sum(rec.elapsed_time for rec in history)
    total_evals = history[-1].metadata.get("total_evaluations")
    summary_lines = [
        f"Init → Best: {init_fit:.4f} → {best_fits[-1]:.4f}",
        f"Best gen: {best_gen}/{len(history)}",
        f"σ: {sigmas[0]:.3f} → {sigmas[-1]:.3f}",
        f"Time: {total_time:.2f}s" + (f" | Evals: {total_evals:,}" if total_evals else ""),
    ]
    ax4.text(
        0.04,
        0.06,
        "\n".join(summary_lines),
        transform=ax4.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )
    ax4.legend(loc="upper right", fontsize=8, **_LEGEND_KW)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multi_training_convergence(
    histories: dict[str, list[GenerationRecord]],
    save_path: str | Path,
    title: str = "Training comparison",
    baseline_fitness: float | None = None,
    baseline_label: str = "HillClimber",
) -> Path:
    """Compare best fitness, mean fitness, and step size across multiple training runs."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.2, 8.6), dpi=150, sharex=True)

    for i, (name, history) in enumerate(histories.items()):
        if not history:
            continue
        color = PALETTE[i % len(PALETTE)]
        lbl = _short_label(name)
        gens = np.array([rec.generation + 1 for rec in history])
        bests = np.array([rec.best_fitness for rec in history])
        means = np.array([rec.gen_mean_fitness for rec in history])
        stds = np.array([rec.gen_std_fitness for rec in history])
        sigmas = np.array([rec.sigma for rec in history])

        ax1.plot(gens, bests, label=f"{lbl} ({bests[-1]:.4f})", color=color, linewidth=2.0)
        ax2.plot(gens, means, label=lbl, color=color, linewidth=1.8)
        if len(histories) <= 4:
            ax2.fill_between(gens, means - stds, means + stds, color=color, alpha=0.12)
        ax3.plot(gens, sigmas, label=lbl, color=color, linewidth=1.7)

    if baseline_fitness is not None:
        ax1.axhline(
            baseline_fitness,
            color="#d62728",
            linestyle="--",
            linewidth=1.4,
            label=f"{baseline_label} ({baseline_fitness:.4f})",
        )

    ax1.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax1.set_ylabel("Best fitness", fontsize=10)
    _style_axis(ax1)
    ax1.legend(loc="lower right", fontsize=8, **_LEGEND_KW)

    ax2.set_ylabel("Gen mean fitness", fontsize=10)
    _style_axis(ax2)
    ax2.legend(loc="lower right", fontsize=8, **_LEGEND_KW)

    ax3.set_xlabel("Generation", fontsize=10)
    ax3.set_ylabel("Step size (σ)", fontsize=10)
    _style_axis(ax3)
    ax3.legend(loc="upper right", fontsize=8, **_LEGEND_KW)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_neural_feature_importance(
    strategy: NeuralLocalSearchStrategy,
    save_path: str | Path,
    title: str = "Feature importance",
    problem: Any = None,
) -> Path:
    """Plot learned linear weights or autograd input sensitivities sorted by importance."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    feat_names = strategy.feature_config.get_feature_names(strategy.n_agents)

    if isinstance(strategy.policy, LinearScorer):
        weights_dict = strategy.policy.get_feature_weights(feat_names)
        items = sorted(weights_dict.items(), key=lambda kv: abs(kv[1]))
        names = [k for k, _ in items]
        values = [v for _, v in items]
        subtitle = "Linear policy weights (sorted by magnitude)"
        x_label = "Weight"
        is_signed = True
    else:
        from neurols.analysis.interpretability import ModelInspector, compute_feature_sensitivities
        from neurols.problems.nk_landscape import NKLandscape

        prob = problem if problem is not None else NKLandscape(n=12, k=2, seed=42)
        try:
            n_samples = max(4, strategy.n_agents * 2)
            sample_states = prob.sample_initial_states((n_samples,))
            sens_map = compute_feature_sensitivities(strategy, sample_states, prob)
        except Exception:
            inspector = ModelInspector(strategy, n_agents=strategy.n_agents)
            vec = inspector.sample_random_feature_vector(seed=42)
            sens_map = inspector.evaluate_single_action(vec).feature_sensitivities

        items = sorted(sens_map.items(), key=lambda kv: kv[1])
        names = [k for k, _ in items]
        values = [float(v) for _, v in items]
        subtitle = "Autograd input sensitivity |∂score/∂x|"
        x_label = "Mean |∂score/∂x|"
        is_signed = False

    fig, ax = plt.subplots(figsize=(8.8, max(4.0, 0.42 * len(names) + 1.0)), dpi=150)

    if is_signed:
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in values]
        bars = ax.barh(names, values, color=colors, alpha=0.85, edgecolor="#333333", linewidth=0.5)
        ax.bar_label(bars, fmt="%+.3f", padding=4, fontsize=9)
        ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
        if values:
            max_abs = max(abs(min(values)), abs(max(values)), 0.1)
            ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
    else:
        total_val = sum(abs(v) for v in values) or 1.0
        bars = ax.barh(names, values, color="#1f77b4", alpha=0.85, edgecolor="#333333", linewidth=0.5)
        labels = [f"{v:.3f} ({100.0 * v / total_val:.0f}%)" for v in values]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
        if values:
            ax.set_xlim(0.0, max(max(values), 0.1) * 1.35)

    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel("Feature", fontsize=10)
    _style_axis(ax, grid_axis="x")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_fitness_vs_agents(
    records: list[Any],
    save_path: str | Path,
    title: str = "Best fitness vs. number of agents",
) -> Path:
    """Plot best fitness as a function of the number of agents."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    model_names = sorted(list({r.model_name for r in records}))

    for i, model in enumerate(model_names):
        color = PALETTE[i % len(PALETTE)]
        mod_records = [r for r in records if r.model_name == model]
        is_group_aware = any(getattr(r, "is_group_aware", True) for r in mod_records)

        if not is_group_aware:
            sorted_recs = sorted(mod_records, key=lambda r: r.n_agents)
            seen_m: set[int] = set()
            unique_recs = []
            for r in sorted_recs:
                if r.n_agents not in seen_m:
                    seen_m.add(r.n_agents)
                    unique_recs.append(r)

            x = [r.n_agents for r in unique_recs]
            y = [r.mean_team_best_fitness for r in unique_recs]
            ax.plot(
                x,
                y,
                label=f"{model} (Independent)",
                color=color,
                marker="s",
                linestyle="-",
                linewidth=2.0,
                alpha=0.9,
            )
        else:
            sharing_recs = sorted(
                [r for r in mod_records if r.share_info], key=lambda r: r.n_agents
            )
            if sharing_recs:
                x_s = [r.n_agents for r in sharing_recs]
                y_s = [r.mean_team_best_fitness for r in sharing_recs]
                ax.plot(
                    x_s,
                    y_s,
                    label=f"{model} (Shared)",
                    color=color,
                    marker="o",
                    linestyle="-",
                    linewidth=2.0,
                )

            noshar_recs = sorted(
                [r for r in mod_records if not r.share_info or r.n_agents == 1],
                key=lambda r: r.n_agents,
            )
            seen_m_ns: set[int] = set()
            unique_ns = []
            for r in noshar_recs:
                if r.n_agents not in seen_m_ns:
                    seen_m_ns.add(r.n_agents)
                    unique_ns.append(r)

            if len(unique_ns) > 1:
                x_ns = [r.n_agents for r in unique_ns]
                y_ns = [r.mean_team_best_fitness for r in unique_ns]
                ax.plot(
                    x_ns,
                    y_ns,
                    label=f"{model} (No sharing)",
                    color=color,
                    linestyle="--",
                    marker="x",
                    linewidth=1.8,
                    alpha=0.85,
                )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Number of agents (M)", fontsize=10)
    ax.set_ylabel("Mean team best fitness", fontsize=10)
    _style_axis(ax)
    ax.legend(fontsize=8.5, loc="lower right", **_LEGEND_KW)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sharing_gain_bars(
    records: list[Any],
    save_path: str | Path,
    title: str = "Gain from information sharing",
) -> Path:
    """Plot fitness gain from information sharing across group sizes."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    agent_counts = sorted(list({r.n_agents for r in records if r.n_agents > 1}))
    models = sorted(list({r.model_name for r in records if getattr(r, "is_group_aware", True)}))

    has_pairs = any(
        any(r.model_name == mod and r.n_agents == m and r.share_info for r in records)
        and any(r.model_name == mod and r.n_agents == m and not r.share_info for r in records)
        for mod in models
        for m in agent_counts
    )

    if not agent_counts or not models or not has_pairs:
        ax.text(0.5, 0.5, "Requires both sharing and non-sharing runs (M > 1)", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    x = np.arange(len(agent_counts))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        gains = []
        for m in agent_counts:
            r_s = next(
                (r for r in records if r.model_name == model and r.n_agents == m and r.share_info),
                None,
            )
            r_ns = next(
                (
                    r
                    for r in records
                    if r.model_name == model and r.n_agents == m and not r.share_info
                ),
                None,
            )
            gain = (
                (r_s.mean_team_best_fitness - r_ns.mean_team_best_fitness)
                if (r_s and r_ns)
                else 0.0
            )
            gains.append(gain)

        color = PALETTE[i % len(PALETTE)]
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            gains,
            width,
            label=_short_label(model),
            color=color,
            alpha=0.85,
            edgecolor="#333333",
            linewidth=0.5,
        )
        ax.bar_label(bars, fmt="%+.3f", padding=3, fontsize=8)

    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Number of agents (M)", fontsize=10)
    ax.set_ylabel("Δ Fitness (shared − no sharing)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"M = {m}" for m in agent_counts])
    _style_axis(ax, grid_axis="y")
    ax.legend(fontsize=8.5, loc="best", **_LEGEND_KW)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_benchmark_dashboard(
    trajectories: dict[str, Trajectory],
    save_path: str | Path,
    title: str = "Benchmark summary",
) -> Path:
    """Plot a 4-panel benchmark comparison dashboard."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    # Panel 1: Best fitness over steps
    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        lbl = _short_label(name)
        if (
            traj.step_history
            and len(traj.step_history) > 0
            and getattr(traj.step_history[0], "best_fitness", None) is not None
            and traj.step_history[0].best_fitness.ndim > 0
        ):
            m = traj.get_n_agents()
            step_bests = [
                rec.best_fitness.view(-1, m).max(dim=-1).values
                if m > 1 and rec.best_fitness.numel() % m == 0
                else rec.best_fitness
                for rec in traj.step_history
            ]
            b_means = np.array([b.mean().item() for b in step_bests])
            b_stds = np.array(
                [b.std(unbiased=False).item() if b.numel() > 1 else 0.0 for b in step_bests]
            )
            steps = np.arange(len(b_means))
            ax1.plot(steps, b_means, label=f"{lbl} ({b_means[-1]:.3f})", color=color, linewidth=2.0)
            ax1.fill_between(steps, b_means - b_stds, b_means + b_stds, color=color, alpha=0.12)
        elif traj.best_fitness_history:
            steps = np.arange(len(traj.best_fitness_history))
            ax1.plot(
                steps,
                traj.best_fitness_history,
                label=f"{lbl} ({traj.best_fitness_history[-1]:.3f})",
                color=color,
                linewidth=2.0,
            )
    ax1.set_title("Best fitness so far (±1 std)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Step", fontsize=9)
    ax1.set_ylabel("Fitness", fontsize=9)
    _style_axis(ax1)
    ax1.legend(fontsize=8, loc="lower right", **_LEGEND_KW)

    # Panel 2: Mean fitness over steps
    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        if traj.mean_fitness_history:
            steps = np.arange(len(traj.mean_fitness_history))
            ax2.plot(
                steps,
                traj.mean_fitness_history,
                label=_short_label(name),
                color=color,
                linewidth=1.8,
            )
    ax2.set_title("Mean fitness over steps", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Step", fontsize=9)
    ax2.set_ylabel("Fitness", fontsize=9)
    _style_axis(ax2)
    ax2.legend(fontsize=8, loc="lower right", **_LEGEND_KW)

    # Panel 3: Final fitness boxplots
    names = list(trajectories.keys())
    data = [traj.group_best_fitness.detach().cpu().numpy() for traj in trajectories.values()]
    bplot = ax3.boxplot(
        data,
        tick_labels=names,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.5),
    )
    for idx, patch in enumerate(bplot["boxes"]):
        patch.set_facecolor(PALETTE[idx % len(PALETTE)])
        patch.set_alpha(0.65)

    rng = np.random.default_rng(42)
    for idx, d in enumerate(data, 1):
        jitter = rng.normal(idx, 0.03, size=len(d))
        ax3.scatter(jitter, d, alpha=0.45, color="#333333", s=14, zorder=3)

    ax3.set_title("Final best fitness", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Fitness", fontsize=9)
    ax3.tick_params(axis="x", rotation=20, labelsize=8)
    _style_axis(ax3, grid_axis="y")

    # Panel 4: Multi-agent diversity (only if M > 1), else Total evaluations
    if _has_meaningful_diversity(trajectories):
        for i, (name, traj) in enumerate(trajectories.items()):
            if _has_meaningful_diversity(traj):
                color = PALETTE[i % len(PALETTE)]
                steps = np.arange(len(traj.diversity_history))
                ax4.plot(
                    steps,
                    traj.diversity_history,
                    label=_short_label(name),
                    color=color,
                    linewidth=1.8,
                )
        ax4.set_title("Group diversity over steps", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Step", fontsize=9)
        ax4.set_ylabel("Mean Hamming dist (bits)", fontsize=9)
        _style_axis(ax4)
        ax4.legend(fontsize=8, loc="upper right", **_LEGEND_KW)
    else:
        evals = [traj.total_evaluations for traj in trajectories.values()]
        bar_cols = [PALETTE[i % len(PALETTE)] for i in range(len(names))]
        bars = ax4.barh(
            names,
            evals,
            color=bar_cols,
            alpha=0.85,
            edgecolor="#333333",
            linewidth=0.5,
        )
        ax4.bar_label(bars, fmt="%d", padding=4, fontsize=8)
        if evals:
            ax4.set_xlim(0, max(evals) * 1.18)
        ax4.set_title("Total evaluations", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Evaluations", fontsize=9)
        ax4.tick_params(axis="y", labelsize=8)
        _style_axis(ax4, grid_axis="x")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Plot registry and CLI helpers
# ----------------------------------------------------------------------------


@dataclass
class PlotDefinition:
    """Specification of an available visualization."""

    name: str
    tags: list[str]
    description: str
    category: str  # "benchmark", "training", "explore", "multiagent"
    default_filename: str
    render_fn: Callable[..., Path]


PLOT_REGISTRY: dict[str, PlotDefinition] = {
    # Benchmark plots
    "dashboard": PlotDefinition(
        name="dashboard",
        tags=["benchmark", "summary", "default"],
        description="4-panel benchmark summary (best, mean, boxplots, diversity/evaluations)",
        category="benchmark",
        default_filename="benchmark_dashboard.png",
        render_fn=plot_benchmark_dashboard,
    ),
    "boxplots": PlotDefinition(
        name="boxplots",
        tags=["benchmark", "distribution"],
        description="Final best fitness boxplots across restarts",
        category="benchmark",
        default_filename="boxplot_comparison.png",
        render_fn=plot_final_fitness_boxplots,
    ),
    "convergence": PlotDefinition(
        name="convergence",
        tags=["benchmark", "dynamics"],
        description="Mean fitness convergence curves over steps",
        category="benchmark",
        default_filename="convergence_comparison.png",
        render_fn=plot_convergence_curves,
    ),
    "step_trajectories": PlotDefinition(
        name="step_trajectories",
        tags=["benchmark", "dynamics"],
        description="Best and mean fitness trajectories over steps",
        category="benchmark",
        default_filename="step_trajectories.png",
        render_fn=plot_step_trajectories,
    ),
    # Multi-agent plots (only generated when M > 1)
    "diversity": PlotDefinition(
        name="diversity",
        tags=["benchmark", "multiagent", "explore"],
        description="Mean pairwise Hamming distance over steps (M > 1)",
        category="multiagent",
        default_filename="diversity_dynamics.png",
        render_fn=plot_multiagent_diversity,
    ),
    "multiagent_trajectories": PlotDefinition(
        name="multiagent_trajectories",
        tags=["multiagent", "explore", "dynamics"],
        description="Individual agent fitness curves and team best (M > 1)",
        category="multiagent",
        default_filename="multiagent_trajectories.png",
        render_fn=plot_multiagent_agent_trajectories,
    ),
    "multiagent_trajectory_2d": PlotDefinition(
        name="multiagent_trajectory_2d",
        tags=["multiagent", "explore", "diagnostics"],
        description="Joint 2D trajectory of all agents in shared PCA/MDS space (M > 1)",
        category="multiagent",
        default_filename="multiagent_trajectory_2d.png",
        render_fn=plot_multiagent_trajectory_2d,
    ),
    "multiagent_dispersion": PlotDefinition(
        name="multiagent_dispersion",
        tags=["multiagent", "explore", "heatmap"],
        description="Initial and final pairwise distance heatmaps (M > 1)",
        category="multiagent",
        default_filename="multiagent_dispersion.png",
        render_fn=plot_multiagent_dispersion_heatmap,
    ),
    "multiagent_consensus": PlotDefinition(
        name="multiagent_consensus",
        tags=["multiagent", "explore", "diagnostics"],
        description="Team final bitstrings and per-bit consensus across agents (M > 1)",
        category="multiagent",
        default_filename="multiagent_consensus.png",
        render_fn=plot_multiagent_consensus,
    ),
    "multiagent_dashboard": PlotDefinition(
        name="multiagent_dashboard",
        tags=["multiagent", "summary", "default"],
        description="4-panel summary of multi-agent search (M > 1)",
        category="multiagent",
        default_filename="multiagent_dashboard.png",
        render_fn=plot_multiagent_dashboard,
    ),
    "fitness_vs_agents": PlotDefinition(
        name="fitness_vs_agents",
        tags=["benchmark", "multiagent"],
        description="Best fitness as a function of agent count",
        category="benchmark",
        default_filename="fitness_vs_agents.png",
        render_fn=plot_fitness_vs_agents,
    ),
    "sharing_gain": PlotDefinition(
        name="sharing_gain",
        tags=["benchmark", "multiagent"],
        description="Fitness gain from information sharing",
        category="benchmark",
        default_filename="sharing_gain.png",
        render_fn=plot_sharing_gain_bars,
    ),
    # Training plots
    "training": PlotDefinition(
        name="training",
        tags=["training", "default", "benchmark"],
        description="CMA-ES training summary (fitness, gain, spread, sigma)",
        category="training",
        default_filename="training_convergence.png",
        render_fn=plot_training_convergence,
    ),
    "feature_importance": PlotDefinition(
        name="feature_importance",
        tags=["training", "model"],
        description="Policy feature weights or autograd input sensitivities",
        category="training",
        default_filename="feature_importance.png",
        render_fn=plot_neural_feature_importance,
    ),
    # Exploration plots
    "exploration_dashboard": PlotDefinition(
        name="exploration_dashboard",
        tags=["explore", "summary", "default"],
        description="4-panel exploration overview (adapts to single or multi-agent)",
        category="explore",
        default_filename="exploration_dashboard.png",
        render_fn=plot_exploration_dashboard,
    ),
    "fitness_evolution": PlotDefinition(
        name="fitness_evolution",
        tags=["explore", "dynamics"],
        description="Fitness evolution over search steps",
        category="explore",
        default_filename="fitness_evolution.png",
        render_fn=plot_fitness_evolution,
    ),
    "bitstring_evolution": PlotDefinition(
        name="bitstring_evolution",
        tags=["explore", "diagnostics"],
        description="Bit values and aligned flip counts per bit",
        category="explore",
        default_filename="bitstring_evolution.png",
        render_fn=plot_bitstring_evolution,
    ),
    "trajectory_2d": PlotDefinition(
        name="trajectory_2d",
        tags=["explore", "diagnostics"],
        description="2D projection of the search trajectory (PCA or MDS)",
        category="explore",
        default_filename="search_trajectory_2d.png",
        render_fn=plot_search_trajectory_2d,
    ),
    "action_ranks": PlotDefinition(
        name="action_ranks",
        tags=["explore", "diagnostics"],
        description="Distribution and timeline of chosen move ranks",
        category="explore",
        default_filename="action_ranks.png",
        render_fn=plot_action_ranks,
    ),
    "move_deltas": PlotDefinition(
        name="move_deltas",
        tags=["explore", "diagnostics"],
        description="Fitness changes (Δf) of chosen moves",
        category="explore",
        default_filename="move_deltas.png",
        render_fn=plot_move_deltas,
    ),
}

MULTIAGENT_ONLY_PLOTS: set[str] = {
    "diversity",
    "multiagent_trajectories",
    "multiagent_trajectory_2d",
    "multiagent_dispersion",
    "multiagent_consensus",
    "multiagent_dashboard",
    "fitness_vs_agents",
    "sharing_gain",
}

PLOT_GROUPS: dict[str, list[str]] = {
    "default_benchmark": ["dashboard", "boxplots", "convergence", "step_trajectories"],
    "default_multiagent": [
        "multiagent_dashboard",
        "multiagent_consensus",
        "multiagent_dispersion",
        "diversity",
        "multiagent_trajectories",
    ],
    "default_training": ["training", "feature_importance"],
    "default_explore": [
        "exploration_dashboard",
        "trajectory_2d",
        "bitstring_evolution",
        "action_ranks",
        "fitness_evolution",
        "move_deltas",
    ],
    "all_benchmark": ["dashboard", "boxplots", "convergence", "step_trajectories", "diversity", "training"],
    "all_multiagent": [
        "multiagent_dashboard",
        "multiagent_trajectory_2d",
        "multiagent_consensus",
        "multiagent_dispersion",
        "multiagent_trajectories",
        "diversity",
        "fitness_vs_agents",
        "sharing_gain",
    ],
    "all_explore": [
        "exploration_dashboard",
        "fitness_evolution",
        "bitstring_evolution",
        "trajectory_2d",
        "action_ranks",
        "move_deltas",
        "multiagent_dashboard",
        "multiagent_consensus",
        "multiagent_dispersion",
        "multiagent_trajectories",
        "diversity",
    ],
    "all_training": ["training", "feature_importance"],
    "all": list(PLOT_REGISTRY.keys()),
}


def resolve_plot_names(
    specs: str | list[str] | None,
    context: str = "benchmark",
) -> list[str]:
    """Resolve plot names or group aliases into a list of plot names.

    Supports:
    - Group aliases: '@default', '@all', '@benchmark', '@explore', '@training', '@multiagent'
    - Comma-separated names: 'convergence,boxplots,trajectory_2d'
    - Exclusion with '-': '@all,-move_deltas'
    """
    if specs is None:
        if context == "explore":
            return list(PLOT_GROUPS["default_explore"])
        elif context == "training":
            return list(PLOT_GROUPS["default_training"])
        return list(PLOT_GROUPS["default_benchmark"])

    if isinstance(specs, str):
        tokens = [t.strip() for t in specs.replace(";", ",").split(",") if t.strip()]
    else:
        tokens = list(specs)

    included: list[str] = []
    excluded: set[str] = set()

    for token in tokens:
        is_exclude = token.startswith("-")
        clean = token.lstrip("-@").strip()

        if clean in ("default", f"default_{context}"):
            group_key = f"default_{context}"
            items = PLOT_GROUPS.get(group_key, PLOT_GROUPS["default_benchmark"])
        elif clean in ("all", f"all_{context}"):
            group_key = f"all_{context}" if f"all_{context}" in PLOT_GROUPS else "all"
            items = PLOT_GROUPS.get(group_key, list(PLOT_REGISTRY.keys()))
        elif clean in ("benchmark", "explore", "training", "multiagent"):
            items = [
                name for name, p in PLOT_REGISTRY.items() if clean in p.tags or p.category == clean
            ]
        elif clean in PLOT_GROUPS:
            items = PLOT_GROUPS[clean]
        elif clean in PLOT_REGISTRY:
            items = [clean]
        else:
            matches = [
                name for name, p in PLOT_REGISTRY.items() if clean in p.tags or clean == name
            ]
            if matches:
                items = matches
            else:
                raise ValueError(
                    f"Unknown plot name or keyword '{token}'. "
                    f"Available plots: {list(PLOT_REGISTRY.keys())}, "
                    f"Available groups: ['@default', '@all', '@benchmark', '@explore', '@training', '@multiagent']"
                )

        if is_exclude:
            excluded.update(items)
        else:
            for item in items:
                if item not in included:
                    included.append(item)

    return [name for name in included if name not in excluded and name in PLOT_REGISTRY]
