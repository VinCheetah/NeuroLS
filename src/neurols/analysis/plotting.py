"""Plotting utilities for local search and neuroevolution."""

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

# Palette of distinct colors for plots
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


def _style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply clean, consistent styling to an axis."""
    ax.grid(True, linestyle="--", alpha=0.3, axis=grid_axis)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ----------------------------------------------------------------------------
# 2D projection helpers
# ----------------------------------------------------------------------------


def project_2d_pca(states: np.ndarray) -> np.ndarray:
    """Project binary states (T, N) to 2D using PCA (SVD)."""
    if len(states) < 2:
        return np.zeros((len(states), 2))

    arr = states.astype(np.float64)
    centered = arr - arr.mean(axis=0, keepdims=True)
    if np.allclose(centered, 0.0):
        return np.zeros((len(states), 2))

    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] < 2:
        coords = np.zeros((len(states), 2))
        coords[:, 0] = centered @ vt[0]
        return coords

    return centered @ vt[:2].T


def project_2d_mds(states: np.ndarray) -> np.ndarray:
    """Project binary states (T, N) to 2D using classical MDS on Hamming distances."""
    t = len(states)
    if t < 2:
        return np.zeros((t, 2))

    arr = states.astype(np.float64)
    # Pairwise Hamming distances
    diff = np.abs(arr[:, None, :] - arr[None, :, :])
    d = np.sum(diff, axis=-1)

    # Double centering: B = -0.5 * H * D^2 * H
    h = np.eye(t) - np.ones((t, t)) / t
    b = -0.5 * (h @ (d**2) @ h)

    eigvals, eigvecs = np.linalg.eigh(b)
    idx = np.argsort(eigvals)[::-1]
    top_vals = np.maximum(eigvals[idx[:2]], 0.0)
    top_vecs = eigvecs[:, idx[:2]]

    coords = top_vecs * np.sqrt(top_vals)
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((t, 2 - coords.shape[1]))])
    return coords


# ----------------------------------------------------------------------------
# Single-run exploration plots
# ----------------------------------------------------------------------------


def plot_fitness_evolution(
    trajectory: Trajectory,
    save_path: str | Path,
    title: str = "Fitness evolution",
    agent_idx: int = 0,
) -> Path:
    """Plot current and best fitness over steps for a single run."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    curr_fit, best_fit = trajectory.get_agent_fitness_history(agent_idx=agent_idx)
    steps = np.arange(len(curr_fit))

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    ax.plot(steps, best_fit, label="Best so far", color="#2ca02c", linewidth=2.0, linestyle="-")
    ax.plot(
        steps,
        curr_fit,
        label="Current",
        color="#1f77b4",
        linewidth=1.5,
        alpha=0.85,
        linestyle="-",
    )

    # Mark points where a new best was reached
    if len(best_fit) > 1:
        improved_mask = np.diff(best_fit, prepend=best_fit[0]) > 1e-6
        if improved_mask.any():
            ax.scatter(
                steps[improved_mask],
                best_fit[improved_mask],
                color="#ff7f0e",
                s=36,
                zorder=5,
                label="New best",
            )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Fitness", fontsize=10)
    _style_axis(ax)
    ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white", framealpha=0.9)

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
    """Plot bit values over time and highlight flipped bits."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(states)
    if arr.ndim == 1:
        arr = arr[None, :]
    t, n = arr.shape

    fig, (ax_heat, ax_hist) = plt.subplots(
        1, 2, figsize=(10, max(4.0, min(8.0, 0.12 * t))), dpi=150, width_ratios=[4, 1], sharey=True
    )

    # Heatmap of bit values (0 = blue, 1 = light)
    ax_heat.imshow(arr, aspect="auto", cmap="Blues_r", origin="upper", interpolation="nearest")
    ax_heat.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax_heat.set_xlabel("Bit index", fontsize=10)
    ax_heat.set_ylabel("Step", fontsize=10)

    # Mark flipped bits
    flip_counts = np.zeros(n, dtype=int)
    if chosen_moves is not None and len(chosen_moves) > 0:
        for step_idx, locus in enumerate(chosen_moves):
            if 0 <= locus < n and step_idx < t:
                ax_heat.scatter(
                    [locus], [step_idx], color="#d62728", s=18, marker="x", linewidths=1.2, zorder=5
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

    # Total flips per bit
    ax_hist.barh(np.arange(n), flip_counts, color="#1f77b4", alpha=0.85)
    ax_hist.set_title("Flips per bit", fontsize=10, fontweight="bold")
    ax_hist.set_xlabel("Flips", fontsize=9)
    _style_axis(ax_hist, grid_axis="x")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_search_trajectory_2d(
    states: np.ndarray,
    fitness: np.ndarray,
    save_path: str | Path,
    method: str = "pca",
    title: str = "Search trajectory",
) -> Path:
    """Plot the 2D projection of visited states colored by fitness."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 6.0), dpi=150)

    if len(states) == 0:
        ax.text(0.5, 0.5, "No trajectory data", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    method_clean = method.lower().strip()
    if method_clean == "mds":
        coords = project_2d_mds(states)
        method_label = "MDS"
    else:
        coords = project_2d_pca(states)
        method_label = "PCA"

    t = len(coords)

    # Trajectory path
    if t > 1:
        ax.plot(
            coords[:, 0],
            coords[:, 1],
            color="#7f7f7f",
            linewidth=1.2,
            linestyle="-",
            alpha=0.5,
            zorder=2,
        )
        # Small direction arrows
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

    # Points colored by fitness
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=fitness[:t],
        cmap="viridis",
        s=32,
        alpha=0.9,
        edgecolor="#333333",
        linewidth=0.4,
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Fitness", fontsize=10)

    # Start, end, and best points
    ax.scatter(
        coords[0, 0],
        coords[0, 1],
        color="#2ca02c",
        s=90,
        marker="o",
        edgecolor="black",
        label="Start",
        zorder=6,
    )
    ax.scatter(
        coords[-1, 0],
        coords[-1, 1],
        color="#d62728",
        s=90,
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
            color="gold",
            s=140,
            marker="*",
            edgecolor="black",
            label=f"Best ({fitness[best_idx]:.4f})",
            zorder=7,
        )

    ax.set_title(f"{title} ({method_label})", fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Component 1", fontsize=10)
    ax.set_ylabel("Component 2", fontsize=10)
    _style_axis(ax)
    ax.legend(loc="best", fontsize=9, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_action_ranks(
    ranks: np.ndarray,
    save_path: str | Path,
    title: str = "Action ranks",
) -> Path:
    """Plot the distribution and timeline of chosen move ranks."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, width_ratios=[1, 1.4])

    if len(ranks) == 0:
        ax1.text(0.5, 0.5, "No rank data", ha="center", va="center")
        ax2.text(0.5, 0.5, "No rank data", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    # 1. Rank distribution
    rank0_count = int(np.sum(ranks == 0))
    rank1_count = int(np.sum(ranks == 1))
    rank2_count = int(np.sum(ranks == 2))
    rank_ge3_count = int(np.sum(ranks >= 3))
    total_moves = len(ranks)

    categories = [
        "Rank 0\n(Best)",
        "Rank 1",
        "Rank 2",
        "Rank ≥ 3",
    ]
    counts = [rank0_count, rank1_count, rank2_count, rank_ge3_count]
    pcts = [100.0 * c / max(1, total_moves) for c in counts]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    bars = ax1.bar(categories, pcts, color=colors, alpha=0.85, edgecolor="#333333", linewidth=0.6)
    for bar, pct, cnt in zip(bars, pcts, counts, strict=False):
        if cnt > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{pct:.1f}%\n({cnt})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax1.set_ylim(0, max(pcts, default=10) * 1.25 + 5)
    ax1.set_title("Rank distribution", fontsize=11, fontweight="bold")
    ax1.set_ylabel("% of moves", fontsize=10)
    _style_axis(ax1, grid_axis="y")

    # 2. Rank timeline
    steps = np.arange(len(ranks))
    ax2.plot(steps, ranks, color="#1f77b4", alpha=0.7, linewidth=1.4)
    ax2.scatter(steps, ranks, color="#1f77b4", s=16, alpha=0.8)
    ax2.axhline(0, color="#2ca02c", linestyle="--", linewidth=1.2, label="Rank 0 (Best)")

    ax2.set_title("Rank over steps", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Step", fontsize=10)
    ax2.set_ylabel("Rank in neighborhood", fontsize=10)
    _style_axis(ax2)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_move_deltas(
    deltas: np.ndarray,
    save_path: str | Path,
    title: str = "Fitness change per step",
) -> Path:
    """Plot fitness changes (delta) of chosen moves at each step."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)

    if len(deltas) == 0:
        ax.text(0.5, 0.5, "No delta data", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    steps = np.arange(len(deltas))

    # Green for improvements, red for worsening moves
    colors = ["#2ca02c" if d > 1e-6 else ("#d62728" if d < -1e-6 else "#999999") for d in deltas]
    ax.bar(steps, deltas, color=colors, alpha=0.85, width=0.8)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)

    improving = int(np.sum(deltas > 1e-6))
    neutral = int(np.sum(np.abs(deltas) <= 1e-6))
    worsening = int(np.sum(deltas < -1e-6))

    ax.set_title(
        f"{title} (improving: {improving}, neutral: {neutral}, worsening: {worsening})",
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
    method: str = "pca",
    title: str = "Exploration summary",
) -> Path:
    """Plot a 4-panel overview of a single search run."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    states = trajectory.get_states_matrix(agent_idx=agent_idx)
    curr_fit, best_fit = trajectory.get_agent_fitness_history(agent_idx=agent_idx)
    ranks = trajectory.get_action_ranks(agent_idx=agent_idx)
    deltas = trajectory.get_chosen_deltas(agent_idx=agent_idx)
    chosen_moves = trajectory.get_chosen_moves(agent_idx=agent_idx)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # 1. Fitness over steps
    ax1 = axes[0, 0]
    steps_fit = np.arange(len(curr_fit))
    ax1.plot(
        steps_fit, best_fit, label="Best so far", color="#2ca02c", linewidth=2.0, linestyle="-"
    )
    ax1.plot(steps_fit, curr_fit, label="Current", color="#1f77b4", linestyle="-", linewidth=1.5)
    ax1.set_title("Fitness over steps", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Step", fontsize=9)
    ax1.set_ylabel("Fitness", fontsize=9)
    _style_axis(ax1)
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    # 2. 2D trajectory
    ax2 = axes[0, 1]
    coords = project_2d_pca(states) if method.lower() != "mds" else project_2d_mds(states)
    if len(coords) > 1:
        ax2.plot(coords[:, 0], coords[:, 1], color="#888888", linewidth=1.0, alpha=0.5)
    sc = ax2.scatter(
        coords[:, 0], coords[:, 1], c=curr_fit[: len(coords)], cmap="viridis", s=28, alpha=0.9
    )
    ax2.scatter(
        coords[0, 0], coords[0, 1], color="#2ca02c", s=80, marker="o", label="Start", zorder=5
    )
    ax2.scatter(
        coords[-1, 0], coords[-1, 1], color="#d62728", s=80, marker="s", label="End", zorder=5
    )
    if len(curr_fit) > 0 and len(coords) > 0:
        best_step = int(np.argmax(curr_fit[: len(coords)]))
        ax2.scatter(
            coords[best_step, 0],
            coords[best_step, 1],
            color="gold",
            s=120,
            marker="*",
            label="Best",
            zorder=6,
        )
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Fitness", fontsize=8)
    ax2.set_title(f"2D trajectory ({method.upper()})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Component 1", fontsize=9)
    ax2.set_ylabel("Component 2", fontsize=9)
    ax2.legend(loc="best", fontsize=8, frameon=True, facecolor="white")
    _style_axis(ax2)

    # 3. Bit values
    ax3 = axes[1, 0]
    ax3.imshow(states, aspect="auto", cmap="Blues_r", origin="upper", interpolation="nearest")
    if len(chosen_moves) > 0:
        for s_idx, m_idx in enumerate(chosen_moves):
            if 0 <= m_idx < states.shape[1] and s_idx < len(states):
                ax3.scatter([m_idx], [s_idx], color="#d62728", s=14, marker="x", linewidths=1.2)
    ax3.set_title("Bitstring evolution", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Bit index", fontsize=9)
    ax3.set_ylabel("Step", fontsize=9)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # 4. Action rank or step delta
    ax4 = axes[1, 1]
    if len(ranks) > 0:
        steps_r = np.arange(len(ranks))
        ax4.plot(steps_r, ranks, color="#1f77b4", linewidth=1.5, label="Chosen rank")
        ax4.axhline(0, color="#2ca02c", linestyle="--", linewidth=1.2, label="Rank 0 (Best)")
        ax4.set_title("Chosen move rank", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Step", fontsize=9)
        ax4.set_ylabel("Rank", fontsize=9)
        _style_axis(ax4)
        ax4.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    elif len(deltas) > 0:
        steps_d = np.arange(len(deltas))
        ax4.bar(steps_d, deltas, color="#2ca02c", alpha=0.85)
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
    """Plot mean fitness curves over steps with standard deviation bands."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)

    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        if (
            traj.step_history
            and len(traj.step_history) > 0
            and getattr(traj.step_history[0], "current_fitness", None) is not None
            and traj.step_history[0].current_fitness.ndim > 0
        ):
            step_means = np.array([rec.current_fitness.mean().item() for rec in traj.step_history])
            step_stds = np.array([rec.current_fitness.std().item() for rec in traj.step_history])
            steps = np.arange(len(step_means))
            ax.plot(steps, step_means, label=name, color=color, linewidth=2.0, linestyle="-")
            ax.fill_between(
                steps,
                step_means - step_stds,
                step_means + step_stds,
                color=color,
                alpha=0.15,
                edgecolor="none",
            )
        else:
            steps = np.arange(len(traj.mean_fitness_history))
            ax.plot(
                steps,
                traj.mean_fitness_history,
                label=name,
                color=color,
                linewidth=2.0,
                linestyle="-",
            )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Mean fitness (±1 std)", fontsize=10)
    _style_axis(ax)
    ax.legend(frameon=True, fontsize=9, loc="lower right", facecolor="white", framealpha=0.9)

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
    """Plot best and mean fitness curves over search steps."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    has_diversity = show_diversity and any(
        bool(traj.diversity_history) for traj in trajectories.values()
    )
    n_plots = 3 if has_diversity else 2

    fig, axes = plt.subplots(n_plots, 1, figsize=(9, 3.2 * n_plots), dpi=150, sharex=True)
    if n_plots == 1:
        axes = [axes]

    ax_best = axes[0]
    ax_mean = axes[1]
    ax_div = axes[2] if has_diversity else None

    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]

        # 1. Best fitness curve
        if traj.best_fitness_history:
            steps_b = np.arange(len(traj.best_fitness_history))
            ax_best.plot(
                steps_b,
                traj.best_fitness_history,
                label=name,
                color=color,
                linewidth=2.0,
                linestyle="-",
            )

        # 2. Mean fitness curve
        if traj.mean_fitness_history:
            steps_m = np.arange(len(traj.mean_fitness_history))
            ax_mean.plot(
                steps_m,
                traj.mean_fitness_history,
                label=name,
                color=color,
                linewidth=1.8,
                linestyle="-",
            )

        # 3. Diversity curve (if present)
        if ax_div is not None and traj.diversity_history:
            steps_d = np.arange(len(traj.diversity_history))
            ax_div.plot(
                steps_d,
                traj.diversity_history,
                label=name,
                color=color,
                linewidth=1.8,
                linestyle="-",
            )

    ax_best.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax_best.set_ylabel("Best fitness", fontsize=10)
    _style_axis(ax_best)
    ax_best.legend(frameon=True, fontsize=8, loc="lower right", facecolor="white")

    ax_mean.set_ylabel("Mean fitness", fontsize=10)
    _style_axis(ax_mean)
    ax_mean.legend(frameon=True, fontsize=8, loc="lower right", facecolor="white")

    if ax_div is not None:
        ax_div.set_ylabel("Diversity", fontsize=10)
        _style_axis(ax_div)
        ax_div.legend(frameon=True, fontsize=8, loc="upper right", facecolor="white")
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
    data = [traj.best_fitness.detach().cpu().numpy() for traj in trajectories.values()]

    bplot = ax.boxplot(
        data,
        tick_labels=names,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.5),
    )

    for patch, color in zip(bplot["boxes"], PALETTE[: len(data)], strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    # Jittered scatter overlay to show individual restarts
    rng = np.random.default_rng(42)
    for idx, d in enumerate(data, 1):
        jitter = rng.normal(idx, 0.03, size=len(d))
        ax.scatter(jitter, d, alpha=0.45, color="#333333", s=14, zorder=3)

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
    title: str = "Population diversity over steps",
) -> Path:
    """Plot mean pairwise Hamming distance over steps."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    traj_dict: dict[str, Trajectory] = (
        {"Population": trajectories} if isinstance(trajectories, Trajectory) else trajectories
    )

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)

    has_data = False
    for i, (name, traj) in enumerate(traj_dict.items()):
        if traj.diversity_history:
            has_data = True
            color = PALETTE[i % len(PALETTE)]
            steps = np.arange(len(traj.diversity_history))
            ax.plot(steps, traj.diversity_history, label=name, color=color, linewidth=2.0)

    if not has_data:
        ax.text(0.5, 0.5, "No diversity data available", ha="center", va="center")
        ax.axis("off")
    else:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Step", fontsize=10)
        ax.set_ylabel("Mean Hamming distance", fontsize=10)
        _style_axis(ax)
        ax.legend(frameon=True, fontsize=9, loc="upper right", facecolor="white")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_agent_trajectories(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Multi-agent fitness trajectories",
) -> Path:
    """Plot individual agent fitness and group best fitness over steps."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)

    b = trajectory.batch_size
    m = n_agents if n_agents is not None else min(b, 10)
    m = max(m, 1)

    steps_count = len(trajectory.step_history)
    if steps_count > 0:
        steps = np.arange(steps_count + 1)
        agent_curves: list[list[float]] = []
        for i in range(m):
            init_val = float(trajectory.initial_fitness[i].item())
            curve = [init_val]
            for rec in trajectory.step_history:
                curve.append(float(rec.current_fitness[i].item()))
            agent_curves.append(curve)

        for i, curve in enumerate(agent_curves):
            color = PALETTE[i % len(PALETTE)]
            ax.plot(steps, curve, label=f"Agent {i + 1}", color=color, alpha=0.55, linewidth=1.3)

        fit_matrix = np.array(agent_curves)
        group_best = np.maximum.accumulate(np.max(fit_matrix, axis=0))
        group_mean = np.mean(fit_matrix, axis=0)

        ax.plot(steps, group_best, label="Group best", color="gold", linewidth=2.4, linestyle="--")
        ax.plot(
            steps, group_mean, label="Group mean", color="#444444", linewidth=1.5, linestyle=":"
        )
    else:
        ax.text(0.5, 0.5, "No step history available", ha="center", va="center")
        ax.axis("off")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Fitness", fontsize=10)
    _style_axis(ax)
    if steps_count > 0:
        ax.legend(
            frameon=True, fontsize=8, loc="lower right", ncol=min(m + 2, 4), facecolor="white"
        )

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_dispersion_heatmap(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Pairwise distance between agents",
) -> Path:
    """Plot pairwise Hamming distance heatmaps at start and end."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    b = trajectory.batch_size
    m = n_agents if n_agents is not None else min(b, 16)
    m = max(m, 2)

    init_states = trajectory.initial_states[:m].float().cpu().numpy()
    final_states = trajectory.final_states[:m].float().cpu().numpy()

    dist_init = np.zeros((m, m), dtype=np.float32)
    dist_final = np.zeros((m, m), dtype=np.float32)

    for i in range(m):
        for j in range(m):
            dist_init[i, j] = float(np.mean(np.abs(init_states[i] - init_states[j])))
            dist_final[i, j] = float(np.mean(np.abs(final_states[i] - final_states[j])))

    triu_init = dist_init[np.triu_indices(m, 1)]
    mean_init = float(triu_init.mean()) if len(triu_init) > 0 else 0.0
    im1 = axes[0].imshow(dist_init, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"Initial (mean: {mean_init:.3f})", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Agent", fontsize=9)
    axes[0].set_ylabel("Agent", fontsize=9)
    axes[0].set_xticks(range(m))
    axes[0].set_yticks(range(m))
    axes[0].set_xticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
    axes[0].set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04, label="Hamming dist / N")

    triu_final = dist_final[np.triu_indices(m, 1)]
    mean_fin = float(triu_final.mean()) if len(triu_final) > 0 else 0.0
    im2 = axes[1].imshow(dist_final, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Final (mean: {mean_fin:.3f})", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Agent", fontsize=9)
    axes[1].set_ylabel("Agent", fontsize=9)
    axes[1].set_xticks(range(m))
    axes[1].set_yticks(range(m))
    axes[1].set_xticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
    axes[1].set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04, label="Hamming dist / N")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multiagent_dashboard(
    trajectory: Trajectory,
    save_path: str | Path,
    n_agents: int | None = None,
    title: str = "Multi-agent summary",
) -> Path:
    """Plot a 4-panel summary of multi-agent search."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    b = trajectory.batch_size
    n = trajectory.dimension
    m = n_agents if n_agents is not None else min(b, 10)
    m = max(m, 1)

    steps_count = len(trajectory.step_history)
    # Panel 1: Agent curves + group best
    if steps_count > 0:
        steps = np.arange(steps_count + 1)
        agent_curves: list[list[float]] = []
        for i in range(m):
            init_val = float(trajectory.initial_fitness[i].item())
            curve = [init_val]
            for rec in trajectory.step_history:
                curve.append(float(rec.current_fitness[i].item()))
            agent_curves.append(curve)

        for i, curve in enumerate(agent_curves):
            color = PALETTE[i % len(PALETTE)]
            ax1.plot(steps, curve, label=f"Agent {i + 1}", color=color, alpha=0.55, linewidth=1.3)

        fit_matrix = np.array(agent_curves)
        group_best = np.maximum.accumulate(np.max(fit_matrix, axis=0))
        ax1.plot(steps, group_best, label="Group best", color="gold", linewidth=2.4, linestyle="--")
        ax1.set_title("Agent trajectories", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Step", fontsize=9)
        ax1.set_ylabel("Fitness", fontsize=9)
        _style_axis(ax1)
        ax1.legend(
            frameon=True, fontsize=8, loc="lower right", ncol=min(m + 1, 4), facecolor="white"
        )
    else:
        ax1.text(0.5, 0.5, "No steps recorded", ha="center", va="center")
        ax1.axis("off")

    # Panel 2: Diversity over steps
    if trajectory.diversity_history:
        steps_div = np.arange(len(trajectory.diversity_history))
        ax2.plot(steps_div, trajectory.diversity_history, color="#00bcd4", linewidth=2.0)
        ax2.set_title("Diversity over steps", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Step", fontsize=9)
        ax2.set_ylabel("Mean Hamming distance", fontsize=9)
        _style_axis(ax2)
    else:
        ax2.text(0.5, 0.5, "No diversity history", ha="center", va="center")
        ax2.axis("off")

    # Panel 3: Best fitness per agent
    bests_per_agent = [float(trajectory.best_fitness[i].item()) for i in range(m)]
    ax3.bar(
        range(1, m + 1),
        bests_per_agent,
        color=PALETTE[:m],
        alpha=0.85,
        edgecolor="#333333",
        linewidth=0.6,
    )
    overall_best = max(bests_per_agent)
    ax3.axhline(
        overall_best,
        color="gold",
        linestyle="--",
        linewidth=1.8,
        label=f"Team best ({overall_best:.4f})",
    )
    ax3.set_title("Best fitness by agent", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Agent", fontsize=9)
    ax3.set_ylabel("Best fitness", fontsize=9)
    ax3.set_xticks(range(1, m + 1))
    ax3.set_xticklabels([f"Agent {i}" for i in range(1, m + 1)], fontsize=8)
    _style_axis(ax3, grid_axis="y")
    ax3.legend(frameon=True, fontsize=8, loc="lower right", facecolor="white")

    # Panel 4: Final distance heatmap
    if m >= 2:
        final_states = trajectory.final_states[:m].float().cpu().numpy()
        dist_final = np.zeros((m, m), dtype=np.float32)
        for i in range(m):
            for j in range(m):
                dist_final[i, j] = float(np.mean(np.abs(final_states[i] - final_states[j])))
        im4 = ax4.imshow(dist_final, cmap="magma", vmin=0.0, vmax=1.0)
        ax4.set_title(f"Final pairwise distance (N={n})", fontsize=11, fontweight="bold")
        ax4.set_xticks(range(m))
        ax4.set_yticks(range(m))
        ax4.set_xticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
        ax4.set_yticklabels([f"A{i + 1}" for i in range(m)], fontsize=8)
        fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04, label="Hamming dist / N")
    else:
        ax4.text(0.5, 0.5, "Single agent (no distance matrix)", ha="center", va="center")
        ax4.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_training_convergence(
    history: list[GenerationRecord],
    save_path: str | Path,
    title: str = "Training progress",
) -> Path:
    """Plot training fitness, improvement delta, and CMA-ES step size (sigma)."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    gens = np.array([rec.generation for rec in history])
    best_fits = np.array([rec.best_fitness for rec in history])
    gen_bests = np.array([rec.gen_best_fitness for rec in history])
    mean_fits = np.array([rec.gen_mean_fitness for rec in history])
    std_fits = np.array([rec.gen_std_fitness for rec in history])
    sigmas = np.array([rec.sigma for rec in history])

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.5, 8.0), dpi=150, sharex=True)

    # 1. Fitness curves with std band
    ax1.plot(gens, best_fits, label="Best overall", color="#1f77b4", linewidth=2.2, linestyle="-")
    ax1.plot(gens, gen_bests, label="Gen best", color="#2ca02c", linestyle="-", linewidth=1.6)
    ax1.plot(gens, mean_fits, label="Gen mean", color="#ff7f0e", linestyle="-", linewidth=1.6)
    ax1.fill_between(
        gens,
        mean_fits - std_fits,
        mean_fits + std_fits,
        color="#ff7f0e",
        alpha=0.15,
        edgecolor="none",
        label="Gen mean ± 1 std",
    )
    ax1.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax1.set_ylabel("Fitness", fontsize=10)
    _style_axis(ax1)
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    # 2. Best fitness improvements
    deltas = np.diff(best_fits, prepend=best_fits[0])
    bar_colors = ["#2ca02c" if d > 1e-6 else "#999999" for d in deltas]
    ax2.bar(gens, deltas, color=bar_colors, width=0.6, alpha=0.85)
    ax2.set_title("Best fitness improvement", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Δ Best fitness", fontsize=10)
    _style_axis(ax2, grid_axis="y")

    # 3. Step size (sigma)
    ax3.plot(gens, sigmas, label="Sigma", color="#9467bd", linewidth=1.8)
    ax3.set_xlabel("Generation", fontsize=10)
    ax3.set_ylabel("Step size (sigma)", fontsize=10)
    _style_axis(ax3)
    ax3.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_multi_training_convergence(
    histories: dict[str, list[GenerationRecord]],
    save_path: str | Path,
    title: str = "Training comparison",
) -> Path:
    """Compare training curves across multiple models."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), dpi=150, sharex=True)

    for i, (name, history) in enumerate(histories.items()):
        if not history:
            continue
        color = PALETTE[i % len(PALETTE)]
        gens = [rec.generation for rec in history]
        bests = [rec.best_fitness for rec in history]
        means = [rec.gen_mean_fitness for rec in history]

        ax1.plot(gens, bests, label=name, color=color, linewidth=2.0, linestyle="-")
        ax2.plot(gens, means, label=name, color=color, linestyle="-", linewidth=1.8)

    ax1.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax1.set_ylabel("Best fitness", fontsize=10)
    _style_axis(ax1)
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    ax2.set_title("Generation mean fitness", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Generation", fontsize=10)
    ax2.set_ylabel("Mean fitness", fontsize=10)
    _style_axis(ax2)
    ax2.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_neural_feature_importance(
    strategy: NeuralLocalSearchStrategy,
    save_path: str | Path,
    title: str = "Feature weights",
) -> Path:
    """Plot policy feature weights or average first-layer weights."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    feat_names = strategy.feature_config.feature_names

    if isinstance(strategy.policy, LinearScorer):
        weights_dict = strategy.policy.get_feature_weights(feat_names)
        names = list(weights_dict.keys())
        values = list(weights_dict.values())
    else:
        names = feat_names
        first_layer = list(strategy.policy.parameters())[0]
        values = first_layer.abs().mean(dim=0).detach().cpu().numpy().tolist()

    fig, ax = plt.subplots(figsize=(8.5, max(4.0, 0.4 * len(names))), dpi=150)
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in values]
    bars = ax.barh(names, values, color=colors, alpha=0.85, edgecolor="#333333", linewidth=0.5)

    # Label values on bars
    ax.bar_label(bars, fmt="%+.3f", padding=4, fontsize=9)

    ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Weight", fontsize=10)
    ax.set_ylabel("Feature", fontsize=10)
    _style_axis(ax, grid_axis="x")

    # Add margin so text labels fit
    if values:
        max_abs = max(abs(min(values)), abs(max(values)), 0.1)
        ax.set_xlim(-max_abs * 1.3, max_abs * 1.3)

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
                label=f"{model} (Agnostic)",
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
                    label=f"{model} (Sharing)",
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
                    linestyle="-",
                    marker="x",
                    linewidth=1.8,
                    alpha=0.85,
                )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Number of agents (M)", fontsize=10)
    ax.set_ylabel("Mean best fitness", fontsize=10)
    _style_axis(ax)
    ax.legend(frameon=True, fontsize=9, loc="lower right", facecolor="white")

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

    if not agent_counts or not models:
        ax.text(0.5, 0.5, "No multi-agent sharing records available", ha="center", va="center")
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
        ax.bar(
            x + offset,
            gains,
            width,
            label=model,
            color=color,
            alpha=0.85,
            edgecolor="#333333",
            linewidth=0.5,
        )

    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Number of agents (M)", fontsize=10)
    ax.set_ylabel("Δ Best fitness (sharing - no sharing)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"M = {m}" for m in agent_counts])
    _style_axis(ax, grid_axis="y")
    ax.legend(frameon=True, fontsize=9, loc="upper left", facecolor="white")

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
        if (
            traj.step_history
            and len(traj.step_history) > 0
            and getattr(traj.step_history[0], "best_fitness", None) is not None
            and traj.step_history[0].best_fitness.ndim > 0
        ):
            b_means = np.array([rec.best_fitness.mean().item() for rec in traj.step_history])
            b_stds = np.array([rec.best_fitness.std().item() for rec in traj.step_history])
            steps = np.arange(len(b_means))
            ax1.plot(steps, b_means, label=name, color=color, linewidth=2.0, linestyle="-")
            ax1.fill_between(
                steps, b_means - b_stds, b_means + b_stds, color=color, alpha=0.12, edgecolor="none"
            )
        elif traj.best_fitness_history:
            steps = np.arange(len(traj.best_fitness_history))
            ax1.plot(
                steps,
                traj.best_fitness_history,
                label=name,
                color=color,
                linewidth=2.0,
                linestyle="-",
            )
    ax1.set_title("Best fitness so far (±1 std)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Step", fontsize=9)
    ax1.set_ylabel("Fitness", fontsize=9)
    _style_axis(ax1)
    ax1.legend(fontsize=8, loc="lower right", frameon=True, facecolor="white")

    # Panel 2: Mean fitness over steps
    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        if traj.mean_fitness_history:
            steps = np.arange(len(traj.mean_fitness_history))
            ax2.plot(
                steps,
                traj.mean_fitness_history,
                label=name,
                color=color,
                linewidth=1.8,
                linestyle="-",
            )
    ax2.set_title("Mean fitness over steps", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Step", fontsize=9)
    ax2.set_ylabel("Fitness", fontsize=9)
    _style_axis(ax2)
    ax2.legend(fontsize=8, loc="lower right", frameon=True, facecolor="white")

    # Panel 3: Final fitness boxplots
    names = list(trajectories.keys())
    data = [traj.best_fitness.detach().cpu().numpy() for traj in trajectories.values()]
    bplot = ax3.boxplot(
        data,
        tick_labels=names,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=5),
        medianprops=dict(color="black", linewidth=1.5),
    )
    for patch, color in zip(bplot["boxes"], PALETTE[: len(data)], strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    rng = np.random.default_rng(42)
    for idx, d in enumerate(data, 1):
        jitter = rng.normal(idx, 0.03, size=len(d))
        ax3.scatter(jitter, d, alpha=0.45, color="#333333", s=14, zorder=3)

    ax3.set_title("Final best fitness", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Fitness", fontsize=9)
    ax3.tick_params(axis="x", rotation=20, labelsize=8)
    _style_axis(ax3, grid_axis="y")

    # Panel 4: Diversity or evaluations
    any_diversity = False
    for i, (name, traj) in enumerate(trajectories.items()):
        color = PALETTE[i % len(PALETTE)]
        if traj.diversity_history:
            any_diversity = True
            steps = np.arange(len(traj.diversity_history))
            ax4.plot(
                steps, traj.diversity_history, label=name, color=color, linewidth=1.8, linestyle="-"
            )

    if any_diversity:
        ax4.set_title("Diversity over steps", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Step", fontsize=9)
        ax4.set_ylabel("Mean Hamming distance", fontsize=9)
        _style_axis(ax4)
        ax4.legend(fontsize=8, loc="upper right", frameon=True, facecolor="white")
    else:
        evals = [traj.total_evaluations for traj in trajectories.values()]
        ax4.barh(
            names,
            evals,
            color=PALETTE[: len(names)],
            alpha=0.85,
            edgecolor="#333333",
            linewidth=0.5,
        )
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
    category: str  # "benchmark", "training", "explore"
    default_filename: str
    render_fn: Callable[..., Path]


PLOT_REGISTRY: dict[str, PlotDefinition] = {
    # Benchmark plots
    "dashboard": PlotDefinition(
        name="dashboard",
        tags=["benchmark", "summary", "default"],
        description="4-panel summary (convergence, mean fitness, boxplots, diversity)",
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
    "diversity": PlotDefinition(
        name="diversity",
        tags=["benchmark", "multiagent"],
        description="Mean pairwise Hamming distance over steps",
        category="benchmark",
        default_filename="diversity_dynamics.png",
        render_fn=plot_multiagent_diversity,
    ),
    "multiagent_trajectories": PlotDefinition(
        name="multiagent_trajectories",
        tags=["multiagent", "explore", "dynamics"],
        description="Individual agent fitness curves and group best",
        category="multiagent",
        default_filename="multiagent_trajectories.png",
        render_fn=plot_multiagent_agent_trajectories,
    ),
    "multiagent_dispersion": PlotDefinition(
        name="multiagent_dispersion",
        tags=["multiagent", "explore", "heatmap"],
        description="Initial and final pairwise distance heatmaps",
        category="multiagent",
        default_filename="multiagent_dispersion.png",
        render_fn=plot_multiagent_dispersion_heatmap,
    ),
    "multiagent_dashboard": PlotDefinition(
        name="multiagent_dashboard",
        tags=["multiagent", "summary", "default"],
        description="4-panel summary of multi-agent search",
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
        tags=["training", "default"],
        description="CMA-ES training progress (fitness, sigma, improvements)",
        category="training",
        default_filename="training_convergence.png",
        render_fn=plot_training_convergence,
    ),
    "feature_importance": PlotDefinition(
        name="feature_importance",
        tags=["training", "model"],
        description="Feature weights of the neural policy",
        category="training",
        default_filename="feature_importance.png",
        render_fn=plot_neural_feature_importance,
    ),
    # Exploration plots
    "exploration_dashboard": PlotDefinition(
        name="exploration_dashboard",
        tags=["explore", "summary", "default"],
        description="4-panel exploration overview (fitness, trajectory, bits, ranks)",
        category="explore",
        default_filename="exploration_dashboard.png",
        render_fn=plot_exploration_dashboard,
    ),
    "fitness_evolution": PlotDefinition(
        name="fitness_evolution",
        tags=["explore", "dynamics"],
        description="Current and best fitness curves for a single run",
        category="explore",
        default_filename="fitness_evolution.png",
        render_fn=plot_fitness_evolution,
    ),
    "bitstring_evolution": PlotDefinition(
        name="bitstring_evolution",
        tags=["explore", "diagnostics"],
        description="Bit values and flipped bits over steps",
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

PLOT_GROUPS: dict[str, list[str]] = {
    "default_benchmark": ["dashboard", "boxplots", "convergence", "step_trajectories"],
    "default_multiagent": [
        "multiagent_dashboard",
        "diversity",
        "multiagent_trajectories",
        "multiagent_dispersion",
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
    "all_benchmark": ["dashboard", "boxplots", "convergence", "step_trajectories", "diversity"],
    "all_multiagent": [
        "multiagent_dashboard",
        "diversity",
        "multiagent_trajectories",
        "multiagent_dispersion",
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

    Args:
        specs: String, list of tokens, or None.
        context: Context of the caller ('benchmark', 'training', or 'explore').

    Returns:
        List of canonical plot names in deterministic order.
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

        # Group expansion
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
            # Match by tag or substring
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
