"""Shared CLI helpers for strategy training, plotting, and Rich output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from neurols.analysis.plotting import (
    MULTIAGENT_ONLY_PLOTS,
    PLOT_GROUPS,
    plot_action_ranks,
    plot_benchmark_dashboard,
    plot_bitstring_evolution,
    plot_convergence_curves,
    plot_exploration_dashboard,
    plot_final_fitness_boxplots,
    plot_fitness_evolution,
    plot_move_deltas,
    plot_multi_training_convergence,
    plot_multiagent_agent_trajectories,
    plot_multiagent_consensus,
    plot_multiagent_dashboard,
    plot_multiagent_dispersion_heatmap,
    plot_multiagent_diversity,
    plot_multiagent_trajectory_2d,
    plot_search_trajectory_2d,
    plot_step_trajectories,
    plot_training_convergence,
    resolve_plot_names,
)
from neurols.core.device import format_device_message, resolve_device
from neurols.core.group import GroupConfig
from neurols.core.problem import BatchedProblem
from neurols.core.trajectory import Trajectory
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.training.base import GenerationRecord, TrainResult
from neurols.training.cma_es import CMAESOptimizer
from neurols.types import DeviceType, StoppingCriteria


def print_device_status(console: Console, device: DeviceType | None = None) -> None:
    """Print a concise Rich status line showing the active computation device."""
    resolved = resolve_device(device)
    msg = format_device_message(resolved)
    style = "bold green" if resolved.type in ("cuda", "mps") else "yellow"
    console.print(f"[{style}]⚙ {msg}[/{style}]")


def build_stopping_criteria(
    steps: int | None,
    budget: int | None,
    max_time: float | None,
    default_steps: int = 100,
) -> StoppingCriteria:
    """Build StoppingCriteria with a fallback step limit when none are provided."""
    if steps is None and budget is None and max_time is None:
        return StoppingCriteria(max_steps=default_steps)
    return StoppingCriteria(
        max_steps=steps,
        max_evaluations=budget,
        max_time_seconds=max_time,
    )


def format_criteria_summary(steps: int | None, budget: int | None, max_time: float | None) -> str:
    """Format active stopping criteria for Rich panel banners."""
    parts: list[str] = []
    if steps is not None:
        parts.append(f"Steps: [yellow]{steps}[/yellow]")
    if budget is not None:
        parts.append(f"Budget: [yellow]{budget:,}[/yellow]")
    if max_time is not None:
        parts.append(f"Max Time: [yellow]{max_time}s[/yellow]")
    return " | ".join(parts) if parts else "Steps: [yellow]100[/yellow]"


def run_cma_training(
    console: Console,
    strategy: NeuralLocalSearchStrategy,
    problem: BatchedProblem,
    group_config: GroupConfig,
    generations: int,
    popsize: int,
    eval_restarts: int,
    eval_steps: int,
    sigma0: float,
    seed: int,
    label: str | None = None,
    record_table: bool = False,
    device: DeviceType | None = None,
) -> tuple[TrainResult, Table | None]:
    """Run CMA-ES training with a Rich progress bar and optional generation table."""
    optimizer = CMAESOptimizer(
        strategy=strategy,
        problem=problem,
        eval_restarts=eval_restarts,
        eval_steps=eval_steps,
        population_size=popsize,
        sigma0=sigma0,
        group_config=group_config,
        seed=seed,
        device=device,
    )

    table: Table | None = None
    if record_table:
        table = Table(title="CMA-ES Generation Progress", border_style="magenta")
        table.add_column("Gen", justify="center", style="bold yellow")
        table.add_column("Best Fitness", justify="right", style="bold green")
        table.add_column("Δ Best", justify="right", style="green")
        table.add_column("Gen Best", justify="right", style="cyan")
        table.add_column("Gen Mean ± Std", justify="right", style="white")
        table.add_column("Sigma", justify="right", style="magenta")
        table.add_column("Evals", justify="right", style="dim")
        table.add_column("Time", justify="right", style="dim")

    desc_prefix = label or strategy.name
    prev_best = optimizer.initial_fitness

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[magenta]Training {desc_prefix}...", total=generations)

        def callback(rec: GenerationRecord) -> None:
            nonlocal prev_best
            delta_best = rec.best_fitness - prev_best
            prev_best = rec.best_fitness

            progress.update(
                task,
                advance=1,
                description=(
                    f"[magenta]{desc_prefix} | Gen {rec.generation + 1}/{generations} "
                    f"| Best: [bold green]{rec.best_fitness:.4f}[/bold green] "
                    f"| σ={rec.sigma:.3f}"
                ),
            )
            if table is not None:
                delta_str = (
                    f"[bold green]+{delta_best:.4f}[/bold green]"
                    if delta_best > 1e-6
                    else "[dim]—[/dim]"
                )
                evals_val = rec.metadata.get("total_evaluations", (rec.generation + 1) * popsize)
                table.add_row(
                    str(rec.generation + 1),
                    f"{rec.best_fitness:.4f}",
                    delta_str,
                    f"{rec.gen_best_fitness:.4f}",
                    f"{rec.gen_mean_fitness:.4f} ± {rec.gen_std_fitness:.3f}",
                    f"{rec.sigma:.3f}",
                    f"{evals_val:,}",
                    f"{rec.elapsed_time:.2f}s",
                )

        result = optimizer.train(n_generations=generations, callback=callback)

    return result, table


def save_multiagent_plots(
    trajectory: Trajectory,
    output_dir: Path,
    n_agents: int,
    title_prefix: str,
    selected: set[str] | None = None,
    reduction: str = "pca",
) -> list[str]:
    """Save instructive multi-agent trajectory diagnostics plots (skipped when M <= 1)."""
    if n_agents <= 1:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    targets = selected if selected is not None else set(PLOT_GROUPS["default_multiagent"])
    generated: list[str] = []

    if "multiagent_dashboard" in targets:
        plot_multiagent_dashboard(
            trajectory,
            output_dir / "multiagent_dashboard.png",
            n_agents=n_agents,
            title=f"{title_prefix} - Multi-agent summary (M={n_agents})",
        )
        generated.append("multiagent_dashboard")

    if "multiagent_trajectory_2d" in targets:
        plot_multiagent_trajectory_2d(
            trajectory,
            output_dir / "multiagent_trajectory_2d.png",
            n_agents=n_agents,
            method=reduction,
            title=f"{title_prefix} - Joint 2D trajectory (M={n_agents})",
        )
        generated.append("multiagent_trajectory_2d")

    if "multiagent_consensus" in targets:
        plot_multiagent_consensus(
            trajectory,
            output_dir / "multiagent_consensus.png",
            n_agents=n_agents,
            title=f"{title_prefix} - Team bit consensus (M={n_agents})",
        )
        generated.append("multiagent_consensus")

    if "multiagent_trajectories" in targets:
        plot_multiagent_agent_trajectories(
            trajectory,
            output_dir / "multiagent_trajectories.png",
            n_agents=n_agents,
            title=f"{title_prefix} - Agent trajectories (M={n_agents})",
        )
        generated.append("multiagent_trajectories")

    if "multiagent_dispersion" in targets:
        plot_multiagent_dispersion_heatmap(
            trajectory,
            output_dir / "multiagent_dispersion.png",
            n_agents=n_agents,
            title=f"{title_prefix} - Pairwise distances (M={n_agents})",
        )
        generated.append("multiagent_dispersion")

    if "diversity" in targets:
        plot_multiagent_diversity(
            trajectory,
            output_dir / "diversity_dynamics.png",
            title=f"{title_prefix} - Group diversity (M={n_agents})",
        )
        generated.append("diversity")

    return generated


def save_exploration_plots(
    trajectory: Trajectory,
    output_dir: Path,
    title_prefix: str,
    n_agents: int = 1,
    reduction: str = "pca",
    plots_spec: str | None = None,
) -> list[str]:
    """Generate and save selected exploration plots for a traced trajectory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = resolve_plot_names(plots_spec, context="explore")

    # Never emit multi-agent plots when M == 1
    if n_agents <= 1:
        selected = [p for p in selected if p not in MULTIAGENT_ONLY_PLOTS]

    generated: list[str] = []
    best_agent_idx = (
        int(trajectory.best_fitness[:n_agents].argmax().item()) if n_agents > 1 else 0
    )

    if "exploration_dashboard" in selected:
        plot_exploration_dashboard(
            trajectory,
            output_dir / "exploration_dashboard.png",
            agent_idx=best_agent_idx,
            method=reduction,
            n_agents=n_agents,
            title=(
                f"{title_prefix} - Multi-agent exploration (M={n_agents})"
                if n_agents > 1
                else f"{title_prefix} - Exploration summary"
            ),
        )
        generated.append("exploration_dashboard")

    if "trajectory_2d" in selected:
        if n_agents > 1:
            plot_multiagent_trajectory_2d(
                trajectory,
                output_dir / "search_trajectory_2d.png",
                n_agents=n_agents,
                method=reduction,
                title=f"{title_prefix} - Joint 2D trajectory (M={n_agents})",
            )
        else:
            states = trajectory.get_states_matrix(agent_idx=0)
            curr_fit, _ = trajectory.get_agent_fitness_history(agent_idx=0)
            plot_search_trajectory_2d(
                states,
                curr_fit,
                output_dir / "search_trajectory_2d.png",
                method=reduction,
                title=f"{title_prefix} - 2D trajectory",
            )
        generated.append("trajectory_2d")

    if "bitstring_evolution" in selected:
        states = trajectory.get_states_matrix(agent_idx=best_agent_idx)
        moves = trajectory.get_chosen_moves(agent_idx=best_agent_idx)
        bit_title = (
            f"{title_prefix} - Bitstring (Best agent A{best_agent_idx + 1})"
            if n_agents > 1
            else f"{title_prefix} - Bitstring evolution"
        )
        plot_bitstring_evolution(
            states,
            moves,
            output_dir / "bitstring_evolution.png",
            title=bit_title,
        )
        generated.append("bitstring_evolution")

    if "action_ranks" in selected:
        if n_agents > 1:
            ranks_arr = np.stack(
                [trajectory.get_action_ranks(i) for i in range(n_agents)], axis=0
            )
            rank_title = f"{title_prefix} - Team move ranks (M={n_agents})"
        else:
            ranks_arr = trajectory.get_action_ranks(agent_idx=0)
            rank_title = f"{title_prefix} - Move ranks"
        plot_action_ranks(
            ranks_arr,
            output_dir / "action_ranks.png",
            title=rank_title,
        )
        generated.append("action_ranks")

    if "fitness_evolution" in selected:
        plot_fitness_evolution(
            trajectory,
            output_dir / "fitness_evolution.png",
            n_agents=n_agents,
            title=(
                f"{title_prefix} - Team fitness (M={n_agents})"
                if n_agents > 1
                else f"{title_prefix} - Fitness evolution"
            ),
        )
        generated.append("fitness_evolution")

    if "move_deltas" in selected:
        if n_agents > 1:
            deltas_arr = np.stack(
                [trajectory.get_chosen_deltas(i) for i in range(n_agents)], axis=0
            )
            delta_title = f"{title_prefix} - Team step deltas (M={n_agents})"
        else:
            deltas_arr = trajectory.get_chosen_deltas(agent_idx=0)
            delta_title = f"{title_prefix} - Step deltas"
        plot_move_deltas(
            deltas_arr,
            output_dir / "move_deltas.png",
            title=delta_title,
        )
        generated.append("move_deltas")

    if n_agents > 1:
        if plots_spec is None:
            ma_targets = {"multiagent_dashboard", "multiagent_consensus", "multiagent_dispersion", "diversity"}
        else:
            ma_targets = set(selected) & MULTIAGENT_ONLY_PLOTS
        ma_gen = save_multiagent_plots(
            trajectory,
            output_dir,
            n_agents=n_agents,
            title_prefix=title_prefix,
            selected=ma_targets,
            reduction=reduction,
        )
        for g in ma_gen:
            if g not in generated:
                generated.append(g)

    return generated


def save_benchmark_plots(
    trajectories: dict[str, Trajectory],
    summary_table: list[dict[str, Any]],
    output_dir: Path,
    n: int,
    k: int,
    n_agents: int,
    plots_spec: str | None = None,
    training_histories: dict[str, list[GenerationRecord]] | None = None,
) -> list[str]:
    """Generate and save selected benchmark comparison plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = resolve_plot_names(plots_spec, context="benchmark")

    has_multiagent = n_agents > 1 or any(t.get_n_agents() > 1 for t in trajectories.values())
    if not has_multiagent:
        selected = [p for p in selected if p not in MULTIAGENT_ONLY_PLOTS]

    generated: list[str] = []

    if "convergence" in selected:
        plot_convergence_curves(
            trajectories,
            output_dir / "convergence_comparison.png",
            title=f"Convergence - NK(N={n}, K={k})",
        )
        generated.append("convergence")

    if "step_trajectories" in selected:
        plot_step_trajectories(
            trajectories,
            output_dir / "step_trajectories.png",
            title=f"Step trajectories - NK(N={n}, K={k})",
        )
        generated.append("step_trajectories")

    if "boxplots" in selected:
        plot_final_fitness_boxplots(
            trajectories,
            output_dir / "boxplot_comparison.png",
            title=f"Fitness distribution - NK(N={n}, K={k})",
        )
        generated.append("boxplots")

    if "dashboard" in selected:
        plot_benchmark_dashboard(
            trajectories,
            output_dir / "benchmark_dashboard.png",
            title=f"Benchmark summary - NK(N={n}, K={k})",
        )
        generated.append("dashboard")

    if has_multiagent and ("diversity" in selected or plots_spec is None):
        plot_multiagent_diversity(
            trajectories,
            output_dir / "diversity_dynamics.png",
            title=f"Group diversity - NK(N={n}, K={k}, M={n_agents})",
        )
        if "diversity" not in generated:
            generated.append("diversity")

    if has_multiagent and summary_table and ("multiagent_dashboard" in selected or plots_spec is None):
        best_strat_name = summary_table[0]["strategy"]
        best_traj = trajectories.get(best_strat_name)
        if best_traj is not None:
            plot_multiagent_dashboard(
                best_traj,
                output_dir / "multiagent_dashboard.png",
                n_agents=n_agents,
                title=f"{best_strat_name} - Multi-agent summary",
            )
            if "multiagent_dashboard" not in generated:
                generated.append("multiagent_dashboard")

    if training_histories and ("training" in selected or plots_spec is None):
        hc_baseline = next(
            (
                row["mean_best_fitness"]
                for row in summary_table
                if "HillClimber" in row.get("strategy", "")
            ),
            None,
        )
        if len(training_histories) == 1:
            model_key, hist = next(iter(training_histories.items()))
            plot_training_convergence(
                hist,
                output_dir / "training_convergence.png",
                title=f"CMA-ES training - {model_key}",
                baseline_fitness=hc_baseline,
            )
        else:
            plot_multi_training_convergence(
                training_histories,
                output_dir / "training_convergence.png",
                title=f"CMA-ES training comparison - NK(N={n}, K={k})",
                baseline_fitness=hc_baseline,
            )
        if "training" not in generated:
            generated.append("training")

    return generated
