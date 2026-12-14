"""Command Line Interface for NeuroLS using Typer and Rich.

Commands:
- run: Execute a single classical, neural, or saved checkpoint strategy
- train: Evolve neural policies with CMA-ES and save reproducible checkpoints
- benchmark: Compare classical baselines, neural architectures, or multi-agent sweeps
- explore: In-depth trajectory and behavioral diagnostics for a strategy
- models: List, inspect, and delete saved model checkpoints
- features: Browse available neural feature channels, group keywords, and architectures
- interpret: Inspect feature contributions, sensitivity curves, or launch the web dashboard
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from neurols.analysis.experiment import ExperimentLogger
from neurols.analysis.interpretability import (
    ModelInspector,
    RealNKSession,
    compute_feature_sensitivities,
)
from neurols.analysis.multi_agent_study import (
    ModelSpec,
    MultiAgentStudy,
    get_study_suite,
)
from neurols.analysis.plotting import (
    plot_exploration_dashboard,
    plot_fitness_vs_agents,
    plot_neural_feature_importance,
    plot_sharing_gain_bars,
    plot_training_convergence,
)
from neurols.cli.args import (
    CheckpointDirOption,
    DeviceOption,
    EvalRestartsOption,
    EvalStepsOption,
    FeaturesOption,
    HiddenLayersOption,
    KOption,
    ModelOption,
    ModelsOption,
    NbAgentsOption,
    NbBudgetOption,
    NbGenerationsOption,
    NbIterationsOption,
    NbRestartsOption,
    NbTimeOption,
    NOption,
    OutputDirOption,
    PlotOption,
    PlotsOption,
    PolicyTypeOption,
    PopulationSizeOption,
    SeedOption,
    SharedInfoOption,
    Sigma0Option,
    StrategiesOption,
    StrategyOption,
    TopologyOption,
    TrainingOption,
)
from neurols.cli.helpers import (
    build_stopping_criteria,
    format_criteria_summary,
    print_device_status,
    run_cma_training,
    save_benchmark_plots,
    save_exploration_plots,
    save_multiagent_plots,
)
from neurols.core.device import format_device, resolve_device
from neurols.core.group import GroupConfig
from neurols.core.runner import BatchedRunner
from neurols.problems.nk_landscape import MultiNKLandscape, NKLandscape
from neurols.strategies.neural import (
    FEATURE_GROUPS,
    FEATURE_REGISTRY,
    POLICY_REGISTRY,
    LinearScorer,
    NeuralLocalSearchStrategy,
)
from neurols.strategies.neural.features import is_constant_over_actions
from neurols.strategies.registry import (
    format_strategy_name,
    parse_hidden_layers,
    resolve_strategy,
)
from neurols.training.base import GenerationRecord
from neurols.training.registry import (
    DEFAULT_CHECKPOINT_ROOT,
    delete_saved_model,
    list_saved_models,
    load_model_checkpoint,
    save_model_checkpoint,
)

app = typer.Typer(
    name="neurols",
    help="NeuroLS: Unified Modular Local Search & Neuroevolution Framework",
    add_completion=True,
)
console = Console()


def _make_nk_problem(
    n: int,
    k: int,
    topology: str,
    seed: int,
    device: Any,
    n_instances: int = 1,
) -> NKLandscape | MultiNKLandscape:
    """Create a single NKLandscape or a MultiNKLandscape when n_instances > 1."""
    if n_instances > 1:
        return MultiNKLandscape(
            n_instances=n_instances,
            n=n,
            k=k,
            interaction_type=topology,
            base_seed=seed,
            device=device,
        )
    return NKLandscape(n=n, k=k, interaction_type=topology, seed=seed, device=device)


# ============================================================================
# COMMAND 1: RUN
# ============================================================================


@app.command()
def run(
    strategy: StrategyOption = "HillClimber",
    model: ModelOption = None,
    policy_type: PolicyTypeOption = "mlp",
    hidden_layers: HiddenLayersOption = "10,5",
    features: FeaturesOption = None,
    n: NOption = 32,
    k: KOption = 4,
    topology: TopologyOption = "random",
    steps: NbIterationsOption = None,
    budget: NbBudgetOption = None,
    max_time: NbTimeOption = None,
    restarts: NbRestartsOption = 10,
    agents: NbAgentsOption = 1,
    shared_info: SharedInfoOption = True,
    train: bool = typer.Option(
        False,
        "--train/--no-train",
        help="Train the neural strategy with CMA-ES before running rollout.",
    ),
    train_generations: int = typer.Option(
        15, "--train-generations", "-g", help="CMA-ES generations if training."
    ),
    train_popsize: int = typer.Option(
        10, "--train-popsize", "-p", help="CMA-ES population size if training."
    ),
    train_eval_steps: int = typer.Option(
        40, "--train-eval-steps", help="Rollout steps per training candidate."
    ),
    train_eval_restarts: int = typer.Option(
        6, "--train-eval-restarts", help="Restarts per training candidate."
    ),
    train_sigma0: float = typer.Option(
        0.5, "--train-sigma0", help="CMA-ES initial mutation step size."
    ),
    plot: PlotOption = False,
    output_dir: OutputDirOption = Path("experiments/run"),
    ckpt_dir: CheckpointDirOption = DEFAULT_CHECKPOINT_ROOT,
    device: DeviceOption = "auto",
    seed: SeedOption = 42,
) -> None:
    """Execute a local search rollout on an NK Landscape and display summary statistics."""
    resolved_device = resolve_device(device)
    strat_query = model if model else strategy
    hidden = parse_hidden_layers(hidden_layers) or (10, 5)
    crit_str = format_criteria_summary(steps, budget, max_time)
    train_label = f" | Train: [magenta]{train_generations} gens[/magenta]" if train else ""

    console.print(
        Panel.fit(
            f"[bold green]NeuroLS Local Search Rollout[/bold green]\n"
            f"Strategy: [cyan]{strat_query}[/cyan] | Landscape: [cyan]NK(N={n}, K={k}, {topology})[/cyan]\n"
            f"Restarts: [yellow]{restarts}[/yellow] | Agents: [magenta]{agents}[/magenta] (Sharing: {shared_info}){train_label}\n"
            f"Stopping: {crit_str} | Device: [cyan]{format_device(resolved_device)}[/cyan] | Seed: [dim]{seed}[/dim]",
            border_style="green",
        )
    )
    print_device_status(console, resolved_device)

    problem = NKLandscape(n=n, k=k, interaction_type=topology, seed=seed, device=resolved_device)
    group_cfg = GroupConfig(n_agents=agents, share_info=shared_info)

    try:
        strat_instance = resolve_strategy(
            strat_query,
            policy_type=policy_type,
            features=features,
            hidden_layers=hidden,
            n_agents=agents,
            max_steps=steps or 100,
            seed=seed,
            checkpoint_dir=ckpt_dir,
            device=resolved_device,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    strat_instance.name = format_strategy_name(strat_instance.name, agents)

    if train and isinstance(strat_instance, NeuralLocalSearchStrategy) and train_generations > 0:
        console.print(
            f"[bold magenta]Pre-training {strat_instance.name} using CMA-ES ({train_generations} gens)...[/bold magenta]"
        )
        train_problem = NKLandscape(
            n=n, k=k, interaction_type=topology, seed=seed + 1000, device=resolved_device
        )
        res, _ = run_cma_training(
            console=console,
            strategy=strat_instance,
            problem=train_problem,
            group_config=group_cfg,
            generations=train_generations,
            popsize=train_popsize,
            eval_restarts=train_eval_restarts,
            eval_steps=train_eval_steps,
            sigma0=train_sigma0,
            seed=seed,
            device=resolved_device,
        )
        console.print(
            f"[bold green]✓ Pre-training complete![/bold green] Best fitness: [bold cyan]{res.best_fitness:.4f}[/bold cyan]"
        )

    stopping_criteria = build_stopping_criteria(steps, budget, max_time)
    runner = BatchedRunner(
        problem=problem,
        strategy=strat_instance,
        stopping_criteria=stopping_criteria,
        group_config=group_cfg,
        record_history=True,
        record_states=plot,
        device=resolved_device,
    )

    with console.status("[bold cyan]Running trajectory rollouts..."):
        trajectory = runner.run(n_instances=1, n_restarts=restarts, seed=seed)

    summary = trajectory.get_summary()
    table = Table(title="Execution Summary", border_style="cyan")
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="cyan")
    table.add_row("Mean Best Fitness", f"{summary['mean_best_fitness']:.4f}")
    table.add_row("Std Best Fitness", f"{summary['std_best_fitness']:.4f}")
    table.add_row("Max Best Fitness", f"{summary['max_best_fitness']:.4f}")
    table.add_row("Min Best Fitness", f"{summary['min_best_fitness']:.4f}")
    table.add_row("Mean Steps Taken", f"{summary['mean_steps']:.1f}")
    table.add_row("Total Evaluations", f"{summary['total_evaluations']:,}")
    table.add_row("Elapsed Seconds", f"{summary['elapsed_seconds']:.3f}s")
    table.add_row("Termination Reason", summary["termination_reason"])
    console.print(table)

    if plot:
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_exploration_dashboard(
            trajectory,
            output_dir / "exploration_dashboard.png",
            n_agents=agents,
            title=f"{strat_instance.name} - Exploration summary",
        )
        save_multiagent_plots(
            trajectory, output_dir, n_agents=agents, title_prefix=strat_instance.name
        )
        console.print(
            f"[bold green]✓ Saved rollout plots to:[/bold green] [cyan]{output_dir}[/cyan]"
        )


# ============================================================================
# COMMAND 2: TRAIN
# ============================================================================


@app.command()
def train(
    policy_type: PolicyTypeOption = "mlp",
    hidden_layers: HiddenLayersOption = "10,5",
    features: FeaturesOption = None,
    n: NOption = 32,
    k: KOption = 4,
    topology: TopologyOption = "random",
    generations: NbGenerationsOption = 20,
    popsize: PopulationSizeOption = 10,
    eval_restarts: EvalRestartsOption = 8,
    eval_steps: EvalStepsOption = 40,
    sigma0: Sigma0Option = 0.5,
    agents: NbAgentsOption = 1,
    shared_info: SharedInfoOption = True,
    n_instances: int = typer.Option(
        1,
        "--n-instances",
        help="Number of NK Landscape instances to train on (>1 uses MultiNKLandscape).",
    ),
    exp_name: str = typer.Option(
        "default_experiment",
        "--exp-name",
        "--experiment",
        "-e",
        help="Experiment suite name in local registry.",
    ),
    model_name: str | None = typer.Option(
        None,
        "--model-name",
        help="Unique model name (defaults to auto-generated from architecture).",
    ),
    ckpt_dir: CheckpointDirOption = DEFAULT_CHECKPOINT_ROOT,
    plot: PlotOption = True,
    device: DeviceOption = "auto",
    seed: SeedOption = 42,
) -> None:
    """Train a Neural Local Search policy using CMA-ES and register a reproducible checkpoint."""
    resolved_device = resolve_device(device)
    hidden = parse_hidden_layers(hidden_layers) or (10, 5)
    feat_desc = f"Features: [yellow]{features}[/yellow]" if features else "Default Features"
    assigned_name = format_strategy_name(model_name or f"{policy_type}_N{n}_K{k}", agents)

    problem = _make_nk_problem(
        n=n, k=k, topology=topology, seed=seed, device=resolved_device, n_instances=n_instances
    )
    group_cfg = GroupConfig(n_agents=agents, share_info=shared_info)
    strategy = NeuralLocalSearchStrategy(
        policy_type=policy_type,  # type: ignore[arg-type]
        features=features,
        hidden_layers=hidden,
        n_agents=agents,
        max_steps=eval_steps,
        seed=seed,
        name=assigned_name,
        device=resolved_device,
    )

    # Evaluate HillClimber baseline on the exact same validation states & seed as CMAESOptimizer
    val_restarts = max(eval_restarts * 2, 16)
    val_seed = seed + 999999
    g_val = torch.Generator(device=resolved_device).manual_seed(val_seed)
    val_states = problem.sample_initial_states((n_instances * val_restarts * agents,), generator=g_val)
    hc_runner = BatchedRunner(
        problem=problem,
        strategy=resolve_strategy("HillClimber", device=resolved_device),
        max_steps=eval_steps,
        group_config=group_cfg,
        device=resolved_device,
    )
    hc_traj = hc_runner.run(
        n_instances=n_instances,
        n_restarts=val_restarts,
        initial_states=val_states.clone(),
        seed=val_seed,
    )
    hc_baseline = hc_traj.average_group_best_fitness

    console.print(
        Panel.fit(
            f"[bold magenta]CMA-ES Neuroevolution Training & Model Registration[/bold magenta]\n"
            f"Experiment: [cyan]{exp_name}[/cyan] | Model: [bold white]{assigned_name}[/bold white]\n"
            f"Policy: [cyan]{policy_type}[/cyan] ({strategy.policy.num_parameters} params) | {feat_desc}\n"
            f"Landscape: [green]NK(N={n}, K={k}, {topology})[/green] | Agents: [magenta]{agents}[/magenta] (Sharing: {shared_info}) | Device: [cyan]{format_device(resolved_device)}[/cyan]\n"
            f"Generations: [yellow]{generations}[/yellow] | Popsize: [yellow]{popsize}[/yellow] | Eval Restarts: [yellow]{eval_restarts}[/yellow] | Sigma0: [yellow]{sigma0}[/yellow]\n"
            f"Baseline HillClimber: [bold green]{hc_baseline:.4f}[/bold green]",
            border_style="magenta",
        )
    )
    print_device_status(console, resolved_device)

    result, table = run_cma_training(
        console=console,
        strategy=strategy,
        problem=problem,
        group_config=group_cfg,
        generations=generations,
        popsize=popsize,
        eval_restarts=eval_restarts,
        eval_steps=eval_steps,
        sigma0=sigma0,
        seed=seed,
        record_table=True,
        device=resolved_device,
    )

    if table is not None:
        console.print(table)

    init_fit = (
        float(result.history[0].metadata.get("initial_fitness", result.history[0].best_fitness))
        if result.history
        else result.best_fitness
    )
    net_gain = result.best_fitness - init_fit
    net_gain_pct = (100.0 * net_gain / abs(init_fit)) if abs(init_fit) > 1e-8 else 0.0
    gain_over_hc = result.best_fitness - hc_baseline
    hc_gain_pct = (100.0 * gain_over_hc / abs(hc_baseline)) if abs(hc_baseline) > 1e-8 else 0.0
    gain_color = "green" if gain_over_hc >= 0 else "red"

    best_gen = (
        int(max(range(len(result.history)), key=lambda idx: result.history[idx].best_fitness)) + 1
        if result.history
        else 0
    )
    n_improvements = (
        sum(
            1
            for idx, rec in enumerate(result.history)
            if rec.best_fitness > (init_fit if idx == 0 else result.history[idx - 1].best_fitness) + 1e-6
        )
        if result.history
        else 0
    )
    final_sigma = result.history[-1].sigma if result.history else sigma0
    final_mean = result.history[-1].gen_mean_fitness if result.history else result.best_fitness
    final_std = result.history[-1].gen_std_fitness if result.history else 0.0
    evals_per_sec = result.total_evaluations / max(result.total_time_seconds, 1e-6)

    console.print(
        f"\n[bold green]✓ Training Complete![/bold green] Best Fitness: [bold cyan]{result.best_fitness:.4f}[/bold cyan] "
        f"([bold {gain_color}]{gain_over_hc:+.4f}[/bold {gain_color}] vs HillClimber)"
    )

    summary_tbl = Table(title="Training Summary", border_style="magenta")
    summary_tbl.add_column("Metric", style="bold white")
    summary_tbl.add_column("Observation", style="cyan")
    summary_tbl.add_row(
        "Policy Progression",
        f"{init_fit:.4f} → [bold cyan]{result.best_fitness:.4f}[/bold cyan] "
        f"([green]{net_gain:+.4f}[/green], {net_gain_pct:+.1f}%)",
    )
    summary_tbl.add_row(
        "vs HillClimber Baseline",
        f"[{gain_color}]{gain_over_hc:+.4f}[/{gain_color}] ({hc_gain_pct:+.1f}%) "
        f"[dim](baseline: {hc_baseline:.4f})[/dim]",
    )
    summary_tbl.add_row(
        "Convergence Dynamics",
        f"Best at gen [yellow]{best_gen}/{generations}[/yellow] "
        f"({n_improvements} improvement(s))",
    )
    summary_tbl.add_row(
        "Final Population",
        f"Mean = {final_mean:.4f} ± {final_std:.4f} | σ: {sigma0:.3f} → {final_sigma:.3f}",
    )
    summary_tbl.add_row(
        "Compute Budget",
        f"{result.total_evaluations:,} candidate evals in {result.total_time_seconds:.2f}s "
        f"({evals_per_sec:.1f} evals/s)",
    )
    console.print(summary_tbl)

    if isinstance(strategy.policy, LinearScorer):
        feat_names = strategy.feature_config.get_feature_names(agents)
        weights_map = strategy.policy.get_feature_weights(feat_names)
        norm_map = strategy.policy.get_normalized_feature_weights(feat_names)
        w_table = Table(
            title="Learned Policy Profile (LinearScorer, L1-normalized effective weights)",
            border_style="cyan",
        )
        w_table.add_column("Feature Channel", style="bold white")
        w_table.add_column("Raw Weight", justify="right", style="cyan")
        w_table.add_column("Effective Share", justify="right", style="magenta")
        w_table.add_column("Effect", style="dim")
        for f_name, w_val in sorted(
            weights_map.items(),
            key=lambda kv: abs(norm_map.get(kv[0], 0.0)),
            reverse=True,
        ):
            if is_constant_over_actions(f_name):
                w_table.add_row(
                    f_name,
                    f"{w_val:+.4f}",
                    "[dim]0.0%[/dim]",
                    "[dim]constant over moves (no effect in argmax)[/dim]",
                )
            else:
                share_pct = 100.0 * abs(norm_map.get(f_name, 0.0))
                effect = "[green]favors higher[/green]" if w_val >= 0 else "[red]penalizes higher[/red]"
                w_table.add_row(f_name, f"{w_val:+.4f}", f"{share_pct:.1f}%", effect)
        console.print(w_table)
    else:
        try:
            n_groups_sens = max(2, (4 + agents - 1) // agents)
            sample_states = problem.sample_initial_states((n_groups_sens * agents,))
            sens_map = compute_feature_sensitivities(strategy, sample_states, problem)
            total_sens = sum(sens_map.values()) or 1.0
            s_table = Table(
                title=f"Learned Policy Sensitivity ({policy_type}, |∂log π(a*)/∂x|)",
                border_style="cyan",
            )
            s_table.add_column("Feature Channel", style="bold white")
            s_table.add_column("Sensitivity", justify="right", style="bold cyan")
            s_table.add_column("Share", justify="right", style="magenta")
            for f_name, s_val in sorted(sens_map.items(), key=lambda kv: kv[1], reverse=True):
                s_table.add_row(f_name, f"{s_val:.4f}", f"{100.0 * s_val / total_sens:.1f}%")
            console.print(s_table)
        except Exception:
            pass

    saved_path = save_model_checkpoint(
        strategy=strategy,
        train_result=result,
        experiment_name=exp_name,
        model_name=assigned_name,
        problem_config={
            "problem_type": "nk_landscape",
            "n": n,
            "k": k,
            "topology": topology,
            "seed": seed,
        },
        training_config={
            "optimizer": "cma_es",
            "generations": generations,
            "popsize": popsize,
            "eval_restarts": eval_restarts,
            "eval_steps": eval_steps,
            "sigma0": sigma0,
            "seed": seed,
            "baseline_fitness": hc_baseline,
            "initial_fitness": init_fit,
        },
        base_dir=ckpt_dir,
    )
    console.print(f"[bold green]✓ Registered model to:[/bold green] [cyan]{saved_path}[/cyan]")

    if plot:
        fig_dir = ckpt_dir / exp_name / "plots"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_training_convergence(
            result.history,
            fig_dir / "training_convergence.png",
            title=f"{assigned_name} - CMA-ES Training (NK N={n}, K={k})",
            baseline_fitness=hc_baseline,
        )
        plot_neural_feature_importance(
            strategy,
            fig_dir / "feature_importance.png",
            title=f"{assigned_name} - Feature importance",
            problem=problem,
        )
        console.print(f"[bold green]✓ Saved training plots to:[/bold green] [cyan]{fig_dir}[/cyan]")


# ============================================================================
# COMMAND 3: BENCHMARK
# ============================================================================


@app.command()
def benchmark(
    strategies: StrategiesOption = None,
    models: ModelsOption = None,
    features: FeaturesOption = None,
    n: NOption = 32,
    k: KOption = 4,
    topology: TopologyOption = "random",
    preset: str = typer.Option(
        "standard",
        "--preset",
        help="Suite preset: 'standard', 'baselines', 'architectures', 'features', 'multiagent', 'all'.",
    ),
    policy_type: PolicyTypeOption = "mlp",
    steps: NbIterationsOption = 100,
    budget: NbBudgetOption = None,
    max_time: NbTimeOption = None,
    restarts: NbRestartsOption = 20,
    n_instances: int = typer.Option(
        1,
        "--n-instances",
        help="Number of NK Landscape instances to evaluate/train on (>1 uses MultiNKLandscape).",
    ),
    agents: str = typer.Option(
        "1",
        "--agents",
        "-m",
        help="Agent count or comma-separated list of agent counts to sweep (e.g. '1', '1,4,10').",
    ),
    shared_info: SharedInfoOption = True,
    train_nn: TrainingOption = True,
    train_generations: int = typer.Option(
        15, "--train-generations", "-g", help="CMA-ES training generations."
    ),
    train_popsize: int = typer.Option(10, "--train-popsize", "-p", help="CMA-ES population size."),
    train_eval_steps: int = typer.Option(
        40, "--train-eval-steps", help="Rollout steps per candidate during training."
    ),
    train_eval_restarts: int = typer.Option(
        6, "--train-eval-restarts", help="Restarts per candidate during training."
    ),
    train_sigma0: float = typer.Option(
        0.5, "--train-sigma0", help="CMA-ES initial mutation step size."
    ),
    plots: PlotsOption = None,
    plot: PlotOption = True,
    explore_sample: bool = typer.Option(
        True,
        "--explore-sample/--no-explore-sample",
        help="Generate per-model trajectory exploration plots when --plot is enabled.",
    ),
    output_dir: OutputDirOption = Path("experiments/benchmark"),
    ckpt_dir: CheckpointDirOption = DEFAULT_CHECKPOINT_ROOT,
    device: DeviceOption = "auto",
    seed: SeedOption = 42,
) -> None:
    """Compare classical strategies, neural policies, and multi-agent groups."""
    resolved_device = resolve_device(device)
    crit_str = format_criteria_summary(steps, budget, max_time)
    agent_counts = [int(a.strip()) for a in str(agents).split(",") if a.strip()]
    is_multiagent_sweep = len(agent_counts) > 1

    custom_items = (strategies or []) + (models or [])
    suite_desc = (
        f"{len(custom_items)} custom strategies/models"
        if custom_items
        else f"Preset: [yellow]{preset}[/yellow]"
    )
    console.print(
        Panel.fit(
            f"[bold green]NeuroLS Unified Benchmark[/bold green]\n"
            f"Landscape: [cyan]NK(N={n}, K={k}, {topology})[/cyan] | {suite_desc} | Restarts: [yellow]{restarts}[/yellow] | {crit_str}\n"
            f"Pre-train NN: [magenta]{train_nn} ({train_generations} gens)[/magenta] | Agents: [magenta]{agents}[/magenta] (Sharing: {shared_info}) | Device: [cyan]{format_device(resolved_device)}[/cyan]",
            border_style="green",
        )
    )
    print_device_status(console, resolved_device)

    problem = _make_nk_problem(
        n=n, k=k, topology=topology, seed=seed, device=resolved_device, n_instances=n_instances
    )
    stopping_criteria = build_stopping_criteria(steps, budget, max_time)

    if custom_items:
        suite = [ModelSpec.parse(m, i) for i, m in enumerate(custom_items, 1)]
    elif preset == "standard":
        suite = [
            ModelSpec(
                name=f"Neural_{policy_type}",
                model_type="neural",
                policy_type=policy_type,
                features=features,
                description=f"Neural {policy_type} policy",
            ),
            ModelSpec(name="HillClimber", model_type="classical"),
            ModelSpec(name="FirstImprovement", model_type="classical"),
            ModelSpec(name="TabuSearch", model_type="classical"),
        ]
    else:
        suite = get_study_suite(preset)

    if is_multiagent_sweep:
        _run_multiagent_sweep(
            suite=suite,
            agent_counts=agent_counts,
            shared_info=shared_info,
            n=n,
            k=k,
            topology=topology,
            n_instances=n_instances,
            restarts=restarts,
            stopping_criteria=stopping_criteria,
            train_nn=train_nn,
            train_generations=train_generations,
            train_popsize=train_popsize,
            train_eval_steps=train_eval_steps,
            train_eval_restarts=train_eval_restarts,
            train_sigma0=train_sigma0,
            plot=plot,
            output_dir=output_dir,
            seed=seed,
            device=resolved_device,
        )
        return

    primary_agents = agent_counts[0]
    group_cfg = GroupConfig(n_agents=primary_agents, share_info=shared_info)
    resolved_strategies: list[Any] = []
    training_histories: dict[str, list[GenerationRecord]] = {}

    for spec in suite:
        strat_formatted_name = format_strategy_name(spec.name, primary_agents)
        if spec.model_type == "classical":
            strat = spec.to_strategy(
                n_agents=primary_agents, steps=steps or 100, seed=seed, device=resolved_device
            )
            strat.name = strat_formatted_name
            resolved_strategies.append(strat)
            continue

        loaded_strat = None
        try:
            loaded_strat, _ = load_model_checkpoint(
                spec.name,
                base_dir=ckpt_dir,
                override_n_agents=primary_agents,
                device=resolved_device,
            )
        except FileNotFoundError:
            pass

        if loaded_strat is not None:
            loaded_strat.name = strat_formatted_name
            resolved_strategies.append(loaded_strat)
            continue

        n_strat = NeuralLocalSearchStrategy(
            name=strat_formatted_name,
            policy_type=spec.policy_type,  # type: ignore[arg-type]
            features=spec.features if spec.features is not None else features,
            hidden_layers=spec.hidden_layers,
            n_agents=primary_agents,
            max_steps=steps or 100,
            seed=seed,
            device=resolved_device,
        )

        if train_nn and train_generations > 0:
            train_problem = _make_nk_problem(
                n=n,
                k=k,
                topology=topology,
                seed=seed + 1000,
                device=resolved_device,
                n_instances=n_instances,
            )
            train_res, _ = run_cma_training(
                console=console,
                strategy=n_strat,
                problem=train_problem,
                group_config=group_cfg,
                generations=train_generations,
                popsize=train_popsize,
                eval_restarts=train_eval_restarts,
                eval_steps=train_eval_steps,
                sigma0=train_sigma0,
                seed=seed,
                label=strat_formatted_name,
                device=resolved_device,
            )
            training_histories[strat_formatted_name] = train_res.history
            init_f = (
                float(
                    train_res.history[0].metadata.get(
                        "initial_fitness", train_res.history[0].best_fitness
                    )
                )
                if train_res.history
                else train_res.best_fitness
            )
            gain_f = train_res.best_fitness - init_f
            gain_p = (100.0 * gain_f / abs(init_f)) if abs(init_f) > 1e-8 else 0.0
            best_g = (
                int(
                    max(
                        range(len(train_res.history)),
                        key=lambda idx: train_res.history[idx].best_fitness,
                    )
                )
                + 1
                if train_res.history
                else 0
            )
            fin_sig = train_res.history[-1].sigma if train_res.history else train_sigma0
            console.print(
                f"  [bold green]✓ Trained {strat_formatted_name}:[/bold green] "
                f"{init_f:.4f} → [bold cyan]{train_res.best_fitness:.4f}[/bold cyan] "
                f"([green]{gain_f:+.4f}[/green], {gain_p:+.1f}%) | "
                f"Best @ gen {best_g}/{train_generations} | "
                f"σ: {train_sigma0:.3f} → {fin_sig:.3f} | {train_res.total_time_seconds:.1f}s"
            )
            save_model_checkpoint(
                strategy=n_strat,
                train_result=train_res,
                experiment_name="benchmark_trained",
                model_name=strat_formatted_name,
                problem_config={"n": n, "k": k, "topology": topology, "seed": seed},
                training_config={
                    "optimizer": "cma_es",
                    "eval_steps": train_eval_steps,
                    "eval_restarts": train_eval_restarts,
                    "generations": train_generations,
                    "popsize": train_popsize,
                    "sigma0": train_sigma0,
                    "seed": seed,
                },
                base_dir=output_dir / "checkpoints",
            )

        resolved_strategies.append(n_strat)

    logger = ExperimentLogger(base_dir=output_dir)
    console.print(
        f"\n[bold cyan]Benchmarking {len(resolved_strategies)} strategies ({restarts} restarts each)...[/bold cyan]"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        bench_task = progress.add_task(
            "[cyan]Benchmarking models...", total=len(resolved_strategies)
        )

        def bench_cb(
            strat_name: str, current_idx: int, total_count: int, summary: dict[str, Any]
        ) -> None:
            if not summary:
                progress.update(
                    bench_task,
                    description=f"[bold cyan]Benchmarking [{current_idx}/{total_count}]: {strat_name}...[/bold cyan]",
                )
            else:
                progress.update(bench_task, advance=1)
                console.print(
                    f"  [bold green]✓[/bold green] [bold white]{strat_name}[/bold white]: "
                    f"Mean Best = [bold cyan]{summary.get('mean_best_fitness', 0.0):.4f}[/bold cyan] "
                    f"(±{summary.get('std_best_fitness', 0.0):.4f}) | "
                    f"Steps = {summary.get('mean_steps', 0.0):.1f} in {summary.get('elapsed_seconds', 0.0):.2f}s"
                )

        result = logger.run_comparison(
            experiment_name=f"benchmark_N{n}_K{k}_{preset}",
            problem=problem,
            strategies=resolved_strategies,
            n_restarts=restarts,
            max_steps=steps,
            stopping_criteria=stopping_criteria,
            group_config=group_cfg,
            progress_callback=bench_cb,
            seed=seed,
            device=resolved_device,
        )

    result.save(output_dir / "comparison_results.json")

    table = Table(
        title=f"Benchmark Results: NK(N={n}, K={k}, Preset={preset})", border_style="green"
    )
    table.add_column("Rank", style="bold yellow", justify="center")
    table.add_column("Strategy", style="bold white", no_wrap=True)
    table.add_column("Mean Best", justify="right", style="cyan")
    table.add_column("Std", justify="right", style="dim")
    table.add_column("Avg Rank", justify="right", style="yellow")
    table.add_column("1st%", justify="right", style="green")
    table.add_column("p vs #1", justify="right", style="dim")
    table.add_column("AUC", justify="right", style="magenta")
    table.add_column("Steps", justify="right", style="white")

    for rank, row in enumerate(result.summary_table, 1):
        m_rank = row.get("mean_rank")
        f_rate = row.get("first_place_rate")
        s_rate = row.get("strict_first_place_rate")
        p_val = row.get("p_value_vs_best")
        rank_str = f"{m_rank:.2f}" if m_rank is not None else "—"
        if f_rate is not None:
            rate_str = f"{100.0 * f_rate:.0f}%"
            if s_rate is not None and abs(f_rate - s_rate) > 1e-6:
                rate_str += f" ({100.0 * s_rate:.0f}% strict)"
            if row.get("always_first"):
                rate_str = f"[bold green]{rate_str} ★[/bold green]"
        else:
            rate_str = "—"
        p_str = "ref" if rank == 1 else (f"{p_val:.3f}" if p_val is not None else "—")
        table.add_row(
            str(rank),
            row["strategy"],
            f"{row['mean_best_fitness']:.4f}",
            f"{row['std_best_fitness']:.4f}",
            rank_str,
            rate_str,
            p_str,
            f"{row['auc_fitness']:.4f}",
            f"{row['mean_steps']:.1f}",
        )
    console.print(table)

    # Display paired head-to-head highlights when >= 2 strategies were compared on identical starts
    pr = result.paired_rankings
    if pr and pr.get("n_runs", 0) > 0 and len(result.summary_table) >= 2:
        n_paired = pr["n_runs"]
        top1 = result.summary_table[0]["strategy"]
        top2 = result.summary_table[1]["strategy"]
        h2h = pr.get("pairwise", {}).get(top1, {}).get(top2)
        if h2h:
            sig_tag = " (p < 0.05 ✓)" if h2h["p_value"] < 0.05 else f" (p = {h2h['p_value']:.3f})"
            console.print(
                f"[bold cyan]Paired starts ({n_paired}):[/bold cyan] "
                f"[bold white]{top1}[/bold white] vs [white]{top2}[/white]: "
                f"[green]{h2h['wins']}W[/green] / [yellow]{h2h['ties']}T[/yellow] / [red]{h2h['losses']}L[/red] "
                f"(Δ = {h2h['mean_diff']:+.4f}){sig_tag} | "
                f"Saved: [dim]{output_dir / 'comparison_results.json'}[/dim]"
            )

    if plot:
        selected = save_benchmark_plots(
            trajectories=result.trajectories,
            summary_table=result.summary_table,
            output_dir=output_dir,
            n=n,
            k=k,
            n_agents=primary_agents,
            plots_spec=plots,
            training_histories=training_histories,
        )
        console.print(
            f"[bold green]✓ Generated {len(selected)} benchmark plot(s) in:[/bold green] [cyan]{output_dir}[/cyan]"
        )

        if explore_sample:
            console.print(
                "\n[bold cyan]Tracing representative sample runs for exploration diagnostics...[/bold cyan]"
            )
            explore_base = output_dir / "exploration"
            for strat in resolved_strategies:
                runner_trace = BatchedRunner(
                    problem=problem,
                    strategy=strat,
                    stopping_criteria=stopping_criteria,
                    group_config=group_cfg,
                    record_history=True,
                    record_states=True,
                    device=resolved_device,
                )
                trace = runner_trace.run(n_instances=1, n_restarts=1, seed=seed)
                strat_exp_dir = explore_base / strat.name
                save_exploration_plots(
                    trajectory=trace,
                    output_dir=strat_exp_dir,
                    title_prefix=strat.name,
                    n_agents=primary_agents,
                )
                if isinstance(strat, NeuralLocalSearchStrategy):
                    plot_neural_feature_importance(
                        strat,
                        strat_exp_dir / "feature_importance.png",
                        title=f"{strat.name} - Feature importance",
                        problem=problem,
                    )
            console.print(
                f"[bold green]✓ Generated exploration diagnostics in:[/bold green] [cyan]{explore_base}[/cyan]"
            )


def _run_multiagent_sweep(
    *,
    suite: list[ModelSpec],
    agent_counts: list[int],
    shared_info: bool,
    n: int,
    k: int,
    topology: str,
    n_instances: int = 1,
    restarts: int,
    stopping_criteria: Any,
    train_nn: bool,
    train_generations: int,
    train_popsize: int,
    train_eval_steps: int,
    train_eval_restarts: int,
    train_sigma0: float,
    plot: bool,
    output_dir: Path,
    seed: int,
    device: Any = None,
) -> None:
    """Execute a multi-agent sweep benchmark and display the leaderboard."""
    resolved_device = resolve_device(device)
    train_prob = _make_nk_problem(
        n=n, k=k, topology=topology, seed=seed, device=resolved_device, n_instances=n_instances
    )
    test_prob = _make_nk_problem(
        n=n,
        k=k,
        topology=topology,
        seed=seed + 500,
        device=resolved_device,
        n_instances=n_instances,
    )
    ma_study = MultiAgentStudy(
        train_problem=train_prob,
        test_problem=test_prob,
        models=suite,
        agent_counts=agent_counts,
        sharing_modes=[True] if shared_info else [False],
        test_restarts=restarts,
        stopping_criteria=stopping_criteria,
        train_generations=train_generations if train_nn else 0,
        train_popsize=train_popsize,
        train_eval_steps=train_eval_steps,
        train_eval_restarts=train_eval_restarts,
        train_sigma0=train_sigma0,
        seed=seed,
        device=resolved_device,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as prog_ma:
        ma_task = prog_ma.add_task("[bold cyan]Running Multi-Agent Sweep...", total=100)
        train_task = prog_ma.add_task(
            "[bold magenta]CMA-ES Training...",
            total=train_generations if train_nn else 1,
            visible=False,
        )

        def ma_cb(desc: str, cur: int, total: int) -> None:
            prog_ma.update(
                ma_task,
                total=total,
                completed=cur,
                description=f"[bold cyan]Condition [{cur}/{total}]: {desc}[/bold cyan]",
            )
            if train_nn and train_generations > 0:
                prog_ma.update(
                    train_task,
                    visible=True,
                    completed=0,
                    total=train_generations,
                    description=f"[bold magenta]Training {desc}...[/bold magenta]",
                )

        def ma_train_cb(desc: str, cur_gen: int, total_gens: int, rec: GenerationRecord) -> None:
            prog_ma.update(
                train_task,
                visible=True,
                total=total_gens,
                completed=cur_gen,
                description=f"[bold magenta]Training {desc} | Gen {cur_gen}/{total_gens} (Best: [bold green]{rec.best_fitness:.4f}[/bold green])[/bold magenta]",
            )

        study_result = ma_study.run(
            output_dir=output_dir,
            progress_callback=ma_cb,
            train_callback=ma_train_cb if (train_nn and train_generations > 0) else None,
        )

    table = Table(title="Multi-Agent Study Leaderboard", border_style="green")
    table.add_column("Model", style="bold white", no_wrap=True)
    table.add_column("M", justify="center", style="yellow")
    table.add_column("Share", justify="center", style="cyan")
    table.add_column("Team Best", justify="right", style="bold green")
    table.add_column("Std", justify="right", style="dim")
    table.add_column("Avg Rank", justify="right", style="yellow")
    table.add_column("1st%", justify="right", style="green")
    table.add_column("Steps", justify="right", style="white")

    for r in study_result.records:
        mr_str = f"{r.mean_rank:.2f}" if r.mean_rank is not None else "—"
        fr_str = (
            f"{100.0 * r.first_place_rate:.0f}%" + (" ★" if r.always_first else "")
            if r.first_place_rate is not None
            else "—"
        )
        table.add_row(
            r.model_name,
            str(r.n_agents),
            "✓" if r.share_info else "✗",
            f"{r.mean_team_best_fitness:.4f}",
            f"{r.std_team_best_fitness:.4f}",
            mr_str,
            fr_str,
            f"{r.mean_steps:.1f}",
        )
    console.print(table)

    if plot:
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_ma: list[str] = []
        unique_m = {r.n_agents for r in study_result.records}
        if len(unique_m) > 1:
            plot_fitness_vs_agents(study_result.records, output_dir / "fitness_vs_agents.png")
            saved_ma.append("fitness_vs_agents")

        has_sharing_pairs = any(
            any(r.model_name == mod and r.n_agents == m and r.share_info for r in study_result.records)
            and any(
                r.model_name == mod and r.n_agents == m and not r.share_info
                for r in study_result.records
            )
            for mod in {r.model_name for r in study_result.records if r.is_group_aware}
            for m in unique_m
            if m > 1
        )
        if has_sharing_pairs:
            plot_sharing_gain_bars(study_result.records, output_dir / "sharing_gain.png")
            saved_ma.append("sharing_gain")

        if saved_ma:
            console.print(
                f"[bold green]✓ Saved multi-agent plots ({', '.join(saved_ma)}) to:[/bold green] [cyan]{output_dir}[/cyan]"
            )


# ============================================================================
# COMMAND 4: EXPLORE
# ============================================================================


@app.command()
def explore(
    strategy: StrategyOption = "HillClimber",
    model: ModelOption = None,
    policy_type: PolicyTypeOption = "mlp",
    hidden_layers: HiddenLayersOption = "10,5",
    features: FeaturesOption = None,
    n: NOption = 20,
    k: KOption = 3,
    topology: TopologyOption = "random",
    steps: NbIterationsOption = 60,
    budget: NbBudgetOption = None,
    max_time: NbTimeOption = None,
    restarts: NbRestartsOption = 16,
    agents: NbAgentsOption = 1,
    shared_info: SharedInfoOption = True,
    reduction: str = typer.Option(
        "mds", "--reduction", help="Dimensionality reduction method ('mds' [Hamming Metric MDS] or 'pca')."
    ),
    plots: PlotsOption = None,
    plot: PlotOption = True,
    output_dir: OutputDirOption = Path("diagnostics/explore"),
    ckpt_dir: CheckpointDirOption = DEFAULT_CHECKPOINT_ROOT,
    device: DeviceOption = "auto",
    seed: SeedOption = 42,
) -> None:
    """In-depth strategy exploration: trajectory dynamics, 2D projections, action ranks, and stats."""
    resolved_device = resolve_device(device)
    strat_query = model if model else strategy
    hidden = parse_hidden_layers(hidden_layers) or (10, 5)

    try:
        strat_instance = resolve_strategy(
            strat_query,
            policy_type=policy_type,
            features=features,
            hidden_layers=hidden,
            n_agents=agents,
            max_steps=steps or 100,
            seed=seed,
            checkpoint_dir=ckpt_dir,
            device=resolved_device,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    console.print(
        Panel.fit(
            f"[bold cyan]NeuroLS In-Depth Strategy Exploration & Diagnostics[/bold cyan]\n"
            f"Target Strategy: [bold white]{strat_instance.name}[/bold white] | Problem: [green]NK(N={n}, K={k}, {topology})[/green]\n"
            f"Agents: [magenta]{agents}[/magenta] (Sharing: {shared_info}) | Trace Steps: [yellow]{steps}[/yellow] | Evaluation Restarts: [yellow]{restarts}[/yellow] | 2D Method: [magenta]{reduction.upper()}[/magenta]\n"
            f"Device: [cyan]{format_device(resolved_device)}[/cyan]",
            border_style="cyan",
        )
    )
    print_device_status(console, resolved_device)

    problem = NKLandscape(n=n, k=k, interaction_type=topology, seed=seed, device=resolved_device)
    group_cfg = GroupConfig(n_agents=agents, share_info=shared_info)
    stopping_criteria = build_stopping_criteria(steps, budget, max_time, default_steps=60)

    runner_trace = BatchedRunner(
        problem=problem,
        strategy=strat_instance,
        stopping_criteria=stopping_criteria,
        group_config=group_cfg,
        record_history=True,
        record_states=True,
        device=resolved_device,
    )
    with console.status("[bold cyan]Tracing representative trajectory & neighbor rankings..."):
        traj_trace = runner_trace.run(n_instances=1, n_restarts=1, seed=seed)

    runner_stat = BatchedRunner(
        problem=problem,
        strategy=strat_instance,
        stopping_criteria=stopping_criteria,
        group_config=group_cfg,
        record_history=False,
        device=resolved_device,
    )
    with console.status(
        f"[bold cyan]Evaluating statistical performance across {restarts} restarts..."
    ):
        traj_stat = runner_stat.run(n_instances=1, n_restarts=restarts, seed=seed + 100)

    raw_best_fits = traj_stat.best_fitness.detach().cpu().numpy()
    steps_arr = traj_stat.steps_taken.detach().cpu().numpy()
    if agents > 1:
        team_best_fits = raw_best_fits.reshape(restarts, agents).max(axis=1)
        best_fits_arr = team_best_fits
    else:
        best_fits_arr = raw_best_fits

    def _classify_behavior(g_pct: float, sub_cnt: int, wors_cnt: int) -> str:
        if g_pct >= 95.0:
            return "Strict Greedy Steepest Ascent"
        if wors_cnt > 0:
            return "Non-Monotonic Search (accepts downhill steps)"
        if sub_cnt > 0:
            return "Stochastic Ascent (diverse improving moves)"
        return "Greedy Hill Climbing with Neutral Drift"

    if agents > 1:
        agent_rows: list[dict[str, Any]] = []
        all_ranks_list: list[np.ndarray] = []
        all_deltas_list: list[np.ndarray] = []
        all_moves_list: list[np.ndarray] = []
        for idx in range(agents):
            c_f, b_f = traj_trace.get_agent_fitness_history(agent_idx=idx)
            r_i = traj_trace.get_action_ranks(agent_idx=idx)
            d_i = traj_trace.get_chosen_deltas(agent_idx=idx)
            m_i = traj_trace.get_chosen_moves(agent_idx=idx)
            all_ranks_list.append(r_i)
            all_deltas_list.append(d_i)
            all_moves_list.append(m_i)
            valid_r = r_i[r_i >= 0]
            g_cnt = int(np.sum(valid_r == 0))
            s_cnt = int(np.sum(valid_r > 0))
            g_pct = (100.0 * g_cnt / max(1, len(valid_r))) if len(valid_r) > 0 else 100.0
            w_cnt = int(np.sum(d_i < -1e-6))
            u_flips = len(np.unique(m_i[m_i >= 0])) if len(m_i) > 0 else 0
            agent_rows.append(
                {
                    "agent": idx + 1,
                    "start": float(c_f[0]),
                    "final": float(c_f[-1]),
                    "best": float(b_f[-1]),
                    "unique_flips": u_flips,
                    "greedy_pct": g_pct,
                    "behavior": _classify_behavior(g_pct, s_cnt, w_cnt),
                }
            )

        best_agent_row = max(agent_rows, key=lambda r: r["best"])
        all_ranks = np.concatenate(all_ranks_list)
        valid_team_ranks = all_ranks[all_ranks >= 0]
        all_deltas = np.concatenate(all_deltas_list)
        all_moves = np.concatenate(all_moves_list)

        run_steps = len(all_ranks_list[0])
        greedy_moves = int(np.sum(valid_team_ranks == 0)) if len(valid_team_ranks) > 0 else 0
        subopt_moves = int(np.sum(valid_team_ranks > 0)) if len(valid_team_ranks) > 0 else 0
        greedy_pct = (
            100.0 * greedy_moves / max(1, len(valid_team_ranks))
            if len(valid_team_ranks) > 0
            else 100.0
        )
        improving_moves = int(np.sum(all_deltas > 1e-6))
        neutral_moves = int(np.sum(np.abs(all_deltas) <= 1e-6))
        worsening_moves = int(np.sum(all_deltas < -1e-6))
        unique_flipped = len(np.unique(all_moves[all_moves >= 0])) if len(all_moves) > 0 else 0
        behavior_type = _classify_behavior(greedy_pct, subopt_moves, worsening_moves)

        team_init_best = max(r["start"] for r in agent_rows)
        team_final_mean = float(np.mean([r["final"] for r in agent_rows]))
        team_peak_best = best_agent_row["best"]
        div_start = traj_trace.diversity_history[0] if traj_trace.diversity_history else 0.0
        div_end = traj_trace.diversity_history[-1] if traj_trace.diversity_history else 0.0

        trace_table = Table(
            title=f"Representative Team Profile (Seed Instance, M={agents})", border_style="cyan"
        )
        trace_table.add_column("Diagnostic Feature", style="bold white")
        trace_table.add_column("Observation", style="cyan")
        trace_table.add_row("Team Initial Best", f"{team_init_best:.4f}")
        trace_table.add_row("Mean Agent Final Fitness", f"{team_final_mean:.4f}")
        trace_table.add_row(
            "Team Peak Best Fitness",
            f"[bold green]{team_peak_best:.4f}[/bold green] (Agent {best_agent_row['agent']})",
        )
        trace_table.add_row(
            "Agent Best Spread",
            f"[{min(r['best'] for r in agent_rows):.4f}, {team_peak_best:.4f}]",
        )
        trace_table.add_row(
            "Team Diversity (Start → End)",
            f"{div_start:.2f} → {div_end:.2f} bits ({100.0 * div_start / n:.0f}% → {100.0 * div_end / n:.0f}% of N)",
        )
        trace_table.add_row("Steps Completed", f"{run_steps}")
        trace_table.add_row("Unique Bits Flipped (Team)", f"{unique_flipped} / {n} loci")
        trace_table.add_row(
            "Team Steepest Moves (Rank 0)", f"{greedy_moves} / {len(valid_team_ranks)} ({greedy_pct:.1f}%)"
        )
        trace_table.add_row(
            "Team Move Outcomes",
            f"+{improving_moves} improving | {neutral_moves} neutral | {worsening_moves} worsening",
        )
        trace_table.add_row("Behavioral Classification", f"[bold green]{behavior_type}[/bold green]")
        console.print(trace_table)

        if agents <= 12:
            ag_table = Table(title="Per-Agent Breakdown (Representative Run)", border_style="blue")
            ag_table.add_column("Agent", justify="center", style="bold yellow")
            ag_table.add_column("Start", justify="right", style="dim")
            ag_table.add_column("Final", justify="right", style="white")
            ag_table.add_column("Best", justify="right", style="bold green")
            ag_table.add_column("Unique Flips", justify="right", style="cyan")
            ag_table.add_column("Rank 0 %", justify="right", style="magenta")
            for r in agent_rows:
                ag_table.add_row(
                    f"A{r['agent']}",
                    f"{r['start']:.4f}",
                    f"{r['final']:.4f}",
                    f"{r['best']:.4f}",
                    f"{r['unique_flips']}/{n}",
                    f"{r['greedy_pct']:.1f}%",
                )
            console.print(ag_table)

        curr_fit = np.array([team_init_best, team_final_mean])
        best_fit = np.array([team_init_best, team_peak_best])
    else:
        curr_fit, best_fit = traj_trace.get_agent_fitness_history(agent_idx=0)
        ranks = traj_trace.get_action_ranks(agent_idx=0)
        deltas = traj_trace.get_chosen_deltas(agent_idx=0)
        chosen_moves = traj_trace.get_chosen_moves(agent_idx=0)
        run_steps = len(ranks)

        valid_ranks = ranks[ranks >= 0]
        greedy_moves = int(np.sum(valid_ranks == 0)) if len(valid_ranks) > 0 else 0
        subopt_moves = int(np.sum(valid_ranks > 0)) if len(valid_ranks) > 0 else 0
        greedy_pct = (100.0 * greedy_moves / max(1, len(valid_ranks))) if len(valid_ranks) > 0 else 100.0
        improving_moves = int(np.sum(deltas > 1e-6)) if len(deltas) > 0 else 0
        neutral_moves = int(np.sum(np.abs(deltas) <= 1e-6)) if len(deltas) > 0 else 0
        worsening_moves = int(np.sum(deltas < -1e-6)) if len(deltas) > 0 else 0
        unique_flipped = len(np.unique(chosen_moves[chosen_moves >= 0])) if len(chosen_moves) > 0 else 0
        behavior_type = _classify_behavior(greedy_pct, subopt_moves, worsening_moves)

        trace_table = Table(title="Representative Run Profile (Seed Instance)", border_style="cyan")
        trace_table.add_column("Diagnostic Feature", style="bold white")
        trace_table.add_column("Observation", style="cyan")
        trace_table.add_row("Starting State Fitness", f"{curr_fit[0]:.4f}")
        trace_table.add_row("Final Reached Fitness", f"{curr_fit[-1]:.4f}")
        trace_table.add_row("Peak Discovered Fitness", f"{best_fit[-1]:.4f}")
        trace_table.add_row("Steps Completed", f"{run_steps}")
        trace_table.add_row("Unique Bits Flipped", f"{unique_flipped} / {n} loci")
        trace_table.add_row("Steepest Moves (Rank 0)", f"{greedy_moves} ({greedy_pct:.1f}%)")
        trace_table.add_row("Suboptimal Moves (Rank > 0)", f"{subopt_moves} ({100 - greedy_pct:.1f}%)")
        trace_table.add_row("Improving Moves (Δf > 0)", f"{improving_moves} / {max(1, len(deltas))}")
        trace_table.add_row("Neutral Moves (Δf == 0)", f"{neutral_moves} / {max(1, len(deltas))}")
        trace_table.add_row("Worsening Moves (Δf < 0)", f"{worsening_moves} / {max(1, len(deltas))}")
        trace_table.add_row("Behavioral Classification", f"[bold green]{behavior_type}[/bold green]")
        console.print(trace_table)

    stat_title = (
        f"Statistical Team Performance ({restarts} Restarts × {agents} Agents)"
        if agents > 1
        else f"Statistical Aggregate Performance ({restarts} Independent Restarts)"
    )
    stat_table = Table(title=stat_title, border_style="green")
    stat_table.add_column("Metric", style="bold white")
    stat_table.add_column("Value", style="green")
    best_label = "Mean Team Best Fitness" if agents > 1 else "Mean Best Fitness"
    stat_table.add_row(best_label, f"{np.mean(best_fits_arr):.4f}")
    if agents > 1:
        stat_table.add_row("Mean Individual Best", f"{np.mean(raw_best_fits):.4f}")
        team_gain = float(np.mean(best_fits_arr) - np.mean(raw_best_fits))
        stat_table.add_row("Multi-Agent Gain", f"{team_gain:+.4f}")
    stat_table.add_row("Std Best Fitness", f"{np.std(best_fits_arr):.4f}")
    stat_table.add_row("Median Best Fitness", f"{np.median(best_fits_arr):.4f}")
    stat_table.add_row("Max Best Fitness", f"{np.max(best_fits_arr):.4f}")
    stat_table.add_row("Min Best Fitness", f"{np.min(best_fits_arr):.4f}")
    stat_table.add_row("Average Search Steps", f"{np.mean(steps_arr):.1f}")
    stat_table.add_row("Termination Reason", traj_stat.termination_reason)
    console.print(stat_table)

    if plot:
        selected_plots = save_exploration_plots(
            trajectory=traj_trace,
            output_dir=output_dir,
            title_prefix=strat_instance.name,
            n_agents=agents,
            reduction=reduction,
            plots_spec=plots,
        )
        summary_payload = {
            "strategy": strat_instance.name,
            "problem": {"n": n, "k": k, "topology": topology, "seed": seed, "n_agents": agents},
            "representative_run": {
                "initial_fitness": float(curr_fit[0]),
                "final_fitness": float(curr_fit[-1]),
                "best_fitness": float(best_fit[-1]),
                "steps": run_steps,
                "greedy_ratio": float(greedy_pct),
                "improving_moves": improving_moves,
                "worsening_moves": worsening_moves,
                "behavior_type": behavior_type,
            },
            "statistical_aggregate": {
                "mean_best_fitness": float(np.mean(best_fits_arr)),
                "mean_individual_best_fitness": float(np.mean(raw_best_fits)),
                "std_best_fitness": float(np.std(best_fits_arr)),
                "median_best_fitness": float(np.median(best_fits_arr)),
                "max_best_fitness": float(np.max(best_fits_arr)),
                "min_best_fitness": float(np.min(best_fits_arr)),
                "mean_steps": float(np.mean(steps_arr)),
                "restarts": restarts,
            },
        }
        with open(output_dir / "explore_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        console.print(
            f"\n[bold green]✓ Generated {len(selected_plots)} diagnostic plot(s) in:[/bold green] [cyan]{output_dir}[/cyan]"
        )


# ============================================================================
# COMMAND 5: MODELS
# ============================================================================


@app.command()
def models(
    ckpt_dir: CheckpointDirOption = DEFAULT_CHECKPOINT_ROOT,
    experiment: str | None = typer.Option(
        None, "--experiment", "-e", help="Filter models by experiment name."
    ),
    inspect: str | None = typer.Option(
        None, "--inspect", "-i", help="Inspect a saved model manifest."
    ),
    delete: str | None = typer.Option(
        None, "--delete", help="Delete a saved model checkpoint from the registry."
    ),
) -> None:
    """List, inspect, and manage locally saved neural model checkpoints."""
    if delete is not None:
        if delete_saved_model(delete, base_dir=ckpt_dir):
            console.print(
                f"[bold green]✓ Deleted model checkpoint:[/bold green] [red]{delete}[/red]"
            )
        else:
            console.print(f"[bold red]✗ Model not found:[/bold red] [yellow]{delete}[/yellow]")
        return

    if inspect is not None:
        try:
            strat, manifest = load_model_checkpoint(inspect, base_dir=ckpt_dir)
        except Exception as exc:
            console.print(f"[bold red]Error loading model '{inspect}':[/bold red] {exc}")
            return

        console.print(
            Panel.fit(
                f"[bold cyan]Model Manifest Inspection: {manifest.model_name}[/bold cyan]\n"
                f"Experiment: [yellow]{manifest.experiment_name}[/yellow] | Created: [dim]{manifest.created_at}[/dim]\n"
                f"File: [cyan]{manifest.file_path}[/cyan]",
                border_style="cyan",
            )
        )
        table = Table(title="Model Specifications", border_style="cyan")
        table.add_column("Property", style="bold white")
        table.add_column("Value", style="cyan")
        table.add_row("Policy Architecture", manifest.policy_type)
        table.add_row("Input Features", manifest.features_summary)
        table.add_row("Trained Problem (N, K)", f"N={manifest.n}, K={manifest.k}")
        table.add_row("Agent Count (M)", str(manifest.n_agents))
        table.add_row(
            "Stopping Conditions",
            json.dumps(manifest.stopping_conditions) if manifest.stopping_conditions else "None",
        )
        table.add_row("Best Training Fitness", f"{manifest.best_fitness:.4f}")
        table.add_row("Total Parameters", f"{strat.policy.num_parameters:,}")
        table.add_row(
            "Training Generations",
            str(manifest.training_config.get("generations", len(manifest.training_history))),
        )
        console.print(table)
        return

    saved_list = list_saved_models(base_dir=ckpt_dir, experiment_name=experiment)
    if not saved_list:
        console.print(
            Panel.fit(
                f"[yellow]No saved models found in '{ckpt_dir.resolve()}'.[/yellow]\n"
                f"Train a model with [bold green]neurols train --exp-name <exp> --model-name <name>[/bold green] to save it.",
                border_style="yellow",
            )
        )
        return

    table = Table(title="Locally Registered Neural Models", border_style="cyan")
    table.add_column("Experiment", style="yellow", no_wrap=True)
    table.add_column("Model Name", style="bold white", no_wrap=True)
    table.add_column("Agents (M)", style="magenta", justify="center", no_wrap=True)
    table.add_column("Policy", style="cyan")
    table.add_column("Features", style="dim")
    table.add_column("N / K", style="green", justify="center")
    table.add_column("Best Fit", style="bold green", justify="right")
    table.add_column("Date", style="dim")

    for m in saved_list:
        feat_str = m.features_summary
        table.add_row(
            m.experiment_name,
            m.model_name,
            str(m.n_agents),
            m.policy_type,
            feat_str[:32] + ("..." if len(feat_str) > 32 else ""),
            f"{m.n} / {m.k}",
            f"{m.best_fitness:.4f}",
            m.created_at[:10],
        )

    console.print(table)
    console.print(
        "\n[dim]Explore a saved model: [bold green]neurols explore -M <experiment>:<model_name>[/bold green][/dim]"
    )


# ============================================================================
# COMMAND 6: FEATURES
# ============================================================================


@app.command(name="features")
def features_list() -> None:
    """List all available neural feature channels, group keywords, and policy architectures."""
    console.print(
        Panel.fit(
            "[bold cyan]NeuroLS Feature Registry & Policy Architectures[/bold cyan]\n"
            "Configure exact feature channels with -f/--features (e.g. '@basic,peer_deltas').",
            border_style="cyan",
        )
    )

    t_action = Table(title="1. Action-Specific Features (Candidate Move j)", border_style="cyan")
    t_action.add_column("Feature Key", style="bold yellow")
    t_action.add_column("Dim (M agents)", justify="center", style="magenta")
    t_action.add_column("Formula", style="green")
    t_action.add_column("Description", style="white")

    for k, desc in FEATURE_REGISTRY.items():
        if desc.category == "action":
            dim_str = (
                "M"
                if desc.name == "peer_deltas"
                else ("1 (if M>1)" if desc.is_multi_agent else "1")
            )
            t_action.add_row(k, dim_str, desc.formula, desc.description)
    console.print(t_action)
    console.print()

    t_agent = Table(title="2. Agent, Group & Context Features", border_style="green")
    t_agent.add_column("Feature Key", style="bold yellow")
    t_agent.add_column("Dim (M agents)", justify="center", style="magenta")
    t_agent.add_column("Formula", style="green")
    t_agent.add_column("Description", style="white")

    for k, desc in FEATURE_REGISTRY.items():
        if desc.category in ("agent", "context"):
            dim_str = (
                "M - 1" if "peer_" in desc.name else ("1 (if M>1)" if desc.is_multi_agent else "1")
            )
            t_agent.add_row(k, dim_str, desc.formula, desc.description)
    console.print(t_agent)
    console.print()

    t_groups = Table(
        title="3. Feature Group Keywords (Combine with '@' in CLI)", border_style="magenta"
    )
    t_groups.add_column("Keyword", style="bold yellow")
    t_groups.add_column("Included Features", style="cyan")
    for grp_name, feats in FEATURE_GROUPS.items():
        t_groups.add_row(f"@{grp_name}", ", ".join(feats))
    console.print(t_groups)
    console.print()

    t_policies = Table(title="4. Policy Architectures (--policy-type)", border_style="yellow")
    t_policies.add_column("Architecture", style="bold cyan")
    t_policies.add_column("Neighborhood Context", justify="center", style="magenta")
    t_policies.add_column("Description", style="white")
    for p_name, p_spec in POLICY_REGISTRY.items():
        t_policies.add_row(
            p_name,
            "Joint (DeepSets)" if p_spec.uses_neighborhood_context else "Per-Action",
            p_spec.description,
        )
    console.print(t_policies)


# ============================================================================
# COMMAND 7: INTERPRET
# ============================================================================


@app.command(name="interpret")
def interpret_cmd(
    model: ModelOption = None,
    policy_type: PolicyTypeOption = "linear",
    hidden_layers: HiddenLayersOption = "10,5",
    features: FeaturesOption = "@basic",
    port: int = typer.Option(
        8501, "--port", "-p", help="Port for the interactive Streamlit dashboard."
    ),
    browser: bool = typer.Option(
        True, "--browser/--no-browser", help="Automatically open in browser."
    ),
    cli: bool = typer.Option(
        False, "--cli", help="Print terminal interpretability diagnostics instead of launching GUI."
    ),
    n: NOption = 12,
    k: KOption = 2,
    agents: NbAgentsOption = 1,
    ckpt_dir: CheckpointDirOption = DEFAULT_CHECKPOINT_ROOT,
    device: DeviceOption = "auto",
    seed: SeedOption = 42,
) -> None:
    """Inspect model reasoning, feature sensitivities, or launch the interactive Streamlit dashboard."""
    resolved_device = resolve_device(device)
    if cli:
        console.print(
            Panel.fit(
                f"[bold cyan]NeuroLS Model Interpretability & Reasoning Diagnostic[/bold cyan]\n"
                f"Device: [cyan]{format_device(resolved_device)}[/cyan]",
                border_style="cyan",
            )
        )
        print_device_status(console, resolved_device)
        if model is not None:
            console.print(f"[bold green]Loading Checkpoint:[/bold green] [yellow]{model}[/yellow]")
            inspector = ModelInspector.from_checkpoint(
                model, base_dir=ckpt_dir, override_n_agents=agents if agents > 1 else None
            )
            inspector.strategy.to(resolved_device)
        else:
            hidden = parse_hidden_layers(hidden_layers) or (10, 5)
            console.print(
                f"[bold green]Inspecting Ad-Hoc Policy:[/bold green] "
                f"[yellow]{policy_type}[/yellow] (features={features}, M={agents})"
            )
            strat = NeuralLocalSearchStrategy(
                policy_type=policy_type,  # type: ignore[arg-type]
                features=features,
                hidden_layers=hidden,
                n_agents=agents,
                device=resolved_device,
            )
            inspector = ModelInspector(strat, n_agents=agents)

        t_feats = Table(
            title=f"1. Model Input Features ({len(inspector.feature_names)} channels)",
            border_style="cyan",
        )
        t_feats.add_column("Channel Name", style="bold yellow")
        t_feats.add_column("Category", style="magenta")
        t_feats.add_column("Valid Range", style="green")
        t_feats.add_column("Formula / Meaning", style="white")
        for info in inspector.feature_infos:
            t_feats.add_row(
                info.name, info.category, f"[{info.min_val}, {info.max_val}]", info.formula
            )
        console.print(t_feats)
        console.print()

        defs = inspector.get_default_feature_vector()
        eval_res = inspector.evaluate_single_action(defs)
        score_style = "bold green" if eval_res.is_positive else "bold red"
        console.print(
            f"[bold]Default Inputs Score (Logit):[/bold] [{score_style}]{eval_res.score:+.4f}[/{score_style}] (Positive: {eval_res.is_positive})"
        )

        if eval_res.linear_breakdown is not None:
            t_lin = Table(
                title="Linear Feature Breakdown (Contribution = w_i * x_i)", border_style="green"
            )
            t_lin.add_column("Feature", style="bold yellow")
            t_lin.add_column("Value x_i", style="white")
            t_lin.add_column("Contribution", style="cyan")
            for k_name, v in eval_res.linear_breakdown.items():
                t_lin.add_row(k_name, f"{defs.get(k_name, 0.0):.3f}", f"{v:+.4f}")
            if eval_res.linear_bias is not None:
                t_lin.add_row("Bias", "1.0", f"{eval_res.linear_bias:+.4f}")
            console.print(t_lin)
            console.print()

        t_sens = Table(
            title="Autograd Feature Saliencies |d(Score)/d(Feature)|", border_style="magenta"
        )
        t_sens.add_column("Feature", style="bold yellow")
        t_sens.add_column("Sensitivity", style="cyan")
        for k_name, v in sorted(
            eval_res.feature_sensitivities.items(), key=lambda x: x[1], reverse=True
        ):
            t_sens.add_row(k_name, f"{v:.4f}")
        console.print(t_sens)
        console.print()

        primary_feat = inspector.feature_names[0]
        curve = inspector.compute_sensitivity_curve(primary_feat, defs, num_points=21)
        console.print(f"[bold cyan]Sensitivity Curve on '{primary_feat}':[/bold cyan]")
        console.print(f"  - Score Range: [{curve.min_score:+.4f}, {curve.max_score:+.4f}]")
        console.print(f"  - Local Gradient dS/dX: {curve.local_gradient:+.4f}")
        console.print(
            f"  - Zero Crossings: {curve.zero_crossings if curve.zero_crossings else 'None'}"
        )
        console.print()

        session = RealNKSession(
            inspector.strategy, n=n, k=k, n_agents=agents, seed=seed, device=resolved_device
        )
        diag = session.evaluate_current_state()
        agent0 = diag["agents"][0]
        console.print(f"[bold cyan]Real NK Landscape (N={n}, K={k}, Seed={seed}):[/bold cyan]")
        console.print(f"  - Current Bitstring: {''.join(str(b) for b in agent0['current_state'])}")
        console.print(f"  - Current Fitness: {agent0['current_fitness']:.4f}")
        console.print(
            f"  - Chosen Move: Bit {agent0['chosen_action']} (Delta: {agent0['chosen_delta']:+.4f})"
        )
        console.print()
        return

    dash_path = Path(__file__).resolve().parents[1] / "vis" / "dashboard.py"
    console.print(
        Panel.fit(
            f"[bold green]Launching NeuroLS Interpretability Dashboard...[/bold green]\n\n"
            f"[cyan]Dashboard URL:[/cyan] http://localhost:{port}\n"
            f"[cyan]Device:[/cyan] {format_device(resolved_device)}\n"
            f"[dim]Press Ctrl+C to stop.[/dim]",
            border_style="green",
        )
    )
    print_device_status(console, resolved_device)
    cmd = [sys.executable, "-m", "streamlit", "run", str(dash_path), "--server.port", str(port)]
    if not browser:
        cmd.extend(["--server.headless", "true"])

    env = dict(os.environ)
    env["NEUROLS_CKPT_DIR"] = str(ckpt_dir.resolve())
    env["NEUROLS_DEVICE"] = str(resolved_device)
    if model is not None:
        env["NEUROLS_MODEL"] = model

    try:
        subprocess.run(cmd, check=True, env=env)
    except KeyboardInterrupt:
        console.print("\n[yellow]Dashboard stopped.[/yellow]")


main = app

if __name__ == "__main__":
    app()
