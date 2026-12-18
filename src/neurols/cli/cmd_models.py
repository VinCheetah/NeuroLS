"""Model Store CLI subcommands (`neurols models ...`)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from neurols.cli.args import CheckpointDirOption, WorkspaceOption
from neurols.storage.model_store import ModelRecord, ModelStore
from neurols.storage.naming import resolve_workspace_root
from neurols.training.registry import (
    delete_saved_model,
    list_saved_models,
    load_model_checkpoint,
)

models_app = typer.Typer(
    name="models",
    help="Manage trained neural strategies in the centralized Model Store.",
    invoke_without_command=True,
)
console = Console()


def _store(workspace: Path | None) -> ModelStore:
    return ModelStore(resolve_workspace_root(workspace) / "models")


def _print_store_table(records: list[ModelRecord], store_root: Path) -> None:
    if not records:
        console.print(
            Panel.fit(
                f"[yellow]No saved models found in '{store_root.resolve()}'.[/yellow]\n"
                "Train a model with [bold green]neurols train[/bold green] or run a campaign with "
                "[bold green]neurols exp run[/bold green].",
                border_style="yellow",
            )
        )
        return

    table = Table(title=f"NeuroLS Model Store ({len(records)} models)", border_style="cyan")
    table.add_column("Model ID", style="bold white", no_wrap=True)
    table.add_column("Experiment", style="yellow", no_wrap=True)
    table.add_column("Policy", style="cyan")
    table.add_column("Arch", style="dim")
    table.add_column("Problem", style="green", no_wrap=True)
    table.add_column("M", style="magenta", justify="center")
    table.add_column("Best Fit", style="bold green", justify="right")
    table.add_column("Tags", style="blue")
    table.add_column("Date", style="dim")

    for r in records:
        arch = "x".join(str(h) for h in r.hidden_layers) if r.hidden_layers else "—"
        table.add_row(
            r.model_id,
            r.experiment,
            r.policy_type,
            arch,
            r.problem_sig,
            str(r.n_agents),
            f"{r.best_fitness:.4f}",
            ", ".join(r.tags) if r.tags else "—",
            r.created_at[:10],
        )

    console.print(table)
    console.print(
        "\n[dim]Inspect: [bold]neurols models show <model_id>[/bold] | "
        "Explore: [bold]neurols explore -M <model_id>[/bold][/dim]"
    )


def _print_legacy_models(
    ckpt_dir: Path,
    experiment: str | None,
    inspect: str | None,
    delete: str | None,
) -> None:
    """Handle legacy JSON checkpoint operations when ``--ckpt-dir`` is passed."""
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
            raise typer.Exit(1) from exc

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
        console.print(table)
        return

    saved_list = list_saved_models(base_dir=ckpt_dir, experiment_name=experiment)
    if not saved_list:
        console.print(
            Panel.fit(
                f"[yellow]No saved models found in '{ckpt_dir.resolve()}'.[/yellow]",
                border_style="yellow",
            )
        )
        return

    table = Table(title="Legacy Registered Neural Models", border_style="cyan")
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


@models_app.callback()
def models_callback(
    ctx: typer.Context,
    workspace: WorkspaceOption = None,
    ckpt_dir: CheckpointDirOption = None,
    experiment: str | None = typer.Option(None, "--experiment", "-e", help="Filter by experiment."),
    inspect: str | None = typer.Option(None, "--inspect", "-i", help="Inspect a saved model."),
    delete: str | None = typer.Option(None, "--delete", help="Delete a saved model."),
) -> None:
    """List, inspect, tag, rename, or delete saved neural strategies."""
    if ctx.invoked_subcommand is not None:
        return

    if ckpt_dir is not None:
        _print_legacy_models(ckpt_dir, experiment, inspect, delete)
        return

    store = _store(workspace)
    if delete is not None:
        if store.delete(delete):
            console.print(f"[bold green]✓ Deleted model:[/bold green] [red]{delete}[/red]")
        else:
            console.print(f"[bold red]✗ Model not found:[/bold red] [yellow]{delete}[/yellow]")
        return

    if inspect is not None:
        show_model(query=inspect, workspace=workspace)
        return

    records = store.list(experiment=experiment)
    _print_store_table(records, store.root)


@models_app.command(name="list")
def list_models(
    workspace: WorkspaceOption = None,
    experiment: str | None = typer.Option(None, "--experiment", "-e", help="Filter by experiment/campaign."),
    policy: str | None = typer.Option(None, "--policy", help="Filter by policy type (linear, mlp, invariant)."),
    n: int | None = typer.Option(None, "-n", "--n", help="Filter by NK dimension N."),
    k: int | None = typer.Option(None, "-k", "--k", help="Filter by NK epistasis K."),
    agents: int | None = typer.Option(None, "-m", "--agents", help="Filter by agent count M."),
    tag: str | None = typer.Option(None, "--tag", "-t", help="Filter by tag."),
    search: str | None = typer.Option(None, "--search", "-q", help="Substring search across ID, features, tags."),
) -> None:
    """List and filter saved neural models in the centralized Model Store."""
    store = _store(workspace)
    records = store.list(
        experiment=experiment,
        policy_type=policy,
        n=n,
        k=k,
        n_agents=agents,
        tag=tag,
        search=search,
    )
    _print_store_table(records, store.root)


@models_app.command(name="show")
def show_model(
    query: str = typer.Argument(..., help="Model ID or unique prefix."),
    workspace: WorkspaceOption = None,
) -> None:
    """Display full metadata, architecture, features, and metrics for a saved model."""
    store = _store(workspace)
    try:
        rec = store.get(query)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✗ {exc}[/bold red]")
        raise typer.Exit(1) from exc

    console.print(
        Panel.fit(
            f"[bold cyan]Model: {rec.model_id}[/bold cyan]\n"
            f"Experiment: [yellow]{rec.experiment}[/yellow] | Created: [dim]{rec.created_at}[/dim]\n"
            f"Directory: [cyan]{rec.model_dir}[/cyan]",
            border_style="cyan",
        )
    )
    table = Table(title="Model Specifications", border_style="cyan")
    table.add_column("Property", style="bold white")
    table.add_column("Value", style="cyan")
    table.add_row("Policy Architecture", rec.policy_type)
    table.add_row("Hidden Layers", str(rec.hidden_layers) if rec.hidden_layers else "None")
    table.add_row("Input Features", rec.features_summary)
    table.add_row("Problem Signature", rec.problem_sig)
    table.add_row("Agent Count (M)", f"{rec.n_agents} (share_info={rec.share_info})")
    table.add_row("Total Parameters", f"{rec.num_parameters:,}")
    table.add_row("Best Training Fitness", f"{rec.best_fitness:.4f}")
    table.add_row("Tags", ", ".join(rec.tags) if rec.tags else "None")
    table.add_row(
        "Training Config",
        json.dumps(rec.training_config, sort_keys=True) if rec.training_config else "None",
    )
    console.print(table)


@models_app.command(name="delete")
def delete_model(
    query: str = typer.Argument(..., help="Model ID or unique prefix to delete."),
    workspace: WorkspaceOption = None,
) -> None:
    """Delete a model from the centralized Model Store."""
    store = _store(workspace)
    if store.delete(query):
        console.print(f"[bold green]✓ Deleted model:[/bold green] [red]{query}[/red]")
    else:
        console.print(f"[bold red]✗ Model not found:[/bold red] [yellow]{query}[/yellow]")
        raise typer.Exit(1)


@models_app.command(name="rename")
def rename_model(
    query: str = typer.Argument(..., help="Current model ID or unique prefix."),
    new_id: str = typer.Argument(..., help="New clean model ID."),
    workspace: WorkspaceOption = None,
) -> None:
    """Rename a saved model in the Model Store."""
    store = _store(workspace)
    try:
        rec = store.rename(query, new_id)
    except Exception as exc:
        console.print(f"[bold red]✗ Rename failed:[/bold red] {exc}")
        raise typer.Exit(1) from exc
    console.print(
        f"[bold green]✓ Renamed model:[/bold green] [dim]{query}[/dim] → [bold cyan]{rec.model_id}[/bold cyan]"
    )


@models_app.command(name="tag")
def tag_model(
    query: str = typer.Argument(..., help="Model ID or unique prefix."),
    add: list[str] | None = typer.Option(None, "--add", "-a", help="Tag(s) to add (repeatable)."),
    remove: list[str] | None = typer.Option(None, "--remove", "-r", help="Tag(s) to remove (repeatable)."),
    workspace: WorkspaceOption = None,
) -> None:
    """Add or remove tags on a saved model."""
    store = _store(workspace)
    try:
        rec = store.tag(query, add=add, remove=remove)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✗ {exc}[/bold red]")
        raise typer.Exit(1) from exc
    console.print(
        f"[bold green]✓ Updated tags for {rec.model_id}:[/bold green] "
        f"[cyan]{', '.join(rec.tags) if rec.tags else '(none)'}[/cyan]"
    )


@models_app.command(name="rebuild-index")
def rebuild_index_cmd(workspace: WorkspaceOption = None) -> None:
    """Rebuild ``models/index.json`` by scanning all saved manifests (useful after Slurm runs)."""
    store = _store(workspace)
    count = store.rebuild_index()
    console.print(
        f"[bold green]✓ Rebuilt ModelStore index:[/bold green] [cyan]{count}[/cyan] model(s) indexed in [dim]{store.index_path}[/dim]"
    )
