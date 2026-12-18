"""Experiment campaign, Slurm GPU array, and result collection CLI (`neurols exp ...`)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from neurols.cli.args import DeviceOption, WorkspaceOption
from neurols.experiments.collector import collect_and_compare
from neurols.experiments.executor import execute_job, read_job_status
from neurols.experiments.planner import (
    load_campaign_plan,
    materialize_campaign,
)
from neurols.experiments.schema import generate_template_yaml, load_campaign_yaml
from neurols.experiments.slurm import (
    generate_slurm_scripts,
    get_campaign_status_summary,
    select_pending_job_ids,
    submit_slurm_script,
)
from neurols.storage.naming import resolve_workspace_root, slugify

exp_app = typer.Typer(
    name="exp",
    help="Plan large-scale campaigns, launch Slurm GPU arrays, and collect comparable results.",
)
console = Console()


def _resolve_campaign_dir(target: str | Path, workspace: Path | None = None) -> Path:
    """Resolve either a direct path to a campaign dir or a campaign name in workspace/campaigns."""
    p = Path(target)
    if p.exists():
        return p
    ws_candidate = resolve_workspace_root(workspace) / "campaigns" / str(target)
    if ws_candidate.exists():
        return ws_candidate
    return p


@exp_app.command(name="init")
def exp_init(
    name: str = typer.Argument(..., help="Campaign name (slugified automatically)."),
    preset: str = typer.Option(
        "standard",
        "--preset",
        "-p",
        help="Template preset: 'standard', 'multiagent', or 'architectures'.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Output YAML file path (defaults to '<name>.yaml').",
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite if file already exists."),
) -> None:
    """Generate a ready-to-edit YAML campaign template."""
    clean_name = slugify(name, max_len=64)
    target = out or Path(f"{clean_name}.yaml")
    if target.exists() and not force:
        console.print(
            f"[bold red]✗ File already exists:[/bold red] [yellow]{target}[/yellow] (use --force to overwrite)."
        )
        raise typer.Exit(1)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(generate_template_yaml(preset=preset, name=clean_name), encoding="utf-8")
    console.print(
        Panel.fit(
            f"[bold green]✓ Created campaign YAML template:[/bold green] [cyan]{target}[/cyan]\n"
            f"Preset: [yellow]{preset}[/yellow]\n\n"
            f"Next steps:\n"
            f"  1. Edit [cyan]{target}[/cyan] (problems, budgets, strategies, Slurm settings)\n"
            f"  2. Plan:   [bold]neurols exp plan {target}[/bold]\n"
            f"  3. Slurm:  [bold]neurols exp slurm {clean_name} --submit[/bold]\n"
            f"  4. Report: [bold]neurols exp collect {clean_name}[/bold]",
            border_style="green",
        )
    )


@exp_app.command(name="plan")
def exp_plan(
    config: Path = typer.Argument(..., help="Path to the campaign YAML specification."),
    workspace: WorkspaceOption = None,
) -> None:
    """Validate a campaign YAML, expand all jobs & comparison groups, and write plan.json."""
    try:
        spec = load_campaign_yaml(config)
    except Exception as exc:
        console.print(f"[bold red]✗ Invalid campaign YAML:[/bold red] {exc}")
        raise typer.Exit(1) from exc

    plan, cdir = materialize_campaign(spec, workspace=workspace)

    console.print(
        Panel.fit(
            f"[bold green]✓ Planned Campaign: {plan.campaign_id}[/bold green]\n"
            f"Directory: [cyan]{cdir}[/cyan]\n"
            f"Total Jobs: [bold yellow]{len(plan.jobs)}[/bold yellow] | "
            f"Comparison Groups: [bold cyan]{len(plan.comparison_groups)}[/bold cyan] | "
            f"Scaling Groups: [magenta]{len(plan.scaling_groups)}[/magenta]",
            border_style="green",
        )
    )

    grp_table = Table(title="Planned Comparison Groups (Strictly Comparable)", border_style="cyan")
    grp_table.add_column("Comparison Group Key", style="bold white")
    grp_table.add_column("Jobs", justify="right", style="yellow")
    grp_table.add_column("Strategies", style="cyan")

    for g_key, j_ids in sorted(plan.comparison_groups.items()):
        strat_names = sorted({plan.jobs[i].strategy.name for i in j_ids})
        grp_table.add_row(g_key, str(len(j_ids)), ", ".join(strat_names))
    console.print(grp_table)

    console.print(
        f"\n[dim]Run locally: [bold]neurols exp run {cdir}[/bold]\n"
        f"Generate Slurm array: [bold]neurols exp slurm {cdir}[/bold][/dim]"
    )


@exp_app.command(name="list")
def exp_list(workspace: WorkspaceOption = None) -> None:
    """List all planned campaigns in the workspace."""
    ws = resolve_workspace_root(workspace)
    camp_root = ws / "campaigns"
    if not camp_root.exists():
        console.print(f"[yellow]No campaigns found in '{camp_root.resolve()}'.[/yellow]")
        return

    plan_files = sorted(camp_root.glob("*/plan.json"))
    if not plan_files:
        console.print(f"[yellow]No planned campaigns found in '{camp_root.resolve()}'.[/yellow]")
        return

    table = Table(title=f"NeuroLS Campaigns ({len(plan_files)})", border_style="cyan")
    table.add_column("Campaign ID", style="bold white")
    table.add_column("Jobs", justify="right", style="yellow")
    table.add_column("Done", justify="right", style="green")
    table.add_column("Failed", justify="right", style="red")
    table.add_column("Pending", justify="right", style="dim")
    table.add_column("Groups", justify="right", style="cyan")
    table.add_column("Created", style="dim")

    for pf in plan_files:
        try:
            plan, cdir = load_campaign_plan(pf)
            st = get_campaign_status_summary(plan, cdir)
            cnt = st["counts"]
            table.add_row(
                plan.campaign_id,
                str(len(plan.jobs)),
                str(cnt.get("completed", 0)),
                str(cnt.get("failed", 0)),
                str(cnt.get("pending", 0)),
                str(len(plan.comparison_groups)),
                plan.created_at[:10],
            )
        except Exception:
            continue
    console.print(table)


@exp_app.command(name="run")
def exp_run(
    campaign: str = typer.Argument(..., help="Campaign directory, plan.json, or campaign name."),
    job_id: int | None = typer.Option(None, "--job-id", "-j", help="Run a single job ID (used by Slurm array)."),
    job_range: str | None = typer.Option(
        None, "--job-range", help="Run an inclusive range of job IDs, e.g. '0:15'."
    ),
    only_pending: bool = typer.Option(
        False, "--only-pending", help="Skip jobs already marked completed."
    ),
    force: bool = typer.Option(False, "--force", help="Re-run even if already completed."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print selected jobs without executing."),
    device: DeviceOption = "auto",
    workspace: WorkspaceOption = None,
) -> None:
    """Execute planned campaign jobs locally (or a single job inside a Slurm worker)."""
    cdir = _resolve_campaign_dir(campaign, workspace=workspace)
    try:
        plan, cdir = load_campaign_plan(cdir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✗ {exc}[/bold red]")
        raise typer.Exit(1) from exc

    jobs_by_id = {j.job_id: j for j in plan.jobs}
    if job_id is not None:
        if job_id not in jobs_by_id:
            console.print(f"[bold red]✗ Job ID {job_id} out of range (0..{len(plan.jobs) - 1}).[/bold red]")
            raise typer.Exit(1)
        selected = [jobs_by_id[job_id]]
    elif job_range is not None:
        parts = job_range.split(":")
        if len(parts) != 2:
            raise typer.BadParameter("Expected '--job-range START:END', e.g. '0:10'.")
        start, end = int(parts[0]), int(parts[1])
        selected = [j for j in plan.jobs if start <= j.job_id <= end]
    else:
        selected = list(plan.jobs)

    if only_pending and not force:
        selected = [
            j
            for j in selected
            if read_job_status(cdir, j.job_id).get("status") != "completed"
        ]

    if not selected:
        console.print("[green]✓ No pending jobs to run.[/green]")
        return

    if dry_run:
        tbl = Table(title=f"Dry Run ({len(selected)} jobs)", border_style="yellow")
        tbl.add_column("Job", justify="right", style="yellow")
        tbl.add_column("Run ID", style="bold white")
        tbl.add_column("Group", style="cyan")
        for j in selected:
            tbl.add_row(str(j.job_id), j.run_id, j.comparison_group)
        console.print(tbl)
        return

    # Single job mode (typical inside Slurm array worker)
    if len(selected) == 1:
        job = selected[0]
        console.print(
            f"[bold cyan]Running job {job.job_id}[/bold cyan]: [white]{job.run_id}[/white] "
            f"(group: [dim]{job.comparison_group}[/dim])"
        )
        rec = execute_job(plan, job, cdir, device=device, force=force)
        console.print(
            f"[bold green]✓ Completed job {job.job_id}:[/bold green] "
            f"Mean Best = [bold cyan]{rec.mean_best_fitness:.4f}[/bold cyan] "
            f"(±{rec.std_best_fitness:.4f}) in {rec.metrics.get('elapsed_seconds', 0.0):.2f}s"
        )
        return

    # Multi-job local loop with Rich progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Running {len(selected)} jobs...", total=len(selected))
        failed = 0
        for job in selected:
            progress.update(task, description=f"[cyan]Job {job.job_id}: {job.run_id}")
            try:
                execute_job(plan, job, cdir, device=device, force=force)
            except Exception as exc:
                failed += 1
                console.print(f"[bold red]✗ Job {job.job_id} failed:[/bold red] {exc}")
            progress.advance(task)

    if failed:
        console.print(
            f"[bold yellow]Finished with {failed} failure(s).[/bold yellow] "
            f"Inspect with [bold]neurols exp status {cdir}[/bold]."
        )
        raise typer.Exit(1)
    console.print(
        f"[bold green]✓ All {len(selected)} job(s) completed![/bold green] "
        f"Collect results with [bold]neurols exp collect {cdir}[/bold]."
    )


@exp_app.command(name="slurm")
def exp_slurm(
    campaign: str = typer.Argument(..., help="Campaign directory, plan.json, or campaign name."),
    only_pending: bool = typer.Option(
        False,
        "--only-pending",
        help="Generate array script only for pending/failed jobs (ideal for resubmission).",
    ),
    job_ids: str | None = typer.Option(
        None, "--job-ids", help="Comma-separated list of explicit job IDs to submit (e.g. '0,3,5')."
    ),
    submit: bool = typer.Option(
        False, "--submit", help="Immediately submit the generated script with sbatch."
    ),
    workspace: WorkspaceOption = None,
) -> None:
    """Generate Slurm GPU job array scripts (and optionally submit via sbatch)."""
    cdir = _resolve_campaign_dir(campaign, workspace=workspace)
    try:
        plan, cdir = load_campaign_plan(cdir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✗ {exc}[/bold red]")
        raise typer.Exit(1) from exc

    parsed_ids = (
        [int(x.strip()) for x in job_ids.split(",") if x.strip()] if job_ids is not None else None
    )
    try:
        submit_path, worker_path, selected_ids = generate_slurm_scripts(
            plan,
            cdir,
            job_ids=parsed_ids,
            only_pending=only_pending,
        )
    except ValueError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        return

    console.print(
        Panel.fit(
            f"[bold green]✓ Generated Slurm GPU Array Scripts[/bold green]\n"
            f"Campaign: [cyan]{plan.campaign_id}[/cyan] | Selected Jobs: [yellow]{len(selected_ids)}[/yellow]\n"
            f"Partition: [magenta]{plan.slurm.partition}[/magenta] | GRES: [magenta]{plan.slurm.gres or 'none'}[/magenta] | "
            f"Time: [yellow]{plan.slurm.time}[/yellow] | Max Concurrent: [yellow]{plan.slurm.max_concurrent}[/yellow]\n"
            f"Submit script: [cyan]{submit_path}[/cyan]\n"
            f"Worker script: [dim]{worker_path}[/dim]",
            border_style="green",
        )
    )

    if submit:
        try:
            slurm_id = submit_slurm_script(submit_path)
            console.print(
                f"[bold green]✓ Submitted to Slurm![/bold green] Slurm Job Array ID: [bold cyan]{slurm_id}[/bold cyan]"
            )
        except Exception as exc:
            console.print(f"[bold red]✗ sbatch submission failed:[/bold red] {exc}")
            raise typer.Exit(1) from exc
    else:
        console.print(f"[dim]Submit manually with: [bold]sbatch {submit_path}[/bold][/dim]")


@exp_app.command(name="status")
def exp_status(
    campaign: str = typer.Argument(..., help="Campaign directory, plan.json, or campaign name."),
    workspace: WorkspaceOption = None,
) -> None:
    """Display completion progress per comparison group, failed jobs, and Slurm queue state."""
    cdir = _resolve_campaign_dir(campaign, workspace=workspace)
    try:
        plan, cdir = load_campaign_plan(cdir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]✗ {exc}[/bold red]")
        raise typer.Exit(1) from exc

    st = get_campaign_status_summary(plan, cdir)
    cnt = st["counts"]
    total = st["total_jobs"]
    pct = 100.0 * cnt.get("completed", 0) / max(1, total)

    console.print(
        Panel.fit(
            f"[bold cyan]Campaign Status: {plan.campaign_id}[/bold cyan] ({pct:.1f}% done)\n"
            f"Completed: [bold green]{cnt.get('completed', 0)}[/bold green] | "
            f"Running: [bold yellow]{cnt.get('running', 0)}[/bold yellow] | "
            f"Failed: [bold red]{cnt.get('failed', 0)}[/bold red] | "
            f"Pending: [dim]{cnt.get('pending', 0)}[/dim] | Total: {total}",
            border_style="cyan",
        )
    )

    tbl = Table(title="Progress by Comparison Group", border_style="cyan")
    tbl.add_column("Comparison Group", style="bold white")
    tbl.add_column("Done", justify="right", style="green")
    tbl.add_column("Run", justify="right", style="yellow")
    tbl.add_column("Fail", justify="right", style="red")
    tbl.add_column("Pend", justify="right", style="dim")
    tbl.add_column("Total", justify="right", style="cyan")

    for g_key, g_cnt in sorted(st["by_group"].items()):
        tbl.add_row(
            g_key,
            str(g_cnt["completed"]),
            str(g_cnt["running"]),
            str(g_cnt["failed"]),
            str(g_cnt["pending"]),
            str(g_cnt["total"]),
        )
    console.print(tbl)

    if st["failed_jobs"]:
        f_tbl = Table(title="Failed Jobs", border_style="red")
        f_tbl.add_column("Job ID", justify="right", style="yellow")
        f_tbl.add_column("Run ID", style="white")
        f_tbl.add_column("Error", style="red")
        for fj in st["failed_jobs"][:15]:
            f_tbl.add_row(str(fj["job_id"]), fj["run_id"], fj["error"][:90])
        console.print(f_tbl)
        pending_ids = select_pending_job_ids(plan, cdir, include_failed=True)
        console.print(
            f"[dim]Resubmit {len(pending_ids)} incomplete job(s) with: "
            f"[bold]neurols exp slurm {cdir} --only-pending --submit[/bold][/dim]"
        )

    if st["slurm_queue"]:
        console.print("\n[bold cyan]Active Slurm Queue Entries:[/bold cyan]")
        for line in st["slurm_queue"][:20]:
            console.print(f"  {line}")


@exp_app.command(name="collect")
def exp_collect(
    sources: list[str] = typer.Argument(
        ...,
        help="One or more campaign names/directories or run roots to aggregate & compare.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Output report directory (defaults to '<first_source>/reports' or 'workspace/reports').",
    ),
    plots: bool = typer.Option(True, "--plots/--no-plots", help="Generate comparative plots."),
    latex: bool = typer.Option(True, "--latex/--no-latex", help="Export LaTeX tables (.tex)."),
    markdown: bool = typer.Option(True, "--markdown/--no-markdown", help="Export Markdown tables (.md)."),
    n: int | None = typer.Option(None, "-n", "--n", help="Filter runs by NK dimension N."),
    k: int | None = typer.Option(None, "-k", "--k", help="Filter runs by NK epistasis K."),
    budget: str | None = typer.Option(None, "--budget", help="Filter runs by budget signature (e.g. 'steps100')."),
    agents: int | None = typer.Option(None, "-m", "--agents", help="Filter runs by agent count M."),
    workspace: WorkspaceOption = None,
) -> None:
    """Aggregate completed runs, group strictly comparable conditions, and generate tables + plots."""
    resolved_sources = [_resolve_campaign_dir(s, workspace=workspace) for s in sources]
    if out is not None:
        out_dir = out
    elif len(resolved_sources) == 1 and (resolved_sources[0] / "plan.json").exists():
        out_dir = resolved_sources[0] / "reports"
    else:
        out_dir = resolve_workspace_root(workspace) / "reports"

    report = collect_and_compare(
        sources=resolved_sources,
        output_dir=out_dir,
        generate_plots=plots,
        export_latex=latex,
        export_markdown=markdown,
        filter_n=n,
        filter_k=k,
        filter_budget=budget,
        filter_agents=agents,
    )

    if report.total_runs == 0:
        console.print(
            "[yellow]No completed runs found in the specified source(s).[/yellow]"
        )
        return

    console.print(
        Panel.fit(
            f"[bold green]✓ Collected {report.total_runs} Completed Run(s)[/bold green]\n"
            f"Comparison Groups: [bold cyan]{len(report.groups)}[/bold cyan] | "
            f"Scaling Groups: [magenta]{len(report.scaling_plots)}[/magenta]\n"
            f"Reports Directory: [cyan]{report.output_dir}[/cyan]",
            border_style="green",
        )
    )

    for g_key, grp in sorted(report.groups.items()):
        tbl = Table(
            title=f"Group: {g_key} (paired samples: {grp.n_paired_samples})",
            border_style="green",
        )
        tbl.add_column("Rank", justify="center", style="bold yellow")
        tbl.add_column("Strategy", style="bold white")
        tbl.add_column("Mean Best", justify="right", style="cyan")
        tbl.add_column("Std", justify="right", style="dim")
        tbl.add_column("Avg Rank", justify="right", style="yellow")
        tbl.add_column("1st%", justify="right", style="green")
        tbl.add_column("p vs #1", justify="right", style="dim")
        tbl.add_column("Seeds", justify="right", style="magenta")

        for idx, row in enumerate(grp.summary_rows, 1):
            mr = f"{row['mean_rank']:.2f}" if row.get("mean_rank") is not None else "—"
            fr = (
                f"{100.0 * row['first_place_rate']:.1f}%"
                if row.get("first_place_rate") is not None
                else "—"
            )
            pv = row.get("p_value_vs_best")
            p_str = "ref" if idx == 1 else (f"{pv:.3g}" if pv is not None else "—")
            tbl.add_row(
                str(idx),
                str(row["strategy"]),
                f"{row['mean_best_fitness']:.4f}",
                f"{row['std_best_fitness']:.4f}",
                mr,
                fr,
                p_str,
                str(row["n_seeds"]),
            )
        console.print(tbl)

    console.print(
        f"\n[dim]Exports: [cyan]{out_dir / 'all_runs.csv'}[/cyan] | "
        f"[cyan]{out_dir / 'tables.md'}[/cyan] | [cyan]{out_dir / 'tables.tex'}[/cyan][/dim]"
    )
