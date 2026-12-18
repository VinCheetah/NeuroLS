"""Command Line Interface for NeuroLS using Typer and Rich.

Command Structure:
- run        : Execute a single classical, neural, or saved strategy rollout
- train      : Train a neural policy with CMA-ES and save to the centralized Model Store
- benchmark  : Compare strategies locally (single-M or multi-M sweep)
- explore    : In-depth trajectory and behavioral diagnostics
- features   : Browse available neural feature channels, groups, and architectures
- interpret  : Inspect feature sensitivities or launch the Streamlit dashboard
- models     : Manage saved neural strategies (list, show, rename, tag, delete, rebuild-index)
- exp        : Plan YAML campaigns, launch Slurm GPU arrays, monitor status, and collect reports
"""

from __future__ import annotations

import typer

from neurols.cli.cmd_core import register_core_commands
from neurols.cli.cmd_exp import exp_app
from neurols.cli.cmd_models import models_app

app = typer.Typer(
    name="neurols",
    help="NeuroLS: Modular Local Search, Neuroevolution & Slurm Experiment Framework",
    add_completion=True,
    no_args_is_help=True,
)

register_core_commands(app)
app.add_typer(models_app, name="models")
app.add_typer(exp_app, name="exp")

main = app

if __name__ == "__main__":
    app()
