"""Shared Typer CLI option definitions for NeuroLS."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

StrategyOption = Annotated[
    str,
    typer.Option(
        "--strategy",
        "-s",
        help="Strategy name (classical or 'neural').",
    ),
]

StrategiesOption = Annotated[
    list[str] | None,
    typer.Option(
        "--strategy",
        "-s",
        help="Strategies to benchmark (repeat for multiple).",
    ),
]

ModelOption = Annotated[
    str | None,
    typer.Option(
        "--model",
        "-M",
        help="Saved checkpoint ('exp:model', 'path.json') or inline spec.",
    ),
]

ModelsOption = Annotated[
    list[str] | None,
    typer.Option(
        "--model",
        "-M",
        help="Model specs (e.g. 'name=Net,policy=mlp,features=@basic') or saved checkpoints.",
    ),
]

PolicyTypeOption = Annotated[
    str,
    typer.Option(
        "--policy-type",
        help="Neural policy architecture: 'linear', 'mlp', or 'invariant'.",
    ),
]

HiddenLayersOption = Annotated[
    str,
    typer.Option(
        "--hidden-layers",
        help="Comma-separated hidden layer sizes for mlp/invariant policies (e.g. '10,5').",
    ),
]

FeaturesOption = Annotated[
    str | None,
    typer.Option(
        "--features",
        "-f",
        help="Feature channels or group keywords (e.g. '@basic,peer_deltas', '@all').",
    ),
]

MemoryHorizonOption = Annotated[
    int | None,
    typer.Option(
        "--memory-horizon",
        help="Horizon H for per-action memory features ('tabu', 'tabu_history'). Defaults to max(1, N // 4).",
        min=1,
    ),
]

NOption = Annotated[
    int,
    typer.Option(
        "--n",
        "-n",
        "--N",
        "-N",
        help="Number of loci (bits) in the NK landscape.",
        min=1,
    ),
]

KOption = Annotated[
    int,
    typer.Option(
        "--k",
        "-k",
        "--K",
        "-K",
        help="Number of epistatic interactions per locus in the NK landscape.",
        min=0,
    ),
]

TopologyOption = Annotated[
    str,
    typer.Option(
        "--topology",
        help="NK interaction topology ('adjacent' or 'random').",
    ),
]

NbRestartsOption = Annotated[
    int,
    typer.Option(
        "--restarts",
        "--nb-restarts",
        "-r",
        help="Number of independent restarts.",
        min=1,
    ),
]

PopulationSizeOption = Annotated[
    int,
    typer.Option(
        "--popsize",
        "--population-size",
        "-p",
        help="CMA-ES population size per generation.",
        min=1,
    ),
]

NbAgentsOption = Annotated[
    int,
    typer.Option(
        "--agents",
        "--nb-agents",
        "-m",
        help="Number of agents per group (1 for single-agent).",
        min=1,
    ),
]

SharedInfoOption = Annotated[
    bool,
    typer.Option(
        "--shared-info/--no-shared-info",
        help="Whether agents share peer information within a group.",
    ),
]

SeedOption = Annotated[
    int,
    typer.Option(
        "--seed",
        help="Random seed for reproducibility.",
    ),
]

NbGenerationsOption = Annotated[
    int,
    typer.Option(
        "--generations",
        "-g",
        help="Number of CMA-ES generations.",
        min=1,
    ),
]

Sigma0Option = Annotated[
    float,
    typer.Option(
        "--sigma0",
        help="Initial CMA-ES mutation step size.",
        min=0.01,
        max=5.0,
    ),
]

EvalRestartsOption = Annotated[
    int,
    typer.Option(
        "--eval-restarts",
        help="Restarts per candidate during training evaluation.",
        min=1,
    ),
]

EvalStepsOption = Annotated[
    int,
    typer.Option(
        "--eval-steps",
        help="Search steps per rollout during training evaluation.",
        min=1,
    ),
]

PlotOption = Annotated[
    bool,
    typer.Option(
        "--plot/--no-plot",
        help="Whether to generate and save plots.",
    ),
]

PlotsOption = Annotated[
    str | None,
    typer.Option(
        "--plots",
        help="Plot names or keywords ('@default', '@all', '@benchmark', '@explore').",
    ),
]

TrainingOption = Annotated[
    bool,
    typer.Option(
        "--train/--no-train",
        help="Whether to train neural policies with CMA-ES before evaluation.",
    ),
]

OutputDirOption = Annotated[
    Path,
    typer.Option(
        "--out",
        "--output-dir",
        "-o",
        help="Output directory for results and plots.",
    ),
]

CheckpointDirOption = Annotated[
    Path | None,
    typer.Option(
        "--ckpt-dir",
        help="Legacy checkpoint directory (if set, uses legacy JSON checkpoints instead of workspace/models).",
    ),
]

WorkspaceOption = Annotated[
    Path | None,
    typer.Option(
        "--workspace",
        "-w",
        help="NeuroLS workspace root directory (default: ./workspace or $NEUROLS_WORKSPACE).",
    ),
]

NbIterationsOption = Annotated[
    int | None,
    typer.Option(
        "--steps",
        "--nb-iterations",
        "-t",
        help="Maximum search steps.",
        min=1,
    ),
]

NbBudgetOption = Annotated[
    int | None,
    typer.Option(
        "--budget",
        "--nb-budget",
        "-b",
        help="Maximum function evaluation budget.",
        min=1,
    ),
]

NbTimeOption = Annotated[
    float | None,
    typer.Option(
        "--time",
        "--nb-time",
        help="Maximum wall-clock time limit in seconds.",
        min=0.01,
    ),
]

DeviceOption = Annotated[
    str,
    typer.Option(
        "--device",
        "-d",
        help="Computation device ('auto', 'cuda', 'mps', or 'cpu'). Uses GPU by default if available, else CPU.",
    ),
]
