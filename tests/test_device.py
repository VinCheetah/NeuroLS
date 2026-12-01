"""Tests for device auto-detection, GPU/CPU fallback, and device consistency across NeuroLS."""

from __future__ import annotations

import torch
from typer.testing import CliRunner

from neurols.analysis.experiment import ExperimentLogger
from neurols.analysis.interpretability import ModelInspector, RealNKSession
from neurols.cli.app import app
from neurols.core.device import (
    format_device,
    format_device_message,
    get_default_device,
    resolve_device,
)
from neurols.core.group import GroupConfig, GroupContext
from neurols.core.runner import BatchedRunner, TraditionalRunner
from neurols.problems.nk_landscape import MultiNKLandscape, NKLandscape
from neurols.problems.onemax import OneMax
from neurols.strategies.classical import (
    FirstImprovement,
    HillClimber,
    RandomWalk,
    TabuSearch,
)
from neurols.strategies.neural import NeuralLocalSearchStrategy
from neurols.training.cma_es import CMAESOptimizer


def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch) -> None:
    # 1. CUDA available -> selects CUDA
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "Mock NVIDIA GPU")

    dev_cuda = get_default_device()
    assert dev_cuda == torch.device("cuda:0")
    assert resolve_device(None) == torch.device("cuda:0")
    assert resolve_device("auto") == torch.device("cuda:0")
    assert resolve_device("cuda") == torch.device("cuda:0")
    assert "Mock NVIDIA GPU" in format_device(dev_cuda)
    assert "Using device: GPU (cuda:0: Mock NVIDIA GPU)" == format_device_message(dev_cuda)

    # 2. CUDA unavailable, MPS available -> selects MPS
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None:
        monkeypatch.setattr(mps_backend, "is_available", lambda: True)
        dev_mps = get_default_device()
        assert dev_mps == torch.device("mps:0")
        assert resolve_device("auto") == torch.device("mps:0")
        assert "MPS" in format_device_message(dev_mps)
        monkeypatch.setattr(mps_backend, "is_available", lambda: False)

    # 3. No GPU available -> falls back to CPU
    dev_cpu = get_default_device()
    assert dev_cpu == torch.device("cpu")
    assert resolve_device(None) == torch.device("cpu")
    assert resolve_device("auto") == torch.device("cpu")
    assert format_device(dev_cpu) == "CPU"
    assert "CPU" in format_device_message(dev_cpu)
    assert "fallback to CPU" in format_device_message(dev_cpu)


def test_explicit_cpu_override_when_gpu_available(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert resolve_device("cpu") == torch.device("cpu")
    assert format_device_message("cpu") == "Using device: CPU"


def test_components_default_to_resolved_device_and_handle_cross_device_inputs() -> None:
    expected = get_default_device()

    nk = NKLandscape(n=8, k=2, seed=42)
    assert nk.device == expected

    multi = MultiNKLandscape(n_instances=2, n=8, k=2, base_seed=42)
    assert multi.device == expected

    om = OneMax(n=8)
    assert om.device == expected

    # Cross-device generator & moves should never crash
    cpu_gen = torch.Generator(device="cpu").manual_seed(123)
    states = nk.sample_initial_states((3,), generator=cpu_gen)
    assert states.device == expected
    moved = nk.apply_moves(states, torch.tensor([0, 1, 2], device="cpu"))
    assert moved.device == expected

    # GroupContext matches incoming state device safely
    ctx = GroupContext(GroupConfig(n_agents=3, share_info=True), n_instances=1, n_restarts=1)
    assert ctx.device == expected
    cpu_states = torch.zeros((3, 4), dtype=torch.int8, device="cpu")
    cpu_fit = torch.tensor([0.1, 0.2, 0.3], device="cpu")
    metrics = ctx.update(cpu_states, cpu_fit, cpu_fit, cpu_states)
    assert metrics.ranks.device == torch.device("cpu")


def test_runners_strategies_training_and_interpretability_on_default_device() -> None:
    expected = get_default_device()
    problem = NKLandscape(n=10, k=2, seed=7)

    # Runners inherit problem.device when device=None
    for strat in (
        HillClimber(),
        FirstImprovement(order="random", seed=1, state_dependent_deterministic=True),
        RandomWalk(exploration_rate=0.5, seed=2),
        TabuSearch(tenure=3),
        NeuralLocalSearchStrategy(policy_type="mlp", features="@basic", n_agents=1),
    ):
        traj = BatchedRunner(problem=problem, strategy=strat, max_steps=5).run(
            n_restarts=2, seed=11
        )
        assert traj.final_states.device == expected

    trad = TraditionalRunner(problem=problem, strategy=HillClimber())
    assert trad.device == expected
    trad.reset(seed=5)
    rec = trad.step()
    assert rec.current_fitness.device == expected

    # ExperimentLogger & CMAESOptimizer & RealNKSession & ModelInspector
    logger = ExperimentLogger()
    comp = logger.run_comparison(
        experiment_name="device_test",
        problem=problem,
        strategies=[HillClimber(), RandomWalk(seed=3)],
        n_restarts=2,
        max_steps=4,
        seed=42,
    )
    assert comp.trajectories["HillClimber"].best_fitness.device == expected

    neural_strat = NeuralLocalSearchStrategy(policy_type="mlp", features="@basic", n_agents=2)
    opt = CMAESOptimizer(
        strategy=neural_strat,
        problem=problem,
        eval_restarts=2,
        eval_steps=4,
        population_size=4,
        group_config=GroupConfig(n_agents=2),
        seed=42,
    )
    assert opt.device == expected
    res = opt.train(n_generations=1)
    assert res.total_generations == 1

    inspector = ModelInspector(neural_strat, n_agents=2)
    ev = inspector.evaluate_single_action(inspector.get_default_feature_vector())
    assert isinstance(ev.score, float)

    session = RealNKSession(neural_strat, n=8, k=1, n_agents=2, seed=42)
    assert session.device == expected
    diag = session.evaluate_current_state()
    assert len(diag["agents"]) == 2


def test_cli_prints_device_message_and_respects_device_flag(tmp_path) -> None:
    runner = CliRunner()

    run_res = runner.invoke(
        app,
        ["run", "-s", "HillClimber", "-n", "8", "-k", "1", "--steps", "4", "--restarts", "2", "--device", "cpu"],
    )
    assert run_res.exit_code == 0
    assert "Using device: CPU" in run_res.output

    train_res = runner.invoke(
        app,
        [
            "train",
            "-n",
            "8",
            "-k",
            "1",
            "-g",
            "1",
            "--popsize",
            "3",
            "--eval-restarts",
            "2",
            "--eval-steps",
            "4",
            "--ckpt-dir",
            str(tmp_path / "ckpts"),
            "--no-plot",
            "--device",
            "auto",
        ],
    )
    assert train_res.exit_code == 0
    assert "Using device:" in train_res.output

    explore_res = runner.invoke(
        app,
        [
            "explore",
            "-s",
            "HillClimber",
            "-n",
            "8",
            "-k",
            "1",
            "--steps",
            "4",
            "--restarts",
            "2",
            "--no-plot",
            "--device",
            "cpu",
        ],
    )
    assert explore_res.exit_code == 0
    assert "Using device: CPU" in explore_res.output
