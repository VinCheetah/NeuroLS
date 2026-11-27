"""Tests for Typer CLI commands."""

import re

from typer.testing import CliRunner

from neurols.cli.app import app

runner = CliRunner()


def test_cli_help_and_no_legacy_flags() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "NeuroLS" in result.output
    assert "ablation" not in result.output
    assert "inspect-nk" not in result.output

    bench_help = runner.invoke(app, ["benchmark", "--help"])
    assert bench_help.exit_code == 0
    assert not re.search(r"--mode\b", bench_help.output)
    assert "dense" not in bench_help.output
    assert "deepsets" not in bench_help.output


def test_cli_features() -> None:
    result = runner.invoke(app, ["features"])
    assert result.exit_code == 0
    assert "Action-Specific Features" in result.output
    assert "peer_deltas" in result.output
    assert "@basic" in result.output
    assert "invariant" in result.output
    assert "per_action" not in result.output
    assert "dense_neighborhood" not in result.output


def test_cli_run_classical_and_neural() -> None:
    res = runner.invoke(
        app,
        ["run", "-s", "HillClimber", "-n", "12", "-k", "2", "--steps", "15", "--restarts", "2"],
    )
    assert res.exit_code == 0
    assert "Execution Summary" in res.output
    assert "Mean Best Fitness" in res.output

    res_nn = runner.invoke(
        app,
        [
            "run",
            "-s",
            "neural",
            "--policy-type",
            "invariant",
            "-f",
            "@basic,peer_deltas,best_locus",
            "-m",
            "2",
            "-n",
            "10",
            "-k",
            "1",
            "--steps",
            "5",
            "--restarts",
            "2",
        ],
    )
    assert res_nn.exit_code == 0
    assert "Mean Best Fitness" in res_nn.output


def test_cli_run_with_budget_and_time() -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "-s",
            "HillClimber",
            "-n",
            "10",
            "-k",
            "1",
            "--budget",
            "150",
            "--time",
            "5.0",
            "--restarts",
            "2",
        ],
    )
    assert result.exit_code == 0
    assert "Execution Summary" in result.output
    assert "Termination Reason" in result.output
    assert "Total Evaluations" in result.output


def test_cli_benchmark_standard_and_no_plot(tmp_path) -> None:
    out_dir = tmp_path / "bench"
    result = runner.invoke(
        app,
        [
            "benchmark",
            "-n",
            "10",
            "-k",
            "2",
            "--steps",
            "10",
            "--restarts",
            "2",
            "--no-train",
            "--no-explore-sample",
            "--out",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0
    assert "Benchmark Results" in result.output
    assert "HillClimber_M1" in result.output
    assert "FirstImprovement_M1" in result.output
    assert (out_dir / "benchmark_dashboard.png").exists()
    assert (out_dir / "convergence_comparison.png").exists()
    assert (out_dir / "boxplot_comparison.png").exists()
    assert (out_dir / "step_trajectories.png").exists()

    # --no-plot must not generate any PNGs
    no_plot_dir = tmp_path / "bench_noplot"
    res_np = runner.invoke(
        app,
        [
            "benchmark",
            "-n",
            "8",
            "-k",
            "1",
            "--steps",
            "5",
            "--restarts",
            "2",
            "--no-train",
            "--no-plot",
            "--out",
            str(no_plot_dir),
            "-M",
            "name=Net_Delta,policy=linear,features=delta",
            "-M",
            "name=Net_Inv,policy=invariant,features=@basic",
        ],
    )
    assert res_np.exit_code == 0
    assert "Net_Delta" in res_np.output
    assert "Net_Inv" in res_np.output
    assert not list(no_plot_dir.glob("**/*.png"))


def test_cli_benchmark_multi_agent_sweep(tmp_path) -> None:
    out_dir = tmp_path / "bench_sweep"
    result = runner.invoke(
        app,
        [
            "benchmark",
            "-n",
            "8",
            "-k",
            "1",
            "--preset",
            "features",
            "--agents",
            "1,2",
            "--steps",
            "5",
            "--budget",
            "200",
            "-g",
            "1",
            "-p",
            "4",
            "-r",
            "2",
            "--out",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0
    assert "Multi-Agent Study Leaderboard" in result.output
    assert "_M1" in result.output
    assert "_M2" in result.output


def test_cli_train_models_and_explore_workflow(tmp_path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    exp_out = tmp_path / "saved_explore"

    train_res = runner.invoke(
        app,
        [
            "train",
            "--policy-type",
            "mlp",
            "--hidden-layers",
            "8,4",
            "-n",
            "10",
            "-k",
            "1",
            "-g",
            "2",
            "--popsize",
            "4",
            "--eval-restarts",
            "2",
            "--eval-steps",
            "8",
            "--agents",
            "4",
            "--exp-name",
            "test_exp",
            "--model-name",
            "my_net",
            "--ckpt-dir",
            str(ckpt_dir),
            "--no-plot",
        ],
    )
    assert train_res.exit_code == 0
    assert "CMA-ES Generation Progress" in train_res.output
    assert "Training Complete" in train_res.output
    assert (ckpt_dir / "test_exp" / "my_net_M4.json").exists()
    # Ensure no legacy flat cma_checkpoint_gen*.json was created
    assert not list(ckpt_dir.glob("cma_checkpoint_*.json"))

    models_res = runner.invoke(app, ["models", "--ckpt-dir", str(ckpt_dir)])
    assert models_res.exit_code == 0
    assert "my_net_M4" in models_res.output
    assert "Agents (M)" in models_res.output

    inspect_res = runner.invoke(
        app, ["models", "--inspect", "test_exp:my_net_M4", "--ckpt-dir", str(ckpt_dir)]
    )
    assert inspect_res.exit_code == 0
    assert "Model Specifications" in inspect_res.output
    assert "Stopping Conditions" in inspect_res.output

    explore_res = runner.invoke(
        app,
        [
            "explore",
            "-M",
            "test_exp:my_net_M4",
            "-n",
            "10",
            "-k",
            "1",
            "-m",
            "4",
            "--steps",
            "8",
            "--restarts",
            "2",
            "--ckpt-dir",
            str(ckpt_dir),
            "--out",
            str(exp_out),
        ],
    )
    assert explore_res.exit_code == 0
    assert "Target Strategy: my_net_M4" in explore_res.output
    assert (exp_out / "exploration_dashboard.png").exists()

    del_res = runner.invoke(
        app, ["models", "--delete", "test_exp:my_net_M4", "--ckpt-dir", str(ckpt_dir)]
    )
    assert del_res.exit_code == 0
    assert "Deleted model checkpoint" in del_res.output


def test_cli_explore_classical_and_mds(tmp_path) -> None:
    out_dir = tmp_path / "explore_mds"
    res = runner.invoke(
        app,
        [
            "explore",
            "-s",
            "TabuSearch",
            "-n",
            "10",
            "-k",
            "1",
            "--steps",
            "8",
            "--restarts",
            "2",
            "--reduction",
            "mds",
            "--plots",
            "trajectory_2d,move_deltas",
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0
    assert (out_dir / "search_trajectory_2d.png").exists()
    assert (out_dir / "move_deltas.png").exists()
    assert not (out_dir / "action_ranks.png").exists()
    assert (out_dir / "explore_summary.json").exists()
