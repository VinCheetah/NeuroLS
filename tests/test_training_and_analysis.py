"""Tests for CMA-ES neuroevolution training, model registry, metrics, and plotting."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from neurols.analysis.experiment import ExperimentLogger
from neurols.analysis.interpretability import compute_feature_sensitivities, explain_decision
from neurols.analysis.plotting import (
    plot_convergence_curves,
    plot_final_fitness_boxplots,
    project_2d_mds,
    project_2d_pca,
    resolve_plot_names,
)
from neurols.problems.nk_landscape import NKLandscape
from neurols.strategies.classical import HillClimber, TabuSearch
from neurols.strategies.neural import NeuralLocalSearchStrategy
from neurols.training.base import GenerationRecord, TrainResult
from neurols.training.cma_es import CMAESOptimizer
from neurols.training.registry import (
    ModelManifest,
    delete_saved_model,
    list_saved_models,
    load_model_checkpoint,
    save_model_checkpoint,
)


def test_cma_es_optimization_run() -> None:
    problem = NKLandscape(n=10, k=2, seed=123)
    strategy = NeuralLocalSearchStrategy(policy_type="linear", max_steps=20)

    optimizer = CMAESOptimizer(
        strategy=strategy,
        problem=problem,
        eval_restarts=4,
        eval_steps=15,
        population_size=6,
        sigma0=0.3,
        seed=42,
    )

    result = optimizer.train(n_generations=2)
    assert result.total_generations == 2
    assert len(result.history) == 2
    assert len(result.best_weights) == strategy.policy.num_parameters
    assert result.best_fitness >= 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        save_file = Path(tmpdir) / "test_result.json"
        result.save(save_file)
        loaded = result.load(save_file)
        assert loaded.best_fitness == result.best_fitness
        np.testing.assert_allclose(loaded.best_weights, result.best_weights)


def test_experiment_comparison_and_plotting() -> None:
    problem = NKLandscape(n=12, k=2, seed=456)
    logger = ExperimentLogger()
    comp_result = logger.run_comparison(
        experiment_name="test_cmp",
        problem=problem,
        strategies=[HillClimber(), TabuSearch(tenure=4)],
        n_restarts=4,
        max_steps=15,
    )

    assert len(comp_result.trajectories) == 2
    assert len(comp_result.summary_table) == 2

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        p1 = plot_convergence_curves(comp_result.trajectories, tmp_path / "conv.png")
        p2 = plot_final_fitness_boxplots(comp_result.trajectories, tmp_path / "box.png")
        assert p1.exists()
        assert p2.exists()


def test_interpretability_and_saliency() -> None:
    problem = NKLandscape(n=10, k=2, seed=789)
    strat = NeuralLocalSearchStrategy(policy_type="linear")
    states = problem.sample_initial_states((2,))

    exp = explain_decision(strat, states, problem)
    assert exp["chosen_move"] >= 0
    assert "features_of_chosen_move" in exp

    sens = compute_feature_sensitivities(strat, states, problem)
    assert len(sens) == strat.feature_config.get_num_features(strat.n_agents)
    assert all(v >= 0 for v in sens.values())


def test_model_registry_reproducibility_and_validation(tmp_path) -> None:
    strat = NeuralLocalSearchStrategy(
        policy_type="mlp",
        features="@basic",
        hidden_layers=(12, 6),
    )
    weights = np.random.randn(strat.policy.num_parameters).astype(np.float32)
    strat.set_weights_vector(weights)

    train_res = TrainResult(
        best_weights=weights,
        best_fitness=0.8123,
        history=[
            GenerationRecord(
                generation=0,
                best_fitness=0.8123,
                gen_best_fitness=0.8123,
                gen_mean_fitness=0.71,
                gen_std_fitness=0.05,
                sigma=0.5,
                elapsed_time=0.2,
            )
        ],
        total_generations=1,
        total_evaluations=10,
        total_time_seconds=0.2,
    )

    saved_file = save_model_checkpoint(
        strategy=strat,
        train_result=train_res,
        experiment_name="repro_exp",
        model_name="repro_model",
        problem_config={"n": 16, "k": 2},
        base_dir=tmp_path,
    )
    assert saved_file.exists()

    models = list_saved_models(base_dir=tmp_path)
    assert len(models) == 1
    assert models[0].model_name == "repro_model"
    assert models[0].experiment_name == "repro_exp"

    loaded_strat, manifest = load_model_checkpoint("repro_exp:repro_model", base_dir=tmp_path)
    assert loaded_strat.name == "repro_model"
    assert loaded_strat.policy_type == "mlp"
    assert loaded_strat.hidden_layers == (12, 6)
    assert manifest.best_fitness == pytest.approx(0.8123)
    np.testing.assert_allclose(loaded_strat.get_weights_vector(), weights, atol=1e-5)

    assert delete_saved_model("repro_exp:repro_model", base_dir=tmp_path) is True
    assert list_saved_models(base_dir=tmp_path) == []

    # Legacy flat dict without strategy_config must be rejected cleanly
    with pytest.raises(ValueError, match="Invalid model manifest format"):
        ModelManifest.from_dict({"best_weights": [1.0, 2.0], "best_fitness": 0.5})


def test_plot_selector_and_projections() -> None:
    explore_plots = resolve_plot_names("@explore")
    assert {"exploration_dashboard", "trajectory_2d", "bitstring_evolution"}.issubset(explore_plots)

    bench_plots = resolve_plot_names("@benchmark")
    assert {"dashboard", "convergence"}.issubset(bench_plots)

    custom_plots = resolve_plot_names("trajectory_2d,action_ranks,-move_deltas", context="explore")
    assert custom_plots == ["trajectory_2d", "action_ranks"]

    bitstrings = np.random.randint(0, 2, size=(20, 16))
    assert project_2d_pca(bitstrings).shape == (20, 2)
    assert project_2d_mds(bitstrings).shape == (20, 2)


def test_cma_es_reproducible_and_monotonic_argmax() -> None:
    """Verify CMA-ES with argmax action selection and random init is reproducible and monotonic."""
    import torch

    problem = NKLandscape(n=14, k=3, seed=101)
    torch.manual_seed(7)
    strat1 = NeuralLocalSearchStrategy(
        policy_type="mlp",
        features="ranked_delta",
        max_steps=30,
        seed=42,
    )
    torch.manual_seed(7)
    strat2 = NeuralLocalSearchStrategy(
        policy_type="mlp",
        features="ranked_delta",
        max_steps=30,
        seed=42,
    )
    assert strat1.is_deterministic and strat2.is_deterministic

    opt1 = CMAESOptimizer(
        strategy=strat1,
        problem=problem,
        eval_restarts=4,
        eval_steps=25,
        population_size=8,
        sigma0=0.5,
        seed=42,
    )
    opt2 = CMAESOptimizer(
        strategy=strat2,
        problem=problem,
        eval_restarts=4,
        eval_steps=25,
        population_size=8,
        sigma0=0.5,
        seed=42,
    )

    res1 = opt1.train(n_generations=4)
    res2 = opt2.train(n_generations=4)

    # Strict reproducibility across identical seeds even in stochastic 'sample' mode
    assert res1.best_fitness == res2.best_fitness
    np.testing.assert_allclose(res1.best_weights, res2.best_weights)

    # Monotonic validation-based best_fitness tracking and non-zero population variance
    bests = [r.best_fitness for r in res1.history]
    assert all(bests[i] <= bests[i + 1] + 1e-12 for i in range(len(bests) - 1))
    assert any(r.gen_std_fitness > 0.0 for r in res1.history)


def test_stagnation_counter_updates_after_reset() -> None:
    """Verify NeuralLocalSearchStrategy updates stagnation_counter properly after reset()."""
    import torch

    strat = NeuralLocalSearchStrategy(
        policy_type="linear",
        features="@basic,stagnation_ratio",
        max_steps=10,
    )
    strat.reset(batch_size=2, device=torch.device("cpu"), seed=1)

    states = torch.zeros((2, 6), dtype=torch.int8)
    deltas = torch.tensor(
        [
            [0.1, -0.1, -0.2, -0.3, -0.4, -0.5],
            [0.2, -0.1, -0.2, -0.3, -0.4, -0.5],
        ],
        dtype=torch.float32,
    )
    curr = torch.tensor([0.5, 0.5])
    best = torch.tensor([0.5, 0.5])

    res0 = strat.select_move(states, deltas, curr, best, step=0)
    assert res0.metadata["stagnation"].tolist() == [0, 0]

    best1 = torch.tensor([0.5, 0.6])
    res1 = strat.select_move(states, deltas, curr, best1, step=1)
    assert res1.metadata["stagnation"].tolist() == [1, 0]

    res2 = strat.select_move(states, deltas, curr, best1, step=2)
    assert res2.metadata["stagnation"].tolist() == [2, 1]


def test_single_agent_skips_multiagent_plots_and_diversity(tmp_path) -> None:
    """Verify M=1 runs skip multi-agent plots even when '@all' is requested."""
    from neurols.cli.helpers import save_benchmark_plots, save_exploration_plots
    from neurols.core.group import GroupConfig
    from neurols.core.runner import BatchedRunner

    problem = NKLandscape(n=10, k=2, seed=11)
    runner = BatchedRunner(
        problem=problem,
        strategy=HillClimber(),
        max_steps=8,
        group_config=GroupConfig(n_agents=1),
        record_history=True,
        record_states=True,
    )
    traj = runner.run(n_restarts=1, seed=11)
    assert traj.diversity_history == []
    assert traj.get_n_agents() == 1
    states_mat = traj.get_states_matrix(agent_idx=0)
    assert len(states_mat) == len(traj.step_history) + 1
    np.testing.assert_array_equal(states_mat[0], traj.initial_states[0].cpu().numpy())
    np.testing.assert_array_equal(states_mat[-1], traj.final_states[0].cpu().numpy())

    exp_dir = tmp_path / "exp_m1"
    generated_exp = save_exploration_plots(
        trajectory=traj,
        output_dir=exp_dir,
        title_prefix="HC",
        n_agents=1,
        plots_spec="@all",
    )
    assert "exploration_dashboard" in generated_exp
    assert "diversity" not in generated_exp
    assert not (exp_dir / "diversity_dynamics.png").exists()
    assert not (exp_dir / "multiagent_dashboard.png").exists()
    assert not (exp_dir / "multiagent_consensus.png").exists()

    bench_dir = tmp_path / "bench_m1"
    generated_bench = save_benchmark_plots(
        trajectories={"HC_M1": traj},
        summary_table=[{"strategy": "HC_M1", "mean_best_fitness": float(traj.best_fitness.mean())}],
        output_dir=bench_dir,
        n=10,
        k=2,
        n_agents=1,
        plots_spec="@all",
    )
    assert "dashboard" in generated_bench
    assert "diversity" not in generated_bench
    assert not (bench_dir / "diversity_dynamics.png").exists()
    assert not (bench_dir / "multiagent_dashboard.png").exists()


def test_multiagent_explore_and_training_plots(tmp_path) -> None:
    """Verify M>1 exploration plots and rich training diagnostics/plots work cleanly."""
    from neurols.analysis.plotting import (
        plot_multiagent_consensus,
        plot_multiagent_trajectory_2d,
        plot_neural_feature_importance,
        plot_training_convergence,
    )
    from neurols.cli.helpers import save_exploration_plots
    from neurols.core.group import GroupConfig
    from neurols.core.runner import BatchedRunner

    problem = NKLandscape(n=10, k=2, seed=22)
    runner = BatchedRunner(
        problem=problem,
        strategy=TabuSearch(tenure=3),
        max_steps=10,
        group_config=GroupConfig(n_agents=3, share_info=True),
        record_history=True,
        record_states=True,
    )
    traj = runner.run(n_restarts=1, seed=22)
    assert traj.get_n_agents() == 3
    assert len(traj.diversity_history) == len(traj.step_history)
    assert traj.get_all_agents_states_matrix(3).shape == (3, len(traj.step_history) + 1, 10)

    exp_dir = tmp_path / "exp_m3"
    generated = save_exploration_plots(
        trajectory=traj,
        output_dir=exp_dir,
        title_prefix="Tabu",
        n_agents=3,
    )
    for expected in (
        "exploration_dashboard",
        "trajectory_2d",
        "multiagent_dashboard",
        "multiagent_consensus",
        "multiagent_dispersion",
        "diversity",
    ):
        assert expected in generated

    assert (exp_dir / "multiagent_consensus.png").exists()
    assert (exp_dir / "multiagent_dashboard.png").exists()
    assert (exp_dir / "search_trajectory_2d.png").exists()

    p_traj2d = plot_multiagent_trajectory_2d(traj, tmp_path / "joint2d.png", n_agents=3, method="mds")
    p_cons = plot_multiagent_consensus(traj, tmp_path / "cons.png", n_agents=3)
    assert p_traj2d.exists()
    assert p_cons.exists()

    # Training metadata + plots (MLP autograd sensitivity + baseline)
    mlp_strat = NeuralLocalSearchStrategy(policy_type="mlp", hidden_layers=(6, 3), max_steps=10)
    opt = CMAESOptimizer(
        strategy=mlp_strat,
        problem=problem,
        eval_restarts=2,
        eval_steps=8,
        population_size=4,
        sigma0=0.4,
        seed=42,
    )
    train_res = opt.train(n_generations=2)
    assert "initial_fitness" in train_res.history[0].metadata
    assert "gen_min_fitness" in train_res.history[0].metadata
    assert "total_evaluations" in train_res.history[-1].metadata

    p_train = plot_training_convergence(
        train_res.history, tmp_path / "train.png", baseline_fitness=0.7
    )
    p_imp = plot_neural_feature_importance(mlp_strat, tmp_path / "imp.png", problem=problem)
    assert p_train.exists()
    assert p_imp.exists()
