"""Regression tests for code logic fixes, paired comparison rankings, MDS, and interpretability."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurols.analysis.experiment import ExperimentLogger
from neurols.analysis.interpretability import (
    ModelInspector,
    RealNKSession,
    compute_feature_sensitivities,
)
from neurols.analysis.metrics import (
    bootstrap_ci,
    compute_paired_rankings,
    summarize_trajectory,
    wilcoxon_signed_rank_test,
)
from neurols.analysis.plotting import _project_2d_mds_with_var
from neurols.core.runner import BatchedRunner
from neurols.problems.nk_landscape import MultiNKLandscape, NKLandscape
from neurols.strategies.classical import HillClimber, RandomWalk, TabuSearch
from neurols.strategies.neural import (
    InvariantNNet,
    LinearScorer,
    NeuralLocalSearchStrategy,
    compute_normalized_ranks,
)
from neurols.training.cma_es import CMAESOptimizer
from neurols.types import StoppingCriteria, TerminationReason


def test_tabu_search_exact_tenure_no_off_by_one() -> None:
    """With tenure=1, a bit flipped at step 0 must be tabu at step 1 and allowed at step 2."""
    tabu = TabuSearch(tenure=1, aspiration=False)
    tabu.reset(batch_size=1, device=torch.device("cpu"))

    states = torch.zeros((1, 3), dtype=torch.int8)
    deltas = torch.tensor([[0.5, 0.2, -0.1]], dtype=torch.float32)
    fit = torch.tensor([0.5], dtype=torch.float32)

    # Step 0: picks bit 0 (delta=0.5), expiration = 0 + 1 = 1
    res0 = tabu.select_move(states, deltas, fit, fit, step=0)
    assert res0.chosen_moves.item() == 0

    # Step 1: bit 0 must be tabu (1 >= 1), so picks bit 1 (delta=0.2)
    res1 = tabu.select_move(states, deltas, fit, fit, step=1)
    assert res1.chosen_moves.item() == 1

    # Step 2: bit 0 is now free (1 < 2), bit 1 is tabu (2 >= 2) -> picks bit 0
    res2 = tabu.select_move(states, deltas, fit, fit, step=2)
    assert res2.chosen_moves.item() == 0


def test_runner_per_group_budget_and_monotonic_best_history() -> None:
    """Budget stopping must be per group (independent of n_restarts) and best history monotonic."""
    problem = NKLandscape(n=10, k=2, seed=7)
    strat = RandomWalk(exploration_rate=1.0, seed=7)

    crit = StoppingCriteria(max_steps=100, max_evaluations=31)
    traj_1 = BatchedRunner(problem=problem, strategy=strat, stopping_criteria=crit).run(
        n_restarts=1, seed=7
    )
    traj_8 = BatchedRunner(problem=problem, strategy=strat, stopping_criteria=crit).run(
        n_restarts=8, seed=7
    )

    assert traj_1.termination_reason == TerminationReason.EVALUATION_BUDGET
    assert traj_8.termination_reason == TerminationReason.EVALUATION_BUDGET
    # Same steps taken per restart regardless of n_restarts
    assert traj_1.steps_taken.max().item() == traj_8.steps_taken.max().item()
    assert traj_1.evaluations_per_group == traj_8.evaluations_per_group

    # mean_best_fitness_history must be monotonically non-decreasing
    hist = traj_8.mean_best_fitness_history
    assert len(hist) == int(traj_8.steps_taken.max().item()) + 1
    assert all(hist[i] <= hist[i + 1] + 1e-12 for i in range(len(hist) - 1))

    # AUC in summarize_trajectory uses anytime best-so-far curve
    summary = summarize_trajectory(traj_8)
    assert summary["auc_fitness"] >= hist[0]
    assert summary["ci95_low"] <= summary["mean_best_fitness"] <= summary["ci95_high"]


def test_normalized_ranks_exact_zero_handling() -> None:
    """Neutral moves (delta == 0.0) must map to exactly 0.0."""
    deltas = torch.tensor([[-0.4, -0.1, 0.0, 0.0, 0.2, 0.6]], dtype=torch.float32)
    ranks = compute_normalized_ranks(deltas)
    assert ranks[0, 0].item() == pytest.approx(-1.0)
    assert ranks[0, 1].item() == pytest.approx(-0.5)
    assert ranks[0, 2].item() == pytest.approx(0.0)
    assert ranks[0, 3].item() == pytest.approx(0.0)
    assert ranks[0, 4].item() == pytest.approx(0.5)
    assert ranks[0, 5].item() == pytest.approx(1.0)


def test_linear_scorer_bias_free_and_constant_features() -> None:
    """LinearScorer omits dead bias, supports legacy vectors, and zeros constant features."""
    lin = LinearScorer(num_features=3)
    assert lin.num_parameters == 3
    assert lin.linear.bias is None

    # Legacy 4-element vector (3 weights + 1 trailing bias) loads cleanly
    lin.set_flat_weights(np.array([2.0, -2.0, 5.0, 99.0], dtype=np.float32))
    norm_w = lin.get_normalized_feature_weights(["delta", "ranked_delta", "stagnation_ratio"])
    assert norm_w["stagnation_ratio"] == 0.0
    assert norm_w["delta"] == pytest.approx(0.5)
    assert norm_w["ranked_delta"] == pytest.approx(-0.5)


def test_invariant_nnet_no_final_mean_module_and_balanced_rescale() -> None:
    """InvariantNNet final layer is plain linear without bias/mean_module."""
    net = InvariantNNet(num_features=3, hidden_layers=(6, 4), remix=True, rescale=True)
    last_layer = net.layers[-1]
    assert isinstance(last_layer, torch.nn.Linear)
    assert last_layer.bias is None
    assert not hasattr(last_layer, "_mean_module")


def test_cma_es_preserves_x0_and_supports_multi_nk() -> None:
    """CMAESOptimizer must initialize best_fitness from x0 and support MultiNKLandscape."""
    multi_prob = MultiNKLandscape(n_instances=3, n=10, k=2, base_seed=11)
    strat = NeuralLocalSearchStrategy(policy_type="linear", features="@basic", max_steps=10)
    opt = CMAESOptimizer(
        strategy=strat,
        problem=multi_prob,
        eval_restarts=2,
        eval_steps=8,
        population_size=4,
        sigma0=0.3,
        seed=42,
    )
    assert opt.best_fitness == pytest.approx(opt.initial_fitness)
    res = opt.train(n_generations=2)
    assert res.best_fitness >= opt.initial_fitness


def test_real_nk_session_evaluate_is_readonly() -> None:
    """Calling evaluate_current_state() repeatedly must not mutate stagnation_counter."""
    strat = NeuralLocalSearchStrategy(policy_type="linear", features="@basic")
    session = RealNKSession(strategy=strat, n=8, k=1, n_agents=1, seed=42)

    d1 = session.evaluate_current_state()
    d2 = session.evaluate_current_state()
    d3 = session.evaluate_current_state()

    assert d1["agents"][0]["stagnation"] == 0
    assert d2["agents"][0]["stagnation"] == 0
    assert d3["agents"][0]["stagnation"] == 0


def test_paired_rankings_and_wilcoxon_stats() -> None:
    """Paired rankings must detect always-first dominance, win rates, and p-values."""
    problem = MultiNKLandscape(n_instances=2, n=12, k=2, base_seed=77)
    logger = ExperimentLogger()
    comp = logger.run_comparison(
        experiment_name="paired_test",
        problem=problem,
        strategies=[HillClimber(), TabuSearch(tenure=4), RandomWalk(exploration_rate=1.0, seed=1)],
        n_restarts=6,
        max_steps=20,
        seed=42,
    )

    pr = comp.paired_rankings
    assert pr["n_runs"] == 12  # 2 instances * 6 restarts
    assert set(pr["per_strategy"].keys()) == {"HillClimber", "TabuSearch", "RandomWalk"}
    for row in comp.summary_table:
        assert "mean_rank" in row
        assert "first_place_rate" in row
        assert "p_value_vs_best" in row
        assert 1.0 <= row["mean_rank"] <= 3.0
        assert 0.0 <= row["first_place_rate"] <= 1.0

    # Synthetic Wilcoxon & bootstrap CI sanity check
    a = np.linspace(0.80, 0.95, 16)
    b = a - 0.05
    _, p_val = wilcoxon_signed_rank_test(a, b)
    assert p_val < 0.01
    low, high = bootstrap_ci(a)
    assert low < float(np.mean(a)) < high

    # Verify compute_paired_rankings handles ties cleanly
    same_traj = comp.trajectories["HillClimber"]
    tied_pr = compute_paired_rankings({"A": same_traj, "B": same_traj})
    assert tied_pr["per_strategy"]["A"]["mean_rank"] == pytest.approx(1.5)
    assert tied_pr["per_strategy"]["A"]["first_place_rate"] == pytest.approx(1.0)
    assert tied_pr["per_strategy"]["A"]["strict_first_place_rate"] == pytest.approx(0.0)
    assert tied_pr["per_strategy"]["A"]["always_first"] is True


def test_interpretability_multiagent_sensitivity_and_permutation_importance() -> None:
    """Multi-agent sensitivities must be non-zero for peer features and 0 for constant linear features."""
    problem = NKLandscape(n=10, k=2, seed=9)
    strat_lin = NeuralLocalSearchStrategy(
        policy_type="linear",
        features="delta,ranked_delta,stagnation_ratio",
        n_agents=1,
    )
    strat_lin.set_weights_vector(np.array([1.0, 2.0, 5.0], dtype=np.float32))
    states_1 = problem.sample_initial_states((4,))
    sens_lin = compute_feature_sensitivities(strat_lin, states_1, problem)
    assert sens_lin["stagnation_ratio"] == 0.0
    assert sens_lin["delta"] > 0.0

    strat_ma = NeuralLocalSearchStrategy(
        policy_type="mlp",
        features="ranked_delta,peer_deltas",
        n_agents=3,
        seed=5,
    )
    states_ma = problem.sample_initial_states((6,))
    sens_ma = compute_feature_sensitivities(strat_ma, states_ma, problem)
    assert any(sens_ma[f"peer_deltas_{i}"] > 0.0 for i in range(3))

    inspector = ModelInspector(strat_ma, n_agents=3)
    perm_imp = inspector.compute_permutation_importance(problem, n_restarts=2, max_steps=6, seed=5)
    assert set(perm_imp.keys()) == set(inspector.feature_names)
    assert all(0.0 <= v["action_flip_rate"] <= 1.0 for v in perm_imp.values())

    # Joint neighborhood evaluation for InvariantNNet
    strat_inv = NeuralLocalSearchStrategy(policy_type="invariant", features="@basic", n_agents=1)
    insp_inv = ModelInspector(strat_inv)
    nb_res = insp_inv.evaluate_neighborhood(
        [
            {"delta": 0.2, "ranked_delta": 1.0},
            {"delta": -0.1, "ranked_delta": -0.5},
            {"delta": -0.3, "ranked_delta": -1.0},
        ]
    )
    assert len(nb_res["probabilities"]) == 3
    assert sum(nb_res["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert nb_res["decision_margin"] >= 0.0


def test_mds_deduplication_and_variance_ratios() -> None:
    """Hamming MDS must handle repeated/oscillating states cleanly and return valid var ratios."""
    base = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
        ],
        dtype=np.int8,
    )
    # Append 50 repetitions of a 2-cycle at the end
    osc = np.tile(base[-2:], (25, 1))
    traj_states = np.vstack([base, osc])
    coords, (v1, v2) = _project_2d_mds_with_var(traj_states)
    assert coords.shape == (len(traj_states), 2)
    assert 0.0 <= v1 <= 1.0 + 1e-6
    assert 0.0 <= v2 <= 1.0 + 1e-6
    assert v1 + v2 <= 1.0 + 1e-6
    # Identical states must map to identical 2D coordinates
    np.testing.assert_allclose(coords[2], coords[4])
    np.testing.assert_allclose(coords[3], coords[5])
