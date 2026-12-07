"""Tests for classical and neural strategies, determinism, and runners."""

import pytest
import torch

from neurols.core.group import GroupConfig
from neurols.core.runner import BatchedRunner, TraditionalRunner
from neurols.problems.nk_landscape import NKLandscape
from neurols.problems.onemax import OneMax
from neurols.strategies.classical import (
    Emerging,
    HillClimber,
    RandomWalk,
    TabuSearch,
    WorstImprovement,
)
from neurols.strategies.neural import NeuralLocalSearchStrategy
from neurols.strategies.registry import CLASSICAL_REGISTRY, resolve_strategy


def test_hill_climber_onemax() -> None:
    problem = OneMax(n=20)
    strategy = HillClimber()
    runner = BatchedRunner(problem=problem, strategy=strategy, max_steps=30)
    traj = runner.run(n_instances=1, n_restarts=5, seed=42)

    assert traj.average_best_fitness == 1.0
    assert traj.final_states.sum() == 5 * 20


def test_strategy_determinism_contract() -> None:
    problem = NKLandscape(n=15, k=3, seed=123)
    init_state = problem.sample_initial_states((2,), generator=torch.Generator().manual_seed(99))

    hc1 = HillClimber()
    hc2 = HillClimber()
    traj1 = BatchedRunner(problem=problem, strategy=hc1, max_steps=15).run(
        initial_states=init_state.clone()
    )
    traj2 = BatchedRunner(problem=problem, strategy=hc2, max_steps=15).run(
        initial_states=init_state.clone()
    )
    torch.testing.assert_close(traj1.final_fitness, traj2.final_fitness)
    torch.testing.assert_close(traj1.final_states, traj2.final_states)

    rw1 = RandomWalk(exploration_rate=0.5, state_dependent_deterministic=True)
    rw2 = RandomWalk(exploration_rate=0.5, state_dependent_deterministic=True)
    traj_rw1 = BatchedRunner(problem=problem, strategy=rw1, max_steps=10).run(
        initial_states=init_state.clone()
    )
    traj_rw2 = BatchedRunner(problem=problem, strategy=rw2, max_steps=10).run(
        initial_states=init_state.clone()
    )
    torch.testing.assert_close(traj_rw1.final_states, traj_rw2.final_states)


def test_tabu_search_escapes_local_optimum() -> None:
    problem = NKLandscape(n=16, k=4, seed=456)
    tabu = TabuSearch(tenure=5)
    traj = BatchedRunner(problem=problem, strategy=tabu, max_steps=40).run(n_restarts=4, seed=789)

    assert traj.steps_taken.min().item() == 40
    assert traj.best_overall_fitness >= traj.initial_fitness.max().item()


def test_multi_agent_group_diversity() -> None:
    problem = NKLandscape(n=20, k=3, seed=777)
    strategy = HillClimber()
    group_cfg = GroupConfig(n_agents=4, share_info=True)
    traj = BatchedRunner(
        problem=problem, strategy=strategy, max_steps=20, group_config=group_cfg
    ).run(n_instances=1, n_restarts=2, seed=101)

    assert traj.batch_size == 8
    assert len(traj.diversity_history) > 0


def test_neural_strategy_architectures() -> None:
    assert "SimulatedAnnealing" not in CLASSICAL_REGISTRY

    problem = NKLandscape(n=12, k=2, seed=888)

    for p_type in ["linear", "mlp", "invariant"]:
        strat = NeuralLocalSearchStrategy(
            policy_type=p_type,  # type: ignore[arg-type]
            max_steps=15,
        )
        assert strat.is_deterministic is True
        traj = BatchedRunner(problem=problem, strategy=strat, max_steps=15).run(
            n_restarts=3, seed=42
        )
        assert traj.batch_size == 3
        assert traj.average_best_fitness >= 0.0

        weights = strat.get_weights_vector()
        assert len(weights) > 0
        strat.set_weights_vector(weights + 0.01)


def test_traditional_runner() -> None:
    problem = OneMax(n=10)
    strategy = HillClimber()
    trad = TraditionalRunner(problem=problem, strategy=strategy)
    fit0 = trad.reset(seed=42)
    assert 0.0 <= fit0 <= 1.0
    assert trad.total_evaluations == 1

    for _ in range(15):
        record = trad.step()
        assert record.step >= 0
    assert trad.best_fitness >= fit0
    assert trad.total_evaluations > 1


def test_worst_improvement_selection_and_rollout() -> None:
    wi = WorstImprovement()
    assert wi.is_deterministic is True
    assert "WorstImprovement" in CLASSICAL_REGISTRY

    states = torch.zeros((3, 5), dtype=torch.int8)
    deltas = torch.tensor(
        [
            [-0.4, 0.8, 0.1, 0.3, -0.1],  # min positive at idx 2 (0.1)
            [-0.5, -0.2, 0.0, -0.1, -0.3],  # no positive -> stop
            [0.2, 0.2, 0.5, -0.1, 0.9],  # tie on min positive -> first idx 0
        ],
        dtype=torch.float32,
    )
    fit = torch.zeros(3, dtype=torch.float32)
    res = wi.select_move(states=states, deltas=deltas, current_fitness=fit, best_fitness=fit)

    assert res.chosen_moves.tolist() == [2, -1, 0]
    assert res.is_improving.tolist() == [True, False, True]
    assert res.stop_mask is not None
    assert res.stop_mask.tolist() == [False, True, False]

    wi_nostop = WorstImprovement(stop_at_local_optimum=False)
    res_nostop = wi_nostop.select_move(
        states=states, deltas=deltas, current_fitness=fit, best_fitness=fit
    )
    assert res_nostop.chosen_moves.tolist() == [2, -1, 0]
    assert res_nostop.stop_mask is not None
    assert res_nostop.stop_mask.tolist() == [False, False, False]

    problem = OneMax(n=12)
    traj = BatchedRunner(problem=problem, strategy=resolve_strategy("worst_improvement"), max_steps=20).run(
        n_restarts=3, seed=42
    )
    assert traj.average_best_fitness == 1.0


def test_emerging_selection_and_rollout() -> None:
    em = Emerging()
    assert em.is_deterministic is True
    assert "Emerging" in CLASSICAL_REGISTRY

    states = torch.zeros((4, 5), dtype=torch.int8)
    deltas = torch.tensor(
        [
            [-0.4, 0.9, 0.1, 0.5, -0.2],  # 3 positives [0.1, 0.5, 0.9] -> median 0.5 at idx 3
            [0.9, 0.1, 0.5, 0.3, -0.1],  # 4 positives [0.1, 0.3, 0.5, 0.9] -> lower median 0.3 at idx 3
            [-0.1, 0.4, -0.3, 0.0, -0.8],  # 1 positive -> 0.4 at idx 1
            [-0.2, 0.0, -0.9, -0.1, -0.4],  # 0 positives -> worst move -0.9 at idx 2
        ],
        dtype=torch.float32,
    )
    fit = torch.zeros(4, dtype=torch.float32)
    res = em.select_move(states=states, deltas=deltas, current_fitness=fit, best_fitness=fit)

    assert res.chosen_moves.tolist() == [3, 3, 1, 2]
    assert res.is_improving.tolist() == [True, True, True, False]
    assert res.stop_mask is not None
    assert res.stop_mask.tolist() == [False, False, False, False]

    problem = NKLandscape(n=14, k=3, seed=42)
    traj = BatchedRunner(problem=problem, strategy=resolve_strategy("emerging"), max_steps=30).run(
        n_restarts=4, seed=7
    )
    assert traj.steps_taken.min().item() == 30
    assert traj.best_overall_fitness >= traj.initial_fitness.max().item()


def test_multi_agent_group_max_fitness_score_retained() -> None:
    """Verify a multi-agent group's score is the maximum fitness found over the entire run."""
    from neurols.analysis.metrics import summarize_trajectory

    problem = NKLandscape(n=12, k=3, seed=55)
    # RandomWalk explores downhill too, so final_fitness < best_fitness in general
    strat = RandomWalk(exploration_rate=0.8, seed=11)
    group_cfg = GroupConfig(n_agents=4, share_info=True)
    n_restarts = 3
    traj = BatchedRunner(
        problem=problem,
        strategy=strat,
        max_steps=25,
        group_config=group_cfg,
        record_history=True,
    ).run(n_instances=1, n_restarts=n_restarts, seed=11)

    # Check each group's retained best equals max across all agents and all steps in the run
    step_bests = torch.stack(
        [traj.initial_fitness] + [rec.current_fitness for rec in traj.step_history], dim=0
    )  # (T+1, B)
    true_agent_max = step_bests.max(dim=0).values  # (B,)
    torch.testing.assert_close(traj.best_fitness, true_agent_max)

    expected_group_bests = true_agent_max.view(n_restarts, 4).max(dim=-1).values  # (n_restarts,)
    torch.testing.assert_close(traj.group_best_fitness, expected_group_bests)
    assert traj.average_group_best_fitness == expected_group_bests.mean().item()

    summary = traj.get_summary()
    metrics_summary = summarize_trajectory(traj)
    assert summary["mean_best_fitness"] == pytest.approx(expected_group_bests.mean().item())
    assert metrics_summary["mean_best_fitness"] == pytest.approx(expected_group_bests.mean().item())
    assert summary["max_best_fitness"] == pytest.approx(expected_group_bests.max().item())
    assert summary["min_best_fitness"] == pytest.approx(expected_group_bests.min().item())
    assert summary["mean_best_fitness"] >= summary["mean_individual_best_fitness"]
