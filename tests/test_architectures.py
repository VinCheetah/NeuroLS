"""Tests for neural policy architectures, registry, equivariance, and multi-agent study."""

import pytest
import torch

from neurols.analysis.multi_agent_study import ModelSpec, MultiAgentStudy
from neurols.core.group import GroupConfig, GroupContext
from neurols.core.runner import BatchedRunner
from neurols.problems.nk_landscape import NKLandscape
from neurols.strategies.classical import RandomWalk
from neurols.strategies.neural import (
    POLICY_REGISTRY,
    InvariantModule,
    InvariantNNet,
    LinearScorer,
    MLPPolicy,
    compute_action_peer_deltas,
    compute_normalized_ranks,
    create_policy,
)
from neurols.types import StoppingCriteria, TerminationReason


def test_invariant_module_permutation_equivariance() -> None:
    B, N, F = 2, 5, 3
    x = torch.randn(B, N, F)
    perm = torch.tensor([4, 3, 2, 1, 0])
    x_perm = x[:, perm, :]

    InvLinear = InvariantModule(torch.nn.Linear, remix=True, rescale=True)
    layer = InvLinear(F, 4)

    y = layer(x)
    y_perm = layer(x_perm)
    torch.testing.assert_close(y[:, perm, :], y_perm, atol=1e-5, rtol=1e-5)


def test_invariant_nnet_dynamic_size_and_params() -> None:
    net = InvariantNNet(num_features=2, hidden_layers=(8, 4), remix=True, rescale=True)

    # Dynamic N generalization: works on N=6 and N=12 with the exact same weights
    out_6 = net(torch.randn(3, 6, 2))
    out_12 = net(torch.randn(3, 12, 2))
    assert out_6.shape == (3, 6)
    assert out_12.shape == (3, 12)

    w = net.get_flat_weights()
    assert len(w) == net.num_parameters
    net.set_flat_weights(w + 0.1)


def test_mlp_and_linear_policies() -> None:
    mlp = MLPPolicy(num_features=4, hidden_layers=(10, 5))
    assert mlp.hidden_layers == (10, 5)
    assert mlp(torch.randn(2, 6, 4)).shape == (2, 6)

    lin = LinearScorer(num_features=3)
    assert lin(torch.randn(2, 6, 3)).shape == (2, 6)
    weights = lin.get_feature_weights(["delta", "ranked_delta", "bias_extra"])
    assert set(weights.keys()) == {"delta", "ranked_delta", "bias_extra"}
    # Standard PyTorch init: weights must not be hard-coded to the removed greedy heuristic
    assert not hasattr(lin, "init_heuristic_weights")
    assert not hasattr(mlp, "init_heuristic_weights")


def test_policy_registry_factory() -> None:
    assert set(POLICY_REGISTRY.keys()) == {"linear", "mlp", "invariant"}
    for key in POLICY_REGISTRY:
        pol = create_policy(key, num_features=4, hidden_layers=(8, 4))
        assert pol(torch.randn(2, 5, 4)).shape == (2, 5)

    with pytest.raises(ValueError, match="Unknown policy_type"):
        create_policy("dense_neighborhood", num_features=4)


def test_normalized_ranks_scale_invariance() -> None:
    deltas = torch.tensor([[-0.5, -0.1, 0.0, 0.2, 0.8]])
    ranks = compute_normalized_ranks(deltas)
    assert ranks.shape == (1, 5)
    assert ranks[0, 0] <= 0
    assert ranks[0, 1] <= 0
    assert ranks[0, 3] > 0
    assert ranks[0, 4] > 0

    scaled_ranks = compute_normalized_ranks(deltas * 100.0)
    torch.testing.assert_close(ranks, scaled_ranks)

    # Tie-handling & float64 safety: tied values must receive identical averaged ranks
    tied = torch.tensor([[-0.1, -0.1, -0.1, 0.1, 0.1]], dtype=torch.float64)
    tied_ranks = compute_normalized_ranks(tied)
    assert tied_ranks.dtype == torch.float32
    torch.testing.assert_close(tied_ranks[0, :3], torch.full((3,), -2.0 / 3.0))
    torch.testing.assert_close(tied_ranks[0, 3:], torch.full((2,), 0.75))


def test_action_peer_deltas_invariance() -> None:
    group_cfg = GroupConfig(n_agents=3, share_info=True)
    group_ctx = GroupContext(config=group_cfg, n_instances=1, n_restarts=1)
    states = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.int8)

    peer_deltas, net_delta = compute_action_peer_deltas(states, group_ctx, sort_peers=True)
    assert peer_deltas.shape == (3, 4, 3)
    assert net_delta.shape == (3, 4, 1)
    torch.testing.assert_close(peer_deltas[0, 0], torch.tensor([-1.0, 0.0, 1.0]))

    # With fitness (including ties): each agent has exactly one 0.0 at its rank position
    fit_tied = torch.tensor([0.5, 0.5, 0.9], dtype=torch.float32)
    pd_fit, nd_fit = compute_action_peer_deltas(
        states, group_ctx, sort_peers=True, current_fitness=fit_tied
    )
    assert pd_fit.shape == (3, 4, 3)
    assert (pd_fit[2, :, 0] == 0.0).all()
    assert (pd_fit[0, :, 1] == 0.0).all()
    assert (pd_fit[1, :, 2] == 0.0).all()
    torch.testing.assert_close(nd_fit[0, 0], torch.tensor([0.0]))

    group_no_share = GroupConfig(n_agents=3, share_info=False)
    ctx_no_share = GroupContext(config=group_no_share, n_instances=1, n_restarts=1)
    p_zeros, n_zeros = compute_action_peer_deltas(states, ctx_no_share, sort_peers=True)
    assert p_zeros.shape == (3, 4, 3)
    assert (p_zeros == 0).all()
    assert (n_zeros == 0).all()


def test_stopping_criteria_combination() -> None:
    problem = NKLandscape(n=10, k=2, seed=42)
    strat = RandomWalk(exploration_rate=1.0)

    crit_budget = StoppingCriteria(max_steps=100, max_evaluations=30)
    traj_budget = BatchedRunner(problem=problem, strategy=strat, stopping_criteria=crit_budget).run(
        n_restarts=1
    )
    assert traj_budget.termination_reason == TerminationReason.EVALUATION_BUDGET
    assert traj_budget.total_evaluations >= 30

    crit_steps = StoppingCriteria(max_steps=5, max_evaluations=10000)
    traj_steps = BatchedRunner(problem=problem, strategy=strat, stopping_criteria=crit_steps).run(
        n_restarts=1
    )
    assert traj_steps.termination_reason == TerminationReason.MAX_STEPS
    assert traj_steps.steps_taken.max().item() == 5


def test_multi_agent_study_run(tmp_path) -> None:
    train_prob = NKLandscape(n=6, k=1, seed=1)
    test_prob = NKLandscape(n=6, k=1, seed=2)

    models = [
        ModelSpec(name="HillClimber", model_type="classical"),
        ModelSpec(
            name="Test_MLP",
            model_type="neural",
            policy_type="mlp",
            features="@basic,peer_deltas",
        ),
    ]

    study = MultiAgentStudy(
        train_problem=train_prob,
        test_problem=test_prob,
        agent_counts=[1, 2],
        sharing_modes=[True, False],
        models=models,
        stopping_criteria=StoppingCriteria(max_steps=4),
        train_generations=1,
        test_restarts=2,
        seed=42,
    )

    out_dir = tmp_path / "study"
    res = study.run(output_dir=out_dir)
    assert len(res.records) > 0
    assert (out_dir / "study_results.json").exists()
    assert (out_dir / "fitness_vs_agents.png").exists()
    assert (out_dir / "sharing_gain.png").exists()
    assert (out_dir / "step_convergence.png").exists()
    assert (out_dir / "diversity_dynamics.png").exists()
    assert (out_dir / "training_curves.png").exists()
    assert (out_dir / "checkpoints" / "multiagent_study").exists()
