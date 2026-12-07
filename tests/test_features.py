"""Unit tests for feature DSL, multi-agent group extraction, sharing enforcement, and policy rollouts."""

from __future__ import annotations

import pytest
import torch

from neurols.analysis.multi_agent_study import ModelSpec
from neurols.core.group import GroupConfig, GroupContext
from neurols.core.runner import BatchedRunner
from neurols.problems.nk_landscape import NKLandscape
from neurols.strategies.neural import (
    FeatureConfig,
    FeatureExtractor,
    NeuralLocalSearchStrategy,
    compute_action_peer_deltas,
    resolve_feature_names,
)
from neurols.strategies.registry import resolve_strategy
from neurols.types import StoppingCriteria


def test_feature_dsl_resolution() -> None:
    assert resolve_feature_names("@basic") == ["delta", "ranked_delta"]

    feats = resolve_feature_names("@basic,best_locus,normalized_rank")
    assert feats == ["delta", "ranked_delta", "best_locus", "normalized_rank"]

    feats_excl = resolve_feature_names("@action_all,-current_locus,-peers_mean_locus")
    assert "current_locus" not in feats_excl
    assert "peers_mean_locus" not in feats_excl
    assert "delta" in feats_excl
    assert "best_locus" in feats_excl

    scores = resolve_feature_names("@scores")
    assert {"current_fitness", "delta_mean_score", "normalized_rank"}.issubset(scores)

    distances = resolve_feature_names("@distances")
    assert {"dist_group_barycentre", "dist_others_barycentre", "peer_distances"}.issubset(distances)

    assert len(resolve_feature_names(None)) > 0
    assert len(resolve_feature_names("")) > 0

    with pytest.raises(ValueError, match="Unknown feature or keyword"):
        resolve_feature_names("nonexistent_feature")


def test_peer_ordering_by_fitness() -> None:
    group_cfg = GroupConfig(n_agents=3, share_info=True)
    group_ctx = GroupContext(config=group_cfg, n_instances=1, n_restarts=1)

    states = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.int8)
    fitness = torch.tensor([0.20, 0.50, 0.90], dtype=torch.float32)

    metrics = group_ctx.update(
        states=states,
        current_fitness=fitness,
        best_fitness=fitness,
        best_states=states,
    )

    assert metrics.ordered_peer_indices[0, 0].item() == 2
    assert metrics.ordered_peer_indices[0, 1].item() == 1
    assert torch.isclose(metrics.ordered_peer_scores[0, 0], torch.tensor(0.90))
    assert torch.isclose(metrics.ordered_peer_scores[0, 1], torch.tensor(0.50))
    assert torch.isclose(metrics.ordered_peer_delta_scores[0, 0], torch.tensor(-0.70))
    assert torch.isclose(metrics.ordered_peer_delta_scores[0, 1], torch.tensor(-0.30))

    peer_deltas, net_peer_delta = compute_action_peer_deltas(
        states=states,
        group_ctx=group_ctx,
        group_metrics=metrics,
    )
    assert peer_deltas.shape == (3, 4, 3)
    # Ordered by descending current fitness: agent 2 (0.90), agent 1 (0.50), agent 0 (0.20)
    # At locus 0: agent 0 has 0, agent 1 has 0, agent 2 has 1
    torch.testing.assert_close(peer_deltas[0, 0], torch.tensor([-1.0, 1.0, 0.0]))
    torch.testing.assert_close(peer_deltas[1, 0], torch.tensor([-1.0, 0.0, 1.0]))
    torch.testing.assert_close(peer_deltas[2, 0], torch.tensor([0.0, -1.0, -1.0]))
    # Self entry is 0.0 across all loci at the agent's rank index (0=best, 1=mid, 2=worst)
    assert (peer_deltas[2, :, 0] == 0.0).all()
    assert (peer_deltas[1, :, 1] == 0.0).all()
    assert (peer_deltas[0, :, 2] == 0.0).all()
    # net_peer_delta is the mean over the (M - 1) other peers
    torch.testing.assert_close(net_peer_delta[0, 0], torch.tensor([0.0]))
    torch.testing.assert_close(net_peer_delta[2, 0], torch.tensor([-1.0]))


def test_barycentre_and_locus_calculations() -> None:
    group_cfg = GroupConfig(n_agents=3, share_info=True)
    group_ctx = GroupContext(config=group_cfg, n_instances=1, n_restarts=1)

    states = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=torch.int8)
    fitness = torch.tensor([0.4, 0.8, 0.2], dtype=torch.float32)

    metrics = group_ctx.update(
        states=states,
        current_fitness=fitness,
        best_fitness=fitness,
        best_states=states,
    )

    torch.testing.assert_close(
        metrics.group_barycentre[0], torch.tensor([2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0])
    )
    assert torch.isclose(metrics.dist_group_barycentre[0], torch.tensor(1.0 / 3.0))
    torch.testing.assert_close(metrics.others_barycentre[0], torch.tensor([0.5, 0.0, 0.5, 0.0]))
    torch.testing.assert_close(
        metrics.current_best_agent_states[0], torch.tensor([1, 0, 1, 0], dtype=torch.int8)
    )
    assert torch.isclose(metrics.delta_mean_score[1], torch.tensor(0.8 - (1.4 / 3.0)))


def test_feature_extractor_dimensions_and_sharing_mask() -> None:
    # Single agent (M=1)
    cfg = FeatureConfig.from_specs("@all")
    extractor_single = FeatureExtractor(cfg, n_agents=1)
    feat_1 = extractor_single.extract(
        states=torch.zeros((2, 6), dtype=torch.int8),
        deltas=torch.randn(2, 6),
        current_fitness=torch.tensor([0.5, 0.6]),
        best_fitness=torch.tensor([0.5, 0.6]),
        group_ctx=None,
        group_metrics=None,
        step=0,
        max_steps=10,
        stagnation_counter=torch.zeros(2, dtype=torch.int64),
    )
    assert feat_1.shape == (2, 6, cfg.get_num_features(n_agents=1))

    # Multi-agent (M=3) with sharing enabled vs disabled
    states_3 = torch.tensor(
        [[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.int8
    )
    fit_3 = torch.tensor([0.3, 0.7, 0.5])
    deltas_3 = torch.randn(3, 6)

    ctx_share = GroupContext(GroupConfig(n_agents=3, share_info=True), n_instances=1, n_restarts=1)
    metrics_share = ctx_share.update(states_3, fit_3, fit_3, states_3)
    extractor_multi = FeatureExtractor(
        FeatureConfig.from_specs(
            "delta,peer_deltas,best_locus,dist_others_barycentre,normalized_rank"
        ),
        n_agents=3,
    )
    feat_share = extractor_multi.extract(
        states=states_3,
        deltas=deltas_3,
        current_fitness=fit_3,
        best_fitness=fit_3,
        group_ctx=ctx_share,
        group_metrics=metrics_share,
        step=0,
        max_steps=10,
        stagnation_counter=torch.zeros(3, dtype=torch.int64),
    )
    assert feat_share.shape == (
        3,
        6,
        7,
    )  # delta(1) + peer_deltas(3) + best_locus(1) + dist(1) + rank(1)

    ctx_noshare = GroupContext(
        GroupConfig(n_agents=3, share_info=False), n_instances=1, n_restarts=1
    )
    metrics_noshare = ctx_noshare.update(states_3, fit_3, fit_3, states_3)
    feat_noshare = extractor_multi.extract(
        states=states_3,
        deltas=deltas_3,
        current_fitness=fit_3,
        best_fitness=fit_3,
        group_ctx=ctx_noshare,
        group_metrics=metrics_noshare,
        step=0,
        max_steps=10,
        stagnation_counter=torch.zeros(3, dtype=torch.int64),
    )
    # When share_info=False: peer_deltas == 0, dist_others_barycentre == 0, normalized_rank == 0.5
    assert (feat_noshare[:, :, 1:4] == 0.0).all()
    assert (feat_noshare[:, :, 5] == 0.0).all()
    assert (feat_noshare[:, :, 6] == 0.5).all()

    # Verify net_peer_delta fast O(B*N) path matches compute_action_peer_deltas
    ext_both = FeatureExtractor(FeatureConfig.from_specs("peer_deltas,net_peer_delta"), n_agents=3)
    ext_net = FeatureExtractor(FeatureConfig.from_specs("net_peer_delta"), n_agents=3)
    f_both = ext_both.extract(
        states_3, deltas_3, fit_3, fit_3, ctx_share, metrics_share, 0, 10, torch.zeros(3, dtype=torch.int64)
    )
    f_net = ext_net.extract(
        states_3, deltas_3, fit_3, fit_3, ctx_share, metrics_share, 0, 10, torch.zeros(3, dtype=torch.int64)
    )
    torch.testing.assert_close(f_both[:, :, 3:4], f_net)


@pytest.mark.parametrize("policy_type", ["linear", "mlp", "invariant"])
def test_policy_rollouts_and_permutation_invariance(policy_type: str) -> None:
    problem = NKLandscape(n=8, k=2, seed=42)
    group_cfg = GroupConfig(n_agents=2, share_info=True)
    strat = NeuralLocalSearchStrategy(
        policy_type=policy_type,  # type: ignore[arg-type]
        features="@basic,best_locus",
        n_agents=2,
        max_steps=5,
        seed=123,
    )
    traj = BatchedRunner(
        problem=problem,
        strategy=strat,
        group_config=group_cfg,
        stopping_criteria=StoppingCriteria(max_steps=5),
    ).run(n_restarts=2, seed=1)
    assert traj.steps_taken.max().item() > 0

    # Permutation equivariance test across loci for single agent
    strat_1 = NeuralLocalSearchStrategy(
        policy_type=policy_type,  # type: ignore[arg-type]
        features="@basic",
        n_agents=1,
        seed=123,
    )
    states = torch.tensor([[0, 1, 0, 0, 1, 1, 0, 1]], dtype=torch.int8)
    deltas = torch.tensor([[0.1, 0.9, -0.4, 0.3, -0.1, 0.5, 0.0, -0.8]], dtype=torch.float32)
    fitness = torch.tensor([0.5], dtype=torch.float32)

    res_orig = strat_1.select_move(
        states=states, deltas=deltas, current_fitness=fitness, best_fitness=fitness
    )
    chosen_orig = res_orig.chosen_moves[0].item()

    perm = torch.tensor([4, 2, 7, 0, 1, 6, 3, 5])
    res_perm = strat_1.select_move(
        states=states[:, perm],
        deltas=deltas[:, perm],
        current_fitness=fitness,
        best_fitness=fitness,
    )
    chosen_perm = res_perm.chosen_moves[0].item()
    assert perm[chosen_perm].item() == chosen_orig


def test_model_spec_parse_and_resolve_strategy() -> None:
    spec = ModelSpec.parse("name=MyNet,policy=invariant,features=@basic,agents=3,hidden=12,6")
    assert spec.name == "MyNet"
    assert spec.model_type == "neural"
    assert spec.policy_type == "invariant"
    assert spec.features == "@basic"
    assert spec.n_agents == 3
    assert spec.hidden_layers == (12, 6)

    hc_spec = ModelSpec.parse("HillClimber")
    assert hc_spec.model_type == "classical"

    strat = resolve_strategy("neural", policy_type="mlp", features="@basic", n_agents=2)
    assert isinstance(strat, NeuralLocalSearchStrategy)
    assert strat.policy_type == "mlp"

    with pytest.raises(ValueError, match="Unknown strategy or saved model"):
        resolve_strategy("definitely_unknown_strategy_xyz")
