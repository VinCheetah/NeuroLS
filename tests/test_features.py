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


def test_random_feature_extraction_and_reproducibility() -> None:
    cfg = FeatureConfig.from_specs("delta,random")
    assert cfg.uses_random is True
    assert cfg.get_feature_names(n_agents=1) == ["delta", "random"]

    strat_a = NeuralLocalSearchStrategy(
        policy_type="linear", features="delta,random", n_agents=1, seed=42
    )
    strat_b = NeuralLocalSearchStrategy(
        policy_type="linear", features="delta,random", n_agents=1, seed=42
    )
    assert strat_a.is_deterministic is False

    states = torch.zeros((2, 12), dtype=torch.int8)
    deltas = torch.zeros((2, 12), dtype=torch.float32)
    fit = torch.tensor([0.5, 0.5])

    strat_a.reset(batch_size=2, device=torch.device("cpu"), seed=42)
    strat_b.reset(batch_size=2, device=torch.device("cpu"), seed=42)
    res_a = strat_a.select_move(states=states, deltas=deltas, current_fitness=fit, best_fitness=fit, step=0)
    res_b = strat_b.select_move(states=states, deltas=deltas, current_fitness=fit, best_fitness=fit, step=0)

    rand_a = res_a.metadata["features"][:, :, 1]
    rand_b = res_b.metadata["features"][:, :, 1]
    assert (rand_a >= 0.0).all() and (rand_a < 1.0).all()
    assert rand_a.unique().numel() > 1
    torch.testing.assert_close(rand_a, rand_b)

    # State-dependent deterministic mode gives identical random features for identical (state, step)
    strat_sdd = NeuralLocalSearchStrategy(
        policy_type="linear",
        features="random",
        state_dependent_deterministic=True,
        seed=7,
    )
    r1 = strat_sdd.select_move(states=states, deltas=deltas, current_fitness=fit, best_fitness=fit, step=3)
    r2 = strat_sdd.select_move(states=states, deltas=deltas, current_fitness=fit, best_fitness=fit, step=3)
    torch.testing.assert_close(r1.metadata["features"], r2.metadata["features"])


def test_tabu_and_tabu_history_exact_semantics() -> None:
    # Worked example: N=12 => default horizon H = N // 4 = 3; sequence of flips: 2, 5, 2, 7, 0
    N = 12
    cfg = FeatureConfig.from_specs("tabu,tabu_history", problem_dim=N)
    assert cfg.resolve_memory_horizon() == 3
    assert cfg.uses_memory is True
    assert cfg.get_feature_names(n_agents=1) == [
        "tabu",
        "tabu_history_0",
        "tabu_history_1",
        "tabu_history_2",
    ]
    assert cfg.get_num_features(n_agents=1) == 4

    extractor = FeatureExtractor(cfg, n_agents=1)
    states = torch.zeros((1, N), dtype=torch.int8)
    deltas = torch.zeros((1, N), dtype=torch.float32)
    fit = torch.tensor([0.5])
    stag = torch.zeros(1, dtype=torch.int64)

    last_flip = torch.full((1, N), -1, dtype=torch.int64)
    hist = torch.full((1, 3), -1, dtype=torch.int64)

    def extract_step(step: int) -> tuple[torch.Tensor, torch.Tensor]:
        out = extractor.extract(
            states=states,
            deltas=deltas,
            current_fitness=fit,
            best_fitness=fit,
            group_ctx=None,
            group_metrics=None,
            step=step,
            max_steps=10,
            stagnation_counter=stag,
            last_flip_step=last_flip,
            action_history=hist,
        )
        return out[0, :, 0], out[0, :, 1:]  # (N,), (N, 3)

    def apply_flip(step: int, bit: int) -> None:
        nonlocal hist
        last_flip[0, bit] = step
        hist = torch.cat([torch.tensor([[bit]], dtype=torch.int64), hist[:, :-1]], dim=1)

    # Step 0: nothing flipped yet
    tabu_0, hist_0 = extract_step(0)
    assert (tabu_0 == 0.0).all()
    assert (hist_0 == 0.0).all()
    apply_flip(0, 2)

    # Step 1: history = [2, -, -]
    tabu_1, hist_1 = extract_step(1)
    assert torch.isclose(tabu_1[2], torch.tensor(1.0))
    assert tabu_1.sum().item() == pytest.approx(1.0)
    torch.testing.assert_close(hist_1[2], torch.tensor([1.0, 0.0, 0.0]))
    apply_flip(1, 5)

    # Step 2: history = [5, 2, -]
    tabu_2, hist_2 = extract_step(2)
    assert torch.isclose(tabu_2[5], torch.tensor(1.0))
    assert torch.isclose(tabu_2[2], torch.tensor(2.0 / 3.0))
    torch.testing.assert_close(hist_2[5], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(hist_2[2], torch.tensor([0.0, 1.0, 0.0]))
    apply_flip(2, 2)

    # Step 3: history = [2, 5, 2] -> bit 2 flipped 1 step ago AND 3 steps ago
    tabu_3, hist_3 = extract_step(3)
    assert torch.isclose(tabu_3[2], torch.tensor(1.0))
    assert torch.isclose(tabu_3[5], torch.tensor(2.0 / 3.0))
    torch.testing.assert_close(hist_3[2], torch.tensor([1.0, 0.0, 1.0]))
    torch.testing.assert_close(hist_3[5], torch.tensor([0.0, 1.0, 0.0]))
    apply_flip(3, 7)

    # Step 4: history = [7, 2, 5]
    tabu_4, hist_4 = extract_step(4)
    assert torch.isclose(tabu_4[7], torch.tensor(1.0))
    assert torch.isclose(tabu_4[2], torch.tensor(2.0 / 3.0))
    assert torch.isclose(tabu_4[5], torch.tensor(1.0 / 3.0))
    torch.testing.assert_close(hist_4[7], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(hist_4[2], torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(hist_4[5], torch.tensor([0.0, 0.0, 1.0]))
    apply_flip(4, 0)

    # Step 5: bit 5 is now 4 steps old (> H=3) => decays to 0.0
    tabu_5, hist_5 = extract_step(5)
    assert torch.isclose(tabu_5[5], torch.tensor(0.0))
    torch.testing.assert_close(hist_5[5], torch.tensor([0.0, 0.0, 0.0]))


def test_memory_features_custom_horizon_rollout_and_checkpoint(tmp_path) -> None:
    from neurols.analysis.interpretability import get_feature_metadata
    from neurols.training.base import TrainResult
    from neurols.training.registry import load_model_checkpoint, save_model_checkpoint

    # Explicit memory_horizon overrides N // 4
    spec = ModelSpec.parse(
        "name=MemNet,policy=mlp,features=delta,random,tabu,tabu_history,memory_horizon=4"
    )
    assert spec.memory_horizon == 4

    problem = NKLandscape(n=12, k=2, seed=42)
    strat = spec.to_strategy(n_agents=1, steps=6, seed=99, problem_dim=problem.dimension)
    assert isinstance(strat, NeuralLocalSearchStrategy)
    assert strat.feature_config.resolve_memory_horizon() == 4
    # delta(1) + random(1) + tabu(1) + tabu_history(4) = 7
    assert strat.feature_config.get_num_features(n_agents=1) == 7

    traj = BatchedRunner(
        problem=problem,
        strategy=strat,
        stopping_criteria=StoppingCriteria(max_steps=6),
    ).run(n_restarts=2, seed=1)
    assert traj.steps_taken.max().item() == 6

    # Checkpoint round-trip preserves memory_horizon and loads weights cleanly
    dummy_res = TrainResult(
        best_weights=strat.get_weights_vector(),
        best_fitness=0.75,
        history=[],
        total_generations=1,
        total_evaluations=10,
        total_time_seconds=0.1,
    )
    ckpt_path = save_model_checkpoint(
        strategy=strat,
        train_result=dummy_res,
        experiment_name="mem_test",
        model_name="MemNet",
        problem_config={"problem_type": "nk_landscape", "n": 12, "k": 2},
        base_dir=tmp_path,
    )
    loaded, _ = load_model_checkpoint(ckpt_path, base_dir=tmp_path)
    assert loaded.feature_config.memory_horizon == 4
    assert loaded.feature_config.get_num_features(n_agents=1) == 7

    # Interpretability metadata works for all new feature channels
    assert get_feature_metadata("random").min_val == 0.0
    assert get_feature_metadata("tabu").max_val == 1.0
    assert get_feature_metadata("tabu_history_2").is_binary is True
