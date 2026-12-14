"""Unit tests for NeuroLS Interpretability, ModelInspector, and RealNKSession."""

from typer.testing import CliRunner

from neurols.analysis.interpretability import (
    ModelInspector,
    RealNKSession,
    compute_feature_sensitivities,
    explain_decision,
    get_feature_metadata,
    sample_feature_value,
)
from neurols.cli.app import app
from neurols.core.group import GroupConfig, GroupContext
from neurols.problems.nk_landscape import NKLandscape
from neurols.strategies.neural import NeuralLocalSearchStrategy


def test_feature_metadata_and_sampling() -> None:
    meta_delta = get_feature_metadata("delta")
    assert meta_delta.category == "action"
    assert meta_delta.min_val == -1.0
    assert meta_delta.max_val == 1.0

    meta_bit = get_feature_metadata("current_locus")
    assert meta_bit.is_binary is True
    assert meta_bit.min_val == 0.0
    assert meta_bit.max_val == 1.0

    meta_peer = get_feature_metadata("peer_deltas_0")
    assert meta_peer.is_discrete is True
    assert meta_peer.min_val == -1.0
    assert meta_peer.max_val == 1.0

    assert -1.0 <= sample_feature_value("delta", seed=42) <= 1.0
    assert sample_feature_value("current_locus", seed=42) in (0.0, 1.0)
    assert sample_feature_value("peer_deltas_0", seed=42) in (-1.0, 0.0, 1.0)


def test_model_inspector_linear_mlp_invariant() -> None:
    strat_lin = NeuralLocalSearchStrategy(policy_type="linear", features="delta,ranked_delta")
    strat_lin.set_weights_vector(
        __import__("numpy").array([2.5, 1.0, 0.0], dtype=__import__("numpy").float32)
    )
    insp_lin = ModelInspector(strat_lin)
    assert insp_lin.is_linear is True
    assert insp_lin.is_joint is False
    assert insp_lin.feature_names == ["delta", "ranked_delta"]

    eval_lin = insp_lin.evaluate_single_action(insp_lin.get_default_feature_vector())
    assert eval_lin.linear_breakdown is not None
    assert "delta" in eval_lin.linear_breakdown
    assert eval_lin.feature_sensitivities["delta"] > 0.0

    strat_mlp = NeuralLocalSearchStrategy(policy_type="mlp", features="delta,ranked_delta")
    insp_mlp = ModelInspector(strat_mlp)
    assert insp_mlp.is_linear is False
    assert insp_mlp.is_joint is False
    eval_mlp = insp_mlp.evaluate_single_action(insp_mlp.get_default_feature_vector())
    assert eval_mlp.linear_breakdown is None
    assert eval_mlp.feature_sensitivities["delta"] >= 0.0

    strat_inv = NeuralLocalSearchStrategy(policy_type="invariant", features="delta,ranked_delta")
    insp_inv = ModelInspector(strat_inv)
    assert insp_inv.is_joint is True
    eval_inv = insp_inv.evaluate_single_action(insp_inv.get_default_feature_vector())
    assert isinstance(eval_inv.score, float)


def test_sensitivity_curve_and_surface() -> None:
    import numpy as np

    strat = NeuralLocalSearchStrategy(policy_type="linear", features="delta,ranked_delta")
    strat.set_weights_vector(np.array([5.0, 0.0, 0.0], dtype=np.float32))
    inspector = ModelInspector(strat)
    defs = inspector.get_default_feature_vector()

    curve = inspector.compute_sensitivity_curve(
        target_feature="delta",
        base_features=defs,
        min_val=-1.0,
        max_val=1.0,
        num_points=21,
    )
    assert curve.feature_name == "delta"
    assert len(curve.x_values) == 21
    assert curve.min_score < curve.max_score
    assert len(curve.zero_crossings) >= 1
    assert abs(curve.local_gradient - 5.0) < 0.1

    surf = inspector.compute_sensitivity_surface(
        feat1="delta", feat2="ranked_delta", base_features=defs, grid_size=5
    )
    assert len(surf.scores_grid) == 5
    assert len(surf.scores_grid[0]) == 5

    multi_curves = inspector.compute_sensitivity_curves(
        target_feature="delta",
        base_features=defs,
        series_configs=[
            ("ranked=-1", {"ranked_delta": -1.0}),
            ("ranked=0", {"ranked_delta": 0.0}),
            ("ranked=+1", {"ranked_delta": 1.0}),
        ],
        min_val=-1.0,
        max_val=1.0,
        num_points=21,
    )
    assert len(multi_curves.curves) == 3
    assert all(len(c.scores) == 21 for c in multi_curves.curves)
    assert all(len(c.zero_crossings) >= 1 for c in multi_curves.curves)

    multi_surf = inspector.compute_sensitivity_surfaces(
        feat1="delta",
        feat2="ranked_delta",
        base_features=defs,
        slice_configs=[("base", {})],
        grid_size_x=6,
        explicit_y=[-1.0, 0.0, 1.0],
    )
    assert len(multi_surf.slices) == 1
    assert multi_surf.grid_y == [-1.0, 0.0, 1.0]
    assert len(multi_surf.slices[0].scores_grid) == 3
    assert len(multi_surf.slices[0].scores_grid[0]) == 6


def test_supports_agent_count_and_signed_gradients() -> None:
    strat_fixed = NeuralLocalSearchStrategy(
        policy_type="mlp", features="ranked_delta,peer_deltas", n_agents=3
    )
    insp_fixed = ModelInspector(strat_fixed, n_agents=3)
    assert insp_fixed.supports_agent_count(3) is True
    assert insp_fixed.supports_agent_count(4) is False

    eval_res = insp_fixed.evaluate_single_action(insp_fixed.get_default_feature_vector())
    assert eval_res.signed_gradients is not None
    assert set(eval_res.signed_gradients.keys()) == set(insp_fixed.feature_names)

    strat_indep = NeuralLocalSearchStrategy(policy_type="mlp", features="ranked_delta", n_agents=1)
    insp_indep = ModelInspector(strat_indep, n_agents=1)
    assert insp_indep.supports_agent_count(5) is True


def test_real_nk_session_single_and_multi_agent() -> None:
    strat_1 = NeuralLocalSearchStrategy(policy_type="linear", features="delta,ranked_delta")
    session = RealNKSession(strategy=strat_1, n=8, k=1, n_agents=1, seed=42)

    diag = session.evaluate_current_state()
    assert diag["step"] == 0
    assert len(diag["agents"]) == 1
    agent = diag["agents"][0]
    assert len(agent["current_state"]) == 8
    assert len(agent["candidate_actions"]) == 8

    step_model_res = session.step_model(agent_idx=0)
    assert step_model_res["chosen_bit"] == agent["chosen_action"]
    assert session.step_count == 1
    assert session.best_fitness[0].item() >= agent["current_fitness"]

    manual_bit = (agent["chosen_action"] + 1) % 8
    step_man_res = session.step_manual(bit_idx=manual_bit, agent_idx=0)
    assert step_man_res["chosen_bit"] == manual_bit
    assert session.step_count == 2

    strat_3 = NeuralLocalSearchStrategy(
        policy_type="linear",
        features="@basic,peer_deltas,dist_others_barycentre",
        n_agents=3,
    )
    session_3 = RealNKSession(strategy=strat_3, n=8, k=1, n_agents=3, seed=42)
    diag_3 = session_3.evaluate_current_state()
    assert len(diag_3["agents"]) == 3
    assert len(diag_3["agents"][0]["peer_distances"]) == 2
    assert len(session_3.step_all_agents_model()) == 3


def test_explain_and_sensitivities_multiagent() -> None:
    problem = NKLandscape(n=8, k=2, seed=7)
    strat = NeuralLocalSearchStrategy(policy_type="mlp", features="@basic,peer_deltas", n_agents=3)
    states = problem.sample_initial_states((3,))
    exp = explain_decision(strat, states, problem)
    assert exp["chosen_move"] >= 0
    assert len(exp["features_of_chosen_move"]) == strat.feature_config.get_num_features(3)

    # Also check with explicit group_ctx
    ctx = GroupContext(GroupConfig(n_agents=3), n_instances=1, n_restarts=1)
    assert ctx.n_agents == 3
    sens = compute_feature_sensitivities(strat, states, problem)
    assert len(sens) == strat.feature_config.get_num_features(3)


def test_cli_interpret_command() -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "interpret",
            "--cli",
            "--policy-type",
            "linear",
            "-f",
            "@basic",
            "-n",
            "8",
            "-k",
            "1",
            "-m",
            "1",
        ],
    )
    assert result.exit_code == 0
    assert "NeuroLS Model Interpretability" in result.output
    assert "Model Input Features" in result.output
    assert "Default Inputs Score" in result.output
    assert "Real NK Landscape" in result.output


def test_interpret_dashboard_discovers_experiment_checkpoints(tmp_path, monkeypatch) -> None:
    import numpy as np
    from streamlit.testing.v1 import AppTest

    from neurols.training.base import GenerationRecord, TrainResult
    from neurols.training.registry import save_model_checkpoint

    exp_ckpts = tmp_path / "experiments" / "benchmark" / "checkpoints"
    strat = NeuralLocalSearchStrategy(policy_type="mlp", features="ranked_delta", hidden_layers=(8, 4))
    weights = np.ones(strat.policy.num_parameters, dtype=np.float32) * 0.1
    strat.set_weights_vector(weights)
    train_res = TrainResult(
        best_weights=weights,
        best_fitness=0.75,
        history=[
            GenerationRecord(
                generation=0,
                best_fitness=0.75,
                gen_best_fitness=0.75,
                gen_mean_fitness=0.70,
                gen_std_fitness=0.02,
                sigma=0.5,
                elapsed_time=0.1,
            )
        ],
        total_generations=1,
        total_evaluations=4,
        total_time_seconds=0.1,
    )
    save_model_checkpoint(
        strategy=strat,
        train_result=train_res,
        experiment_name="benchmark_trained",
        model_name="ranked_M1",
        problem_config={"n": 12, "k": 2},
        base_dir=exp_ckpts,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NEUROLS_CKPT_DIR", raising=False)
    monkeypatch.delenv("NEUROLS_MODEL", raising=False)

    dash_path = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src"
        / "neurols"
        / "vis"
        / "dashboard.py"
    )
    at = AppTest.from_file(str(dash_path)).run(timeout=20)
    assert not at.exception
    select_options = at.sidebar.selectbox[0].options
    assert any("benchmark_trained/ranked_M1" in opt for opt in select_options)


def test_interpret_dashboard_restores_manifest_and_multiagent(tmp_path, monkeypatch) -> None:
    import numpy as np
    from streamlit.testing.v1 import AppTest

    from neurols.training.base import TrainResult
    from neurols.training.registry import save_model_checkpoint

    exp_ckpts = tmp_path / "experiments" / "peer_study" / "checkpoints"
    strat = NeuralLocalSearchStrategy(
        policy_type="mlp",
        features=["ranked_delta", "peer_deltas"],
        hidden_layers=(8, 4),
        n_agents=3,
    )
    weights = np.ones(strat.policy.num_parameters, dtype=np.float32) * 0.05
    strat.set_weights_vector(weights)
    train_res = TrainResult(
        best_weights=weights,
        best_fitness=0.81,
        history=[],
        total_generations=10,
        total_evaluations=100,
        total_time_seconds=1.0,
    )
    save_model_checkpoint(
        strategy=strat,
        train_result=train_res,
        experiment_name="multiagent_study",
        model_name="peer_M3",
        problem_config={"n": 24, "k": 5, "topology": "random", "seed": 123},
        base_dir=exp_ckpts,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NEUROLS_CKPT_DIR", raising=False)
    monkeypatch.setenv("NEUROLS_MODEL", "multiagent_study/peer_M3")

    dash_path = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src"
        / "neurols"
        / "vis"
        / "dashboard.py"
    )
    at = AppTest.from_file(str(dash_path)).run(timeout=20)
    assert not at.exception
    assert at.session_state["sidebar_n_agents"] == 3
    assert at.session_state["sidebar_nk_n"] == 24
    assert at.session_state["sidebar_nk_k"] == 5
    assert at.session_state["sidebar_nk_topology"] == "random"
    assert at.session_state["sidebar_nk_seed"] == 123
