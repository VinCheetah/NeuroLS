"""Tests for centralized storage (ModelStore, RunStore, naming) and experiment campaigns (YAML, Slurm, Collector)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from typer.testing import CliRunner

from neurols.cli.app import app
from neurols.experiments.planner import materialize_campaign
from neurols.experiments.schema import (
    BudgetSpec,
    CampaignSpec,
    ProblemSpec,
    SlurmConfig,
    StrategyEntry,
    TrainingSpec,
)
from neurols.experiments.slurm import (
    format_slurm_array_spec,
    generate_slurm_scripts,
)
from neurols.storage.model_store import ModelStore
from neurols.storage.naming import (
    budget_signature,
    canonical_model_id,
    canonical_run_id,
    comparison_group_key,
    problem_signature,
    slugify,
)
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.training.base import GenerationRecord, TrainResult

runner = CliRunner()


def test_canonical_naming_and_signatures() -> None:
    assert slugify("  ranked__approach  ") == "ranked_approach"
    assert problem_signature(32, 4, "random", 1) == "nk_N32_K4_rand"
    assert problem_signature(32, 4, "adjacent", 10) == "nk_N32_K4_adj_I10"
    assert budget_signature(steps=100) == "steps100"
    assert budget_signature(steps=100, budget=5000) == "steps100_evals5000"
    assert budget_signature(max_time=30.5) == "time30p5s"

    mid = canonical_model_id(
        name="ranked_approach__M3",
        policy_type="mlp",
        hidden_layers=(10, 5),
        features=["delta", "ranked_delta", "peer_deltas"],
        n=32,
        k=4,
        topology="random",
        n_agents=3,
        share_info=True,
        seed=42,
    )
    assert "___" not in mid
    assert mid == "ranked_approach__nk_N32_K4_rand__M3_sh__s42"

    g_key = comparison_group_key("nk_N32_K4_rand", "steps100", 3)
    assert g_key == "nk_N32_K4_rand__steps100__M3"

    r_id = canonical_run_id(
        strategy_name="MLP_Peer",
        problem_sig="nk_N32_K4_rand",
        budget_sig="steps100",
        n_agents=3,
        share_info=False,
        seed=42,
        is_group_aware=True,
    )
    assert r_id == "MLP_Peer__nk_N32_K4_rand__steps100__M3_nosh__s42"


def test_model_store_lifecycle(tmp_path: Path) -> None:
    store = ModelStore(tmp_path / "models")
    strat = NeuralLocalSearchStrategy(
        policy_type="mlp",
        features="@basic",
        hidden_layers=(6, 3),
        n_agents=2,
        max_steps=50,
        seed=7,
    )
    orig_weights = strat.get_weights_vector().copy()
    train_res = TrainResult(
        best_weights=orig_weights,
        best_fitness=0.789,
        history=[
            GenerationRecord(
                generation=0,
                best_fitness=0.789,
                gen_best_fitness=0.789,
                gen_mean_fitness=0.75,
                gen_std_fitness=0.02,
                sigma=0.5,
                elapsed_time=0.1,
            )
        ],
        total_generations=1,
        total_evaluations=4,
        total_time_seconds=0.1,
    )

    rec = store.save(
        strat,
        train_res,
        name="my_mlp",
        experiment="exp_alpha",
        problem_config={"n": 16, "k": 3, "topology": "random", "seed": 7},
        tags=["baseline", "nk16"],
        share_info=True,
        update_index=False,  # simulate Slurm parallel write
    )

    assert (rec.model_dir / "manifest.json").exists()
    assert (rec.model_dir / "weights.pt").exists()
    assert (rec.model_dir / "history.json").exists()

    # list() auto-rebuilds index when disk dirs differ from index.json
    listed = store.list(experiment="exp_alpha", policy_type="mlp", n=16, k=3, tag="nk16")
    assert len(listed) == 1
    assert listed[0].model_id == rec.model_id

    # Load weights and verify exact equality
    loaded_strat, loaded_rec = store.load(rec.model_id)
    assert loaded_rec.best_fitness == 0.789
    np.testing.assert_allclose(loaded_strat.get_weights_vector(), orig_weights, atol=1e-6)

    # Tag and rename
    tagged = store.tag(rec.model_id, add=["winner"], remove=["baseline"])
    assert "winner" in tagged.tags and "baseline" not in tagged.tags

    renamed = store.rename(rec.model_id, "winner_mlp_v1")
    assert renamed.model_id == "winner_mlp_v1"
    assert store.get("winner_mlp_v1").model_id == "winner_mlp_v1"

    # Delete
    assert store.delete("winner_mlp_v1") is True
    assert store.list() == []


def test_slurm_array_spec_and_script_generation(tmp_path: Path) -> None:
    assert format_slurm_array_spec([0, 1, 2, 5, 7, 8], max_concurrent=4) == "0-2,5,7-8%4"
    assert format_slurm_array_spec([3], max_concurrent=None) == "3"

    spec = CampaignSpec(
        name="slurm_test",
        workspace=str(tmp_path / "ws"),
        problems=[ProblemSpec(n=12, k=2, topology="random")],
        budgets=[BudgetSpec(steps=10)],
        agent_counts=[1, 2],
        sharing_modes=[True, False],
        restarts=2,
        seeds=[42],
        strategies=[
            StrategyEntry(name="HillClimber", type="classical"),
            StrategyEntry(
                name="MLP_Peer",
                type="neural",
                policy_type="mlp",
                hidden_layers=[6, 3],
                features="@basic,peer_deltas",
            ),
        ],
        training=TrainingSpec(enabled=False),
        slurm=SlurmConfig(partition="gpu_v100", gres="gpu:1", max_concurrent=8, modules=["cuda/12.1"]),
    )

    plan, cdir = materialize_campaign(spec, workspace=tmp_path / "ws")
    # HillClimber is classical -> 1 job for M=1, 1 job for M=2 (no share/noshare duplication)
    # MLP_Peer is group-aware -> 1 job for M=1, 2 jobs for M=2 (share + noshare)
    assert len(plan.jobs) == 5

    submit_sh, worker_sh, selected_ids = generate_slurm_scripts(plan, cdir)
    assert selected_ids == [0, 1, 2, 3, 4]
    assert submit_sh.exists() and worker_sh.exists()
    submit_txt = submit_sh.read_text(encoding="utf-8")
    worker_txt = worker_sh.read_text(encoding="utf-8")
    assert "#SBATCH --array=0-4%8" in submit_txt
    assert "#SBATCH --partition=gpu_v100" in submit_txt
    assert "#SBATCH --gres=gpu:1" in submit_txt
    assert "module load cuda/12.1" in worker_txt
    assert "neurols exp run" in worker_txt


def test_cli_full_campaign_and_collect_workflow(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    yaml_path = tmp_path / "mini_camp.yaml"

    # 1. exp init
    init_res = runner.invoke(app, ["exp", "init", "mini_camp", "--out", str(yaml_path)])
    assert init_res.exit_code == 0
    assert yaml_path.exists()

    # Edit YAML to a fast multi-agent, multi-seed micro-campaign
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    cfg["workspace"] = str(ws)
    cfg["problems"] = [{"n": 10, "k": 2, "topology": "random", "n_instances": 1}]
    cfg["budgets"] = [{"steps": 8}]
    cfg["agent_counts"] = [1, 2]
    cfg["sharing_modes"] = [True]
    cfg["restarts"] = 3
    cfg["seeds"] = [42, 43]
    cfg["training"] = {
        "enabled": True,
        "generations": 1,
        "popsize": 4,
        "eval_restarts": 2,
        "eval_steps": 6,
        "sigma0": 0.5,
        "save_models": True,
    }
    cfg["strategies"] = [
        {"name": "HillClimber", "type": "classical"},
        {"name": "TabuSearch", "type": "classical"},
        {
            "name": "Linear_Peer",
            "type": "neural",
            "policy_type": "linear",
            "features": "@basic,peer_deltas",
        },
    ]
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 2. exp plan
    plan_res = runner.invoke(app, ["exp", "plan", str(yaml_path), "--workspace", str(ws)])
    assert plan_res.exit_code == 0
    cdir = ws / "campaigns" / "mini_camp"
    assert (cdir / "plan.json").exists()

    # 3. exp run
    run_res = runner.invoke(app, ["exp", "run", str(cdir), "--device", "cpu"])
    assert run_res.exit_code == 0

    # 4. exp status
    st_res = runner.invoke(app, ["exp", "status", str(cdir)])
    assert st_res.exit_code == 0
    assert "100.0% done" in st_res.output

    # 5. models list should see the trained neural models saved during the campaign
    m_res = runner.invoke(app, ["models", "list", "--workspace", str(ws)])
    assert m_res.exit_code == 0
    assert "Linear_Peer" in m_res.output

    # 6. exp collect -> verify CSV, JSON, paired stats, Markdown, LaTeX, and plots!
    col_res = runner.invoke(app, ["exp", "collect", str(cdir)])
    assert col_res.exit_code == 0
    reports = cdir / "reports"
    assert (reports / "all_runs.csv").exists()
    assert (reports / "all_runs.json").exists()
    assert (reports / "tables.md").exists()
    assert (reports / "tables.tex").exists()

    g1 = reports / "groups" / "nk_N10_K2_rand__steps8__M1"
    g2 = reports / "groups" / "nk_N10_K2_rand__steps8__M2"
    assert (g1 / "summary.csv").exists()
    assert (g1 / "paired_stats.json").exists()
    assert (g1 / "table.tex").exists()
    assert (g1 / "plots" / "convergence.png").exists()
    assert (g1 / "plots" / "boxplots.png").exists()
    assert (g1 / "plots" / "ranks.png").exists()
    assert (g2 / "summary.csv").exists()

    # Cross-M scaling plot should be generated because M=1 and M=2 exist for same NK & budget
    assert (reports / "scaling" / "nk_N10_K2_rand__steps8" / "fitness_vs_agents.png").exists()

    # Verify paired stats used all 2 seeds * 3 restarts = 6 paired samples
    paired_data = json.loads((g1 / "paired_stats.json").read_text(encoding="utf-8"))
    assert paired_data["n_runs"] == 6
    assert len(paired_data["per_strategy"]) == 3


def test_cli_train_and_models_subcommands_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "ws_models"
    tr = runner.invoke(
        app,
        [
            "train",
            "--policy-type",
            "linear",
            "-n",
            "10",
            "-k",
            "1",
            "-g",
            "1",
            "-p",
            "4",
            "--eval-restarts",
            "2",
            "--eval-steps",
            "6",
            "--model-name",
            "fast_lin",
            "--tag",
            "smoke",
            "--workspace",
            str(ws),
            "--no-plot",
            "--device",
            "cpu",
        ],
    )
    assert tr.exit_code == 0
    assert "Saved to Model Store" in tr.output

    ls = runner.invoke(app, ["models", "list", "--workspace", str(ws), "--tag", "smoke"])
    assert ls.exit_code == 0
    assert "fast_lin" in ls.output

    show = runner.invoke(app, ["models", "show", "fast_lin", "--workspace", str(ws)])
    assert show.exit_code == 0
    assert "Model Specifications" in show.output

    ren = runner.invoke(app, ["models", "rename", "fast_lin", "fast_lin_v2", "--workspace", str(ws)])
    assert ren.exit_code == 0
    assert "fast_lin_v2" in ren.output

    reb = runner.invoke(app, ["models", "rebuild-index", "--workspace", str(ws)])
    assert reb.exit_code == 0

    dl = runner.invoke(app, ["models", "delete", "fast_lin_v2", "--workspace", str(ws)])
    assert dl.exit_code == 0
