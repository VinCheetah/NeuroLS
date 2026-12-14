# ruff: noqa: E402
"""Interactive Streamlit Dashboard for Neural Local Search Policy Analysis.

Provides:
- Faithfully restored checkpoint metadata, problem configuration, and network specifications.
- Flexible multi-curve 2D sensitivity plots parameterized by 1 or 2 features (e.g. peer_deltas).
- Interactive 3D surfaces, 3D curves, and 2D contour slices with optional 3rd-parameter overlays.
- Single-action feature control, linear contribution decomposition, and signed gradient attribution.
- Interactive NK Landscape rollout (single or multi-agent) with feature transfer.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
from pathlib import Path
from typing import Any

# Ensure neurols is on the Python path
ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from neurols.analysis.interpretability import (
    FeatureInspectionInfo,
    ModelInspector,
    RealNKSession,
    sample_feature_value,
)
from neurols.core.device import format_device_message, resolve_device
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.training.registry import DEFAULT_CHECKPOINT_ROOT, ModelManifest, list_saved_models

# ============================================================================
# Page Configuration & Theme-Adaptive CSS
# ============================================================================

st.set_page_config(
    page_title="NeuroLS • Analyse de Politique",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .neurols-header {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.75rem;
        padding-bottom: 0.6rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        margin-bottom: 0.9rem;
    }
    .neurols-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .neurols-model-tag {
        font-family: monospace;
        font-size: 0.85rem;
        opacity: 0.8;
    }
    .spec-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 1rem;
    }
    .spec-chip {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 6px;
        padding: 0.22rem 0.6rem;
        font-size: 0.8rem;
        line-height: 1.35;
    }
    .spec-chip b {
        font-weight: 600;
    }
    .score-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .score-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.7;
        font-weight: 600;
    }
    .score-value {
        font-size: 2.2rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
        margin: 0.15rem 0 0.35rem 0;
    }
    .badge-pos {
        background: rgba(16, 185, 129, 0.16);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-neg {
        background: rgba(239, 68, 68, 0.16);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .bit-row {
        display: flex;
        flex-wrap: wrap;
        gap: 3px;
        margin: 0.4rem 0 0.9rem 0;
    }
    .bit-cell {
        font-family: monospace;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 3px 7px;
        border-radius: 4px;
        border: 1px solid transparent;
    }
    .bit-1 {
        background: #2563EB;
        color: #FFFFFF;
    }
    .bit-0 {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border-color: rgba(148, 163, 184, 0.3);
    }
    .bit-chosen {
        outline: 2px solid #10B981;
        outline-offset: 1px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Color palettes for curves & 3D surfaces
CURVE_PALETTE = [
    "#2563EB",
    "#E11D48",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#4F46E5",
    "#65A30D",
    "#EA580C",
    "#0D9488",
    "#9333EA",
]

SURFACE_SCALES = [
    "RdBu",
    "Viridis",
    "Plasma",
    "Cividis",
    "Portland",
    "Tealrose",
]

PLOT_BASE_LAYOUT: dict[str, Any] = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(size=12),
    hoverlabel=dict(font_size=12),
)


# ============================================================================
# Helpers: Caching, Discovery & Feature Parsing
# ============================================================================


def _sigmoid(val: float) -> float:
    if val >= 0:
        z = math.exp(-val)
        return 1.0 / (1.0 + z)
    z = math.exp(val)
    return z / (1.0 + z)


def _transform_scores(scores: list[float], use_prob: bool) -> list[float]:
    if not use_prob:
        return scores
    return [_sigmoid(s) for s in scores]


def _transform_grid(grid: list[list[float]], use_prob: bool) -> list[list[float]]:
    if not use_prob:
        return grid
    return [[_sigmoid(v) for v in row] for row in grid]


def _format_num(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.3g}"


def _experiment_context_prefix(manifest: ModelManifest) -> str:
    """Extract parent experiment directory when checkpoint lives under experiments/<dir>/..."""
    if manifest.file_path is None:
        return ""
    parts = manifest.file_path.resolve().parts
    if "experiments" in parts:
        idx = parts.index("experiments")
        if idx + 1 < len(parts):
            candidate = parts[idx + 1]
            if candidate != manifest.experiment_name and candidate != "checkpoints":
                return f"{candidate} · "
    return ""


@st.cache_data(ttl=60, show_spinner=False)
def discover_saved_models(cwd: str, env_ckpt_dir: str = "") -> list[ModelManifest]:
    """Discover saved model checkpoints across CLI, registry, and experiment roots."""
    cwd_path = Path(cwd)
    search_roots: list[Path] = []
    if env_ckpt_dir:
        search_roots.append(Path(env_ckpt_dir))
    search_roots.extend(
        [
            cwd_path / DEFAULT_CHECKPOINT_ROOT,
            cwd_path / "experiments",
            ROOT_DIR / "checkpoints",
            ROOT_DIR / "experiments",
        ]
    )

    seen_paths: set[Path] = set()
    manifests: list[ModelManifest] = []
    for root in search_roots:
        for manifest in list_saved_models(root):
            if manifest.file_path is None:
                continue
            resolved = manifest.file_path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            manifests.append(manifest)

    manifests.sort(key=lambda m: m.created_at, reverse=True)
    return manifests


@st.cache_resource(show_spinner=False)
def load_inspector(
    model_path_or_name: str,
    policy_type: str = "mlp",
    features: str = "@basic",
    hidden_layers: tuple[int, ...] = (10, 5),
    n_agents: int = 1,
) -> ModelInspector:
    """Load or instantiate ModelInspector with caching."""
    if model_path_or_name == "CUSTOM":
        strat = NeuralLocalSearchStrategy(
            policy_type=policy_type,  # type: ignore[arg-type]
            features=features,
            hidden_layers=hidden_layers,
            n_agents=n_agents,
        )
        return ModelInspector(strat, n_agents=n_agents)
    return ModelInspector.from_checkpoint(model_path_or_name)


def _sync_manifest_nk_defaults(manifest: ModelManifest) -> None:
    """Populate sidebar NK and agent state from a checkpoint manifest."""
    prob = manifest.problem_config or {}
    st.session_state["sidebar_n_agents"] = max(int(manifest.n_agents or 1), 1)
    if manifest.n >= 4:
        st.session_state["sidebar_nk_n"] = int(manifest.n)
        st.session_state["sidebar_nk_k"] = min(max(int(manifest.k), 0), max(int(manifest.n) - 1, 0))
    topo = str(prob.get("topology") or prob.get("interaction_type") or "adjacent").lower()
    if topo in ("adjacent", "random"):
        st.session_state["sidebar_nk_topology"] = topo
    if "seed" in prob and prob["seed"] is not None:
        st.session_state["sidebar_nk_seed"] = int(prob["seed"])


def _sync_feature_widgets(model_key: str, values: dict[str, float]) -> None:
    """Update features_dict and synchronized widget keys cleanly."""
    st.session_state.features_dict = dict(values)
    for k, v in values.items():
        st.session_state[f"ctrl_{model_key}_{k}"] = float(v)
        for prefix in ("c2d_fz_", "s3d_fz_"):
            st.session_state.pop(f"{prefix}{k}", None)


def _parse_custom_values(raw: str, fallback: list[float]) -> list[float]:
    parsed: list[float] = []
    for tok in raw.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            parsed.append(float(tok))
        except ValueError:
            continue
    return parsed if parsed else fallback


def _render_param_values_selector(
    info: FeatureInspectionInfo,
    key_prefix: str,
    default_n_levels: int = 5,
) -> list[float]:
    """Render an intuitive value selector adapted to binary, discrete, or continuous features."""
    if info.is_binary:
        chosen = st.pills(
            f"Valeurs ({info.name})",
            options=[0.0, 1.0],
            default=[0.0, 1.0],
            format_func=_format_num,
            selection_mode="multi",
            key=f"{key_prefix}_bin",
        )
        return sorted(chosen) if chosen else [0.0, 1.0]

    if info.is_discrete:
        chosen = st.pills(
            f"Valeurs ({info.name})",
            options=[-1.0, 0.0, 1.0],
            default=[-1.0, 0.0, 1.0],
            format_func=lambda v: f"{int(v):+d}" if v != 0 else "0",
            selection_mode="multi",
            key=f"{key_prefix}_disc",
        )
        return sorted(chosen) if chosen else [-1.0, 0.0, 1.0]

    mode = st.radio(
        f"Échantillonnage ({info.name})",
        options=["Linéaire", "Manuel"],
        horizontal=True,
        key=f"{key_prefix}_mode",
        label_visibility="collapsed",
    )
    if mode == "Linéaire":
        c_n, c_lo, c_hi = st.columns([1.2, 1.0, 1.0])
        with c_n:
            n_lvl = st.number_input(
                "Niveaux",
                min_value=2,
                max_value=9,
                value=default_n_levels,
                step=1,
                key=f"{key_prefix}_nlvl",
            )
        with c_lo:
            v_lo = st.number_input(
                "Min", value=float(info.min_val), step=float(info.step_val), key=f"{key_prefix}_lo"
            )
        with c_hi:
            v_hi = st.number_input(
                "Max", value=float(info.max_val), step=float(info.step_val), key=f"{key_prefix}_hi"
            )
        if v_lo >= v_hi:
            v_hi = v_lo + 1.0
        return [round(float(v), 4) for v in np.linspace(v_lo, v_hi, int(n_lvl)).tolist()]

    default_vals = [
        round(float(v), 3) for v in np.linspace(info.min_val, info.max_val, default_n_levels)
    ]
    raw = st.text_input(
        f"Valeurs ({info.name})",
        value=", ".join(_format_num(v) for v in default_vals),
        key=f"{key_prefix}_manual",
    )
    return _parse_custom_values(raw, default_vals)


def _render_frozen_features_popover(
    inspector: ModelInspector,
    excluded: set[str],
    key_prefix: str,
) -> None:
    """Compact popover allowing live adjustment of fixed baseline features."""
    frozen_infos = [info for info in inspector.feature_infos if info.name not in excluded]
    if not frozen_infos:
        return
    with st.popover(f"Entrées fixes ({len(frozen_infos)})", width="content"):
        for info in frozen_infos:
            f_name = info.name
            cur = float(st.session_state.features_dict.get(f_name, info.default_val))
            if info.is_binary:
                val = st.segmented_control(
                    f_name,
                    options=[0.0, 1.0],
                    default=0.0 if cur < 0.5 else 1.0,
                    format_func=_format_num,
                    key=f"{key_prefix}_fz_{f_name}",
                )
                if val is not None:
                    st.session_state.features_dict[f_name] = float(val)
            elif info.is_discrete:
                default_d = -1.0 if cur < -0.5 else (0.0 if cur < 0.5 else 1.0)
                val = st.segmented_control(
                    f_name,
                    options=[-1.0, 0.0, 1.0],
                    default=default_d,
                    format_func=lambda v: f"{int(v):+d}" if v != 0 else "0",
                    key=f"{key_prefix}_fz_{f_name}",
                )
                if val is not None:
                    st.session_state.features_dict[f_name] = float(val)
            else:
                val = st.slider(
                    f_name,
                    min_value=float(info.min_val),
                    max_value=float(info.max_val),
                    value=float(np.clip(cur, info.min_val, info.max_val)),
                    step=float(info.step_val),
                    key=f"{key_prefix}_fz_{f_name}",
                )
                st.session_state.features_dict[f_name] = float(val)


# ============================================================================
# Session State Initialization
# ============================================================================


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "features_dict": {},
        "current_model_key": None,
        "nk_session": None,
        "selected_agent_idx": 0,
        "sidebar_n_agents": 1,
        "sidebar_nk_n": 12,
        "sidebar_nk_k": 2,
        "sidebar_nk_topology": "adjacent",
        "sidebar_nk_seed": 42,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


# ============================================================================
# Sidebar: Model Selection, Original Specs & NK Parameters
# ============================================================================

sb_head_l, sb_head_r = st.sidebar.columns([4, 1])
with sb_head_l:
    st.markdown("### Modèle")
with sb_head_r:
    if st.button("↻", help="Rafraîchir la liste des checkpoints", key="btn_refresh_models"):
        discover_saved_models.clear()
        st.rerun()

active_device = resolve_device(os.environ.get("NEUROLS_DEVICE"))
saved_models = discover_saved_models(
    cwd=str(Path.cwd()),
    env_ckpt_dir=os.environ.get("NEUROLS_CKPT_DIR", ""),
)

model_options: dict[str, str] = {}
manifest_by_ref: dict[str, ModelManifest] = {}
for m in saved_models:
    prefix = _experiment_context_prefix(m)
    n_tag = f", N={m.n}" if m.n > 0 else ""
    display = f"{prefix}{m.experiment_name}/{m.model_name} ({m.policy_type}, M={m.n_agents}{n_tag})"
    ref = str(m.file_path.resolve()) if m.file_path else f"{m.experiment_name}:{m.model_name}"
    if display in model_options:
        display = f"{display} [{m.created_at[:10]}]"
    model_options[display] = ref
    manifest_by_ref[ref] = m

model_options["Modèle personnalisé"] = "CUSTOM"

option_labels = list(model_options.keys())
default_idx = 0 if saved_models else len(option_labels) - 1
env_model_query = os.environ.get("NEUROLS_MODEL")
if env_model_query:
    for idx, label in enumerate(option_labels):
        ref = model_options[label]
        manifest = manifest_by_ref.get(ref)
        if ref == env_model_query or (
            manifest is not None
            and (
                manifest.model_name == env_model_query
                or f"{manifest.experiment_name}:{manifest.model_name}" == env_model_query
                or f"{manifest.experiment_name}/{manifest.model_name}" == env_model_query
            )
        ):
            default_idx = idx
            break

selected_model_label = st.sidebar.selectbox(
    "Checkpoint",
    options=option_labels,
    index=default_idx,
    label_visibility="collapsed",
)
model_ref = model_options[selected_model_label]
selected_manifest = manifest_by_ref.get(model_ref)

# Custom model controls
custom_policy = "mlp"
custom_features = "@basic,peer_deltas"
custom_hidden: tuple[int, ...] = (10, 5)
if model_ref == "CUSTOM":
    custom_policy = st.sidebar.selectbox("Architecture", ["linear", "mlp", "invariant"], index=1)
    if custom_policy != "linear":
        raw_hidden = st.sidebar.text_input("Couches cachées", value="10, 5")
        parsed_h = [int(x.strip()) for x in raw_hidden.split(",") if x.strip().isdigit()]
        custom_hidden = tuple(parsed_h) if parsed_h else (10, 5)
    custom_features = st.sidebar.text_input("Features", value="@basic,peer_deltas")
    custom_m = st.sidebar.slider("Agents (M)", min_value=1, max_value=12, key="sidebar_n_agents")
    model_key = f"CUSTOM:{custom_policy}:{custom_hidden}:{custom_features}:{custom_m}"
else:
    model_key = model_ref

# Restore original manifest defaults when switching models
if st.session_state.current_model_key != model_key and selected_manifest is not None:
    _sync_manifest_nk_defaults(selected_manifest)

# Load Inspector (always using native checkpoint n_agents to avoid weight shape mismatches)
try:
    inspector = load_inspector(
        model_ref,
        policy_type=custom_policy,
        features=custom_features,
        hidden_layers=custom_hidden,
        n_agents=int(st.session_state["sidebar_n_agents"]) if model_ref == "CUSTOM" else 1,
    )
except Exception as e:
    st.sidebar.error(f"Erreur de chargement : {e}")
    st.stop()

# Reset feature state on model switch
if st.session_state.current_model_key != model_key:
    st.session_state.current_model_key = model_key
    _sync_feature_widgets(model_key, inspector.get_default_feature_vector())
    st.session_state.nk_session = None

# Ensure all feature keys exist
for f_name, default_val in inspector.get_default_feature_vector().items():
    if f_name not in st.session_state.features_dict:
        st.session_state.features_dict[f_name] = default_val

# Sidebar: Original Network Metadata
if inspector.manifest is not None:
    mf = inspector.manifest
    sc = mf.strategy_config
    tc = mf.training_config
    pc = mf.problem_config
    with st.sidebar.expander("Informations d'origine", expanded=True):
        layers_str = (
            f" {tuple(sc.get('hidden_layers', []))}" if mf.policy_type != "linear" else ""
        )
        st.markdown(
            f"- **Politique** : `{mf.policy_type}{layers_str}` ({inspector.strategy.policy.num_parameters} params)\n"
            f"- **Entrées (F={len(inspector.feature_names)})** : `{mf.features_summary}`\n"
            f"- **Agents (M)** : `{mf.n_agents}`"
            + (f" · `share_info={tc['share_info']}`" if "share_info" in tc else "")
            + "\n"
            f"- **Problème** : `N={mf.n}`, `K={mf.k}`, `{pc.get('topology', pc.get('interaction_type', 'adjacent'))}`, `seed={pc.get('seed', '—')}`\n"
            f"- **Normalisation** : `remix={sc.get('remix', True)}`, `rescale={sc.get('rescale', True)}`\n"
            f"- **Arrêt** : `max_steps={mf.stopping_conditions.get('max_steps', '—')}`, `local_opt={mf.stopping_conditions.get('stop_at_local_optimum', False)}`\n"
            f"- **Entraînement** : `best={mf.best_fitness:.4f}`, `{mf.metrics.get('total_generations', '—')} gén.`, `pop={tc.get('popsize', '—')}`, `σ₀={tc.get('sigma0', '—')}`"
        )

# Sidebar: NK Landscape Configuration (for Simulation NK tab)
st.sidebar.markdown("---")
st.sidebar.markdown("### Paysage NK (Simulation)")

native_m = inspector.n_agents
can_vary_m = model_ref == "CUSTOM" or inspector.supports_agent_count(native_m + 1)
if model_ref != "CUSTOM":
    if can_vary_m:
        max_m = max(12, native_m)
        st.session_state["sidebar_n_agents"] = min(
            max(int(st.session_state["sidebar_n_agents"]), 1), max_m
        )
        sim_n_agents = st.sidebar.slider(
            "Agents (M)", min_value=1, max_value=max_m, key="sidebar_n_agents"
        )
    else:
        sim_n_agents = native_m
        st.sidebar.caption(f"Agents (M) : **{native_m}** *(fixé par les entrées du réseau)*")
else:
    sim_n_agents = int(st.session_state["sidebar_n_agents"])

max_nk_n = max(128, int(st.session_state["sidebar_nk_n"]))
nk_n = int(
    st.sidebar.number_input(
        "Dimension N", min_value=4, max_value=max_nk_n, step=1, key="sidebar_nk_n"
    )
)
if st.session_state["sidebar_nk_k"] > max(nk_n - 1, 0):
    st.session_state["sidebar_nk_k"] = max(nk_n - 1, 0)
nk_k = int(
    st.sidebar.slider("Épistasie K", min_value=0, max_value=max(nk_n - 1, 0), key="sidebar_nk_k")
)
nk_topology = st.sidebar.selectbox(
    "Topologie", ["adjacent", "random"], key="sidebar_nk_topology"
)
nk_seed = int(st.sidebar.number_input("Seed NK", step=1, key="sidebar_nk_seed"))

sb_b1, sb_b2 = st.sidebar.columns(2)
with sb_b1:
    if st.button("Nouveau NK", width="stretch"):
        st.session_state.nk_session = None
with sb_b2:
    if selected_manifest is not None and st.button("↺ Origine", width="stretch"):
        _sync_manifest_nk_defaults(selected_manifest)
        st.session_state.nk_session = None
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(format_device_message(active_device))


# ============================================================================
# Top Identity Bar
# ============================================================================

model_display_name = (
    f"{inspector.manifest.experiment_name}/{inspector.manifest.model_name}"
    if inspector.manifest
    else f"custom/{inspector.strategy.policy_type}"
)
st.markdown(
    f'<div class="neurols-header">'
    f'<span class="neurols-title">NeuroLS · Analyse de Politique</span>'
    f'<span class="neurols-model-tag">{model_display_name}</span>'
    f"</div>",
    unsafe_allow_html=True,
)

chips: list[str] = [
    f"<b>Politique</b> {inspector.strategy.policy_type}"
    + (
        f" {list(inspector.strategy.hidden_layers)}"
        if inspector.strategy.policy_type != "linear"
        else ""
    ),
    f"<b>Paramètres</b> {inspector.strategy.policy.num_parameters}",
    f"<b>Entrées</b> F={len(inspector.feature_names)}",
    f"<b>Agents</b> M={inspector.n_agents}",
]
if inspector.manifest is not None:
    mf = inspector.manifest
    topo_orig = mf.problem_config.get(
        "topology", mf.problem_config.get("interaction_type", "adjacent")
    )
    if mf.n > 0:
        chips.append(f"<b>NK d'origine</b> N={mf.n}, K={mf.k}, {topo_orig}")
    chips.append(f"<b>Fitness entraînée</b> {mf.best_fitness:.4f}")
    if mf.metrics.get("total_generations") is not None:
        chips.append(f"<b>Générations</b> {mf.metrics['total_generations']}")

chips_html = "".join(f'<span class="spec-chip">{c}</span>' for c in chips)
st.markdown(f'<div class="spec-strip">{chips_html}</div>', unsafe_allow_html=True)


# ============================================================================
# Fragment 1: Courbes 2D (Multi-Courbes Flexibles)
# ============================================================================


@st.fragment
def render_curves_2d_tab() -> None:
    f_names = inspector.feature_names
    n_feats = len(f_names)

    # Top control row
    c_x, c_y_mode, c_cmp, c_fz = st.columns([2.2, 1.5, 2.0, 1.3], vertical_alignment="bottom")
    with c_x:
        target_feat = st.selectbox("Axe X", options=f_names, index=0, key="c2d_feat_x")
    with c_y_mode:
        y_mode = st.segmented_control(
            "Ordonnée",
            options=["Score", "σ(Score)"],
            default="Score",
            key="c2d_y_mode",
        )
        use_prob = y_mode == "σ(Score)"
    with c_cmp:
        cmp_options = ["Unique"]
        if n_feats >= 2:
            cmp_options.append("1 paramètre")
        if n_feats >= 3:
            cmp_options.append("2 paramètres")
        cmp_mode = st.segmented_control(
            "Séries",
            options=cmp_options,
            default="1 paramètre" if n_feats >= 2 else "Unique",
            key="c2d_cmp_mode",
        )
        cmp_mode = cmp_mode or "Unique"

    target_info = inspector.get_feature_info(target_feat)
    other_feats = [f for f in f_names if f != target_feat]

    # Parameterized series selection
    series_configs: list[tuple[str, dict[str, float]]] = []
    varied_feats: set[str] = {target_feat}

    if cmp_mode in ("1 paramètre", "2 paramètres") and other_feats:
        with st.container(border=True):
            if cmp_mode == "1 paramètre":
                p1_col, v1_col = st.columns([1.4, 3.0], vertical_alignment="center")
                with p1_col:
                    p1_feat = st.selectbox("Paramètre", options=other_feats, key="c2d_p1")
                p1_info = inspector.get_feature_info(p1_feat)
                varied_feats.add(p1_feat)
                with v1_col:
                    p1_vals = _render_param_values_selector(
                        p1_info, key_prefix=f"c2d_p1_{p1_feat}", default_n_levels=5
                    )
                for v1 in p1_vals:
                    series_configs.append((f"{p1_feat} = {_format_num(v1)}", {p1_feat: v1}))
            else:
                p_col1, p_col2 = st.columns(2, gap="medium")
                with p_col1:
                    p1_feat = st.selectbox("Paramètre 1", options=other_feats, index=0, key="c2d_p1m")
                    p1_info = inspector.get_feature_info(p1_feat)
                    p1_vals = _render_param_values_selector(
                        p1_info, key_prefix=f"c2d_p1m_{p1_feat}", default_n_levels=3
                    )
                other_p2 = [f for f in other_feats if f != p1_feat]
                with p_col2:
                    p2_feat = st.selectbox("Paramètre 2", options=other_p2, index=0, key="c2d_p2m")
                    p2_info = inspector.get_feature_info(p2_feat)
                    p2_vals = _render_param_values_selector(
                        p2_info, key_prefix=f"c2d_p2m_{p2_feat}", default_n_levels=3
                    )
                varied_feats.update((p1_feat, p2_feat))

                filter_valid_peers = False
                if p1_info.canonical_name == "peer_deltas" and p2_info.canonical_name == "peer_deltas":
                    filter_valid_peers = st.checkbox(
                        "Combinaisons physiques (au plus un 0 = soi)",
                        value=True,
                        key="c2d_valid_peers",
                    )

                for v1, v2 in itertools.product(p1_vals, p2_vals):
                    if filter_valid_peers and v1 == 0.0 and v2 == 0.0:
                        continue
                    lbl = f"{p1_feat}={_format_num(v1)}, {p2_feat}={_format_num(v2)}"
                    series_configs.append((lbl, {p1_feat: v1, p2_feat: v2}))

    with c_fz:
        _render_frozen_features_popover(inspector, excluded=varied_feats, key_prefix="c2d")

    # Secondary options bar (bounds, resolution, overlays)
    opt_c1, opt_c2, opt_c3, opt_c4, opt_c5 = st.columns(
        [1.1, 1.1, 1.2, 1.2, 1.2], vertical_alignment="center"
    )
    with opt_c1:
        x_min = st.number_input(
            "X min", value=float(target_info.min_val), step=0.1, key=f"c2d_xmin_{target_feat}"
        )
    with opt_c2:
        x_max = st.number_input(
            "X max", value=float(target_info.max_val), step=0.1, key=f"c2d_xmax_{target_feat}"
        )
    with opt_c3:
        n_pts = st.slider("Points", min_value=25, max_value=300, value=120, step=5, key="c2d_npts")
    with opt_c4:
        show_zeros = st.checkbox("Seuils S = 0", value=True, key="c2d_zeros")
    with opt_c5:
        show_curr = st.checkbox("Point courant", value=True, key="c2d_curr")

    # Compute curves in a single batched forward pass
    multi_res = inspector.compute_sensitivity_curves(
        target_feature=target_feat,
        base_features=st.session_state.features_dict,
        series_configs=series_configs,
        min_val=x_min,
        max_val=x_max,
        num_points=n_pts,
    )

    # Metrics row for single-curve mode
    if len(multi_res.curves) == 1:
        c0 = multi_res.curves[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("X courant", f"{multi_res.current_x:.3f}")
        disp_curr = _sigmoid(multi_res.current_score) if use_prob else multi_res.current_score
        m2.metric("σ(S)" if use_prob else "Score S(X)", f"{disp_curr:+.4f}" if not use_prob else f"{disp_curr:.2%}")
        m3.metric("Pente ∂S/∂X", f"{multi_res.local_gradient:+.4f}")
        z_str = ", ".join(f"{z:.3f}" for z in c0.zero_crossings) if c0.zero_crossings else "Aucun"
        m4.metric("Seuil(s) S = 0", z_str)

    # Build Plotly figure
    fig = go.Figure()
    ref_y = 0.5 if use_prob else 0.0
    fig.add_hline(
        y=ref_y,
        line_dash="dash",
        line_color="rgba(148, 163, 184, 0.75)",
        line_width=1.2,
    )

    n_curves = len(multi_res.curves)
    for idx, series in enumerate(multi_res.curves):
        color = CURVE_PALETTE[idx % len(CURVE_PALETTE)]
        y_vals = _transform_scores(series.scores, use_prob)
        fig.add_trace(
            go.Scatter(
                x=multi_res.x_values,
                y=y_vals,
                mode="lines",
                name=series.label,
                line=dict(color=color, width=2.6 if n_curves <= 5 else 2.0),
                hovertemplate=(
                    f"<b>{series.label}</b><br>"
                    f"{target_feat}: %{{x:.3f}}<br>"
                    + ("σ(S): %{y:.2%}" if use_prob else "Score: %{y:+.4f}")
                    + "<extra></extra>"
                ),
            )
        )
        if show_zeros and series.zero_crossings:
            fig.add_trace(
                go.Scatter(
                    x=series.zero_crossings,
                    y=[ref_y] * len(series.zero_crossings),
                    mode="markers",
                    name=f"S=0 ({series.label})",
                    showlegend=False,
                    marker=dict(color=color, size=8, symbol="circle-open", line=dict(width=2)),
                    hovertemplate=f"<b>Seuil S=0</b> ({series.label})<br>{target_feat} = %{{x:.3f}}<extra></extra>",
                )
            )

    if show_curr:
        curr_y = _sigmoid(multi_res.current_score) if use_prob else multi_res.current_score
        fig.add_trace(
            go.Scatter(
                x=[multi_res.current_x],
                y=[curr_y],
                mode="markers",
                name="Point courant",
                marker=dict(
                    color="#F59E0B",
                    size=11,
                    symbol="diamond",
                    line=dict(color="#111827", width=1.5),
                ),
                hovertemplate=(
                    f"<b>Point courant</b><br>{target_feat}: %{{x:.3f}}<br>"
                    + ("σ(S): %{y:.2%}" if use_prob else "Score: %{y:+.4f}")
                    + "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        **PLOT_BASE_LAYOUT,
        xaxis_title=target_feat,
        yaxis_title="Probabilité σ(S)" if use_prob else "Score (logit)",
        hovermode="closest",
        height=470,
        margin=dict(l=45, r=20, t=20, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        xaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.18)"),
    )
    st.plotly_chart(fig, width="stretch")

    # Compact summary table for multi-curve mode
    if n_curves > 1:
        rows = []
        for s in multi_res.curves:
            rows.append(
                {
                    "Série": s.label,
                    "Min": round(_sigmoid(s.min_score) if use_prob else s.min_score, 4),
                    "Max": round(_sigmoid(s.max_score) if use_prob else s.max_score, 4),
                    "Seuil(s) S = 0": ", ".join(f"{z:.3f}" for z in s.zero_crossings) or "—",
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)


# ============================================================================
# Fragment 2: Surface & Courbes 3D
# ============================================================================


@st.fragment
def render_surface_3d_tab() -> None:
    f_names = inspector.feature_names
    if len(f_names) < 2:
        st.info("La visualisation 3D requiert au moins 2 entrées dans le modèle.")
        return

    c_x, c_y, c_view, c_z, c_fz = st.columns(
        [1.6, 1.6, 2.0, 1.3, 1.2], vertical_alignment="bottom"
    )
    with c_x:
        feat_x = st.selectbox("Axe X", options=f_names, index=0, key="s3d_fx")
    other_for_y = [f for f in f_names if f != feat_x]
    with c_y:
        feat_y = st.selectbox("Axe Y", options=other_for_y, index=0, key="s3d_fy")
    with c_view:
        view_mode = st.segmented_control(
            "Rendu",
            options=["Surface 3D", "Courbes 3D", "Contours 2D"],
            default="Surface 3D",
            key="s3d_view",
        )
        view_mode = view_mode or "Surface 3D"
    with c_z:
        z_mode = st.segmented_control(
            "Axe Z",
            options=["Score", "σ(Score)"],
            default="Score",
            key="s3d_zmode",
        )
        use_prob = z_mode == "σ(Score)"

    info_x = inspector.get_feature_info(feat_x)
    info_y = inspector.get_feature_info(feat_y)

    # Optional 3rd parameter slicing (for M >= 2 / F >= 3 models)
    remaining_for_p3 = [f for f in f_names if f not in (feat_x, feat_y)]
    slice_configs: list[tuple[str, dict[str, float]]] = []
    varied_feats: set[str] = {feat_x, feat_y}

    if remaining_for_p3:
        with st.container(border=True):
            p3_c1, p3_c2 = st.columns([1.4, 3.0], vertical_alignment="center")
            with p3_c1:
                p3_choice = st.selectbox(
                    "3e paramètre (tranches)",
                    options=["Aucun", *remaining_for_p3],
                    index=0,
                    key="s3d_p3",
                )
            if p3_choice != "Aucun":
                p3_info = inspector.get_feature_info(p3_choice)
                varied_feats.add(p3_choice)
                with p3_c2:
                    p3_vals = _render_param_values_selector(
                        p3_info, key_prefix=f"s3d_p3_{p3_choice}", default_n_levels=3
                    )
                for v3 in p3_vals:
                    slice_configs.append((f"{p3_choice} = {_format_num(v3)}", {p3_choice: v3}))

    with c_fz:
        _render_frozen_features_popover(inspector, excluded=varied_feats, key_prefix="s3d")

    # Compact bounds & rendering options row
    b1, b2, b3, b4, b5 = st.columns([1.2, 1.1, 1.1, 1.1, 1.1], vertical_alignment="center")
    with b1:
        with st.popover("Bornes X / Y"):
            x_min = st.number_input("X min", value=float(info_x.min_val), step=0.1, key=f"s3d_xmin_{feat_x}")
            x_max = st.number_input("X max", value=float(info_x.max_val), step=0.1, key=f"s3d_xmax_{feat_x}")
            y_min = st.number_input("Y min", value=float(info_y.min_val), step=0.1, key=f"s3d_ymin_{feat_y}")
            y_max = st.number_input("Y max", value=float(info_y.max_val), step=0.1, key=f"s3d_ymax_{feat_y}")
    with b2:
        grid_res = st.slider("Résolution", min_value=12, max_value=55, value=30, step=2, key="s3d_res")
    with b3:
        show_zero_plane = st.checkbox(
            "Plan Z = 0" if not use_prob else "Plan σ = 0.5",
            value=True,
            disabled=(view_mode == "Contours 2D"),
            key="s3d_zplane",
        )
    with b4:
        show_proj = st.checkbox(
            "Contours au sol",
            value=True,
            disabled=(view_mode != "Surface 3D"),
            key="s3d_proj",
        )
    with b5:
        show_curr_3d = st.checkbox("Point courant", value=True, key="s3d_curr")

    # Choose explicit Y values for 3D curves when Y is discrete/binary
    explicit_y: list[float] | None = None
    grid_size_y = grid_res
    if view_mode == "Courbes 3D":
        if info_y.is_binary:
            explicit_y = [0.0, 1.0]
        elif info_y.is_discrete:
            explicit_y = [-1.0, 0.0, 1.0]
        else:
            grid_size_y = min(grid_res, 11)
    elif view_mode == "Surface 3D" and (info_y.is_binary or info_y.is_discrete):
        explicit_y = [0.0, 1.0] if info_y.is_binary else [-1.0, 0.0, 1.0]

    surf_res = inspector.compute_sensitivity_surfaces(
        feat1=feat_x,
        feat2=feat_y,
        base_features=st.session_state.features_dict,
        slice_configs=slice_configs,
        range1=(x_min, x_max),
        range2=(y_min, y_max),
        grid_size_x=grid_res,
        grid_size_y=grid_size_y,
        explicit_y=explicit_y,
    )

    z_label = "σ(Score)" if use_prob else "Score (logit)"
    ref_z = 0.5 if use_prob else 0.0
    cx, cy, cz_raw = surf_res.current_point
    cz = _sigmoid(cz_raw) if use_prob else cz_raw
    n_slices = len(surf_res.slices)

    if view_mode == "Surface 3D":
        fig = go.Figure()
        for idx, sl in enumerate(surf_res.slices):
            z_grid = _transform_grid(sl.scores_grid, use_prob)
            opacity = 0.94 if n_slices == 1 else max(0.55, 0.85 - 0.08 * idx)
            cscale = SURFACE_SCALES[idx % len(SURFACE_SCALES)]
            contours_cfg = (
                dict(z=dict(show=True, usecolormap=True, project_z=True))
                if (show_proj and n_slices == 1)
                else None
            )
            fig.add_trace(
                go.Surface(
                    x=surf_res.grid_x,
                    y=surf_res.grid_y,
                    z=z_grid,
                    name=sl.label,
                    colorscale=cscale,
                    reversescale=(cscale == "RdBu"),
                    opacity=opacity,
                    showscale=(idx == 0),
                    colorbar=dict(title=z_label, len=0.72) if idx == 0 else None,
                    contours=contours_cfg,
                    hovertemplate=(
                        f"<b>{sl.label}</b><br>"
                        f"{feat_x}: %{{x:.3f}}<br>"
                        f"{feat_y}: %{{y:.3f}}<br>"
                        f"{z_label}: %{{z:.4f}}<extra></extra>"
                    ),
                )
            )

        if show_zero_plane:
            z_plane = [[ref_z, ref_z], [ref_z, ref_z]]
            fig.add_trace(
                go.Surface(
                    x=[surf_res.grid_x[0], surf_res.grid_x[-1]],
                    y=[surf_res.grid_y[0], surf_res.grid_y[-1]],
                    z=z_plane,
                    name=f"Z = {ref_z}",
                    showscale=False,
                    opacity=0.22,
                    colorscale=[[0, "#94A3B8"], [1, "#94A3B8"]],
                    hoverinfo="skip",
                )
            )

        if show_curr_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=[cx],
                    y=[cy],
                    z=[cz],
                    mode="markers",
                    name="Point courant",
                    marker=dict(size=6, color="#F59E0B", symbol="diamond", line=dict(color="#111827", width=1)),
                )
            )

        fig.update_layout(
            **PLOT_BASE_LAYOUT,
            height=580,
            margin=dict(l=0, r=0, t=20, b=0),
            scene=dict(
                xaxis_title=feat_x,
                yaxis_title=feat_y,
                zaxis_title=z_label,
                camera=dict(eye=dict(x=1.55, y=-1.55, z=1.15)),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch")

    elif view_mode == "Courbes 3D":
        fig = go.Figure()
        for s_idx, sl in enumerate(surf_res.slices):
            z_grid = _transform_grid(sl.scores_grid, use_prob)
            for y_idx, y_val in enumerate(surf_res.grid_y):
                color = (
                    CURVE_PALETTE[s_idx % len(CURVE_PALETTE)]
                    if n_slices > 1
                    else CURVE_PALETTE[y_idx % len(CURVE_PALETTE)]
                )
                trace_name = (
                    sl.label if n_slices > 1 else f"{feat_y} = {_format_num(y_val)}"
                )
                fig.add_trace(
                    go.Scatter3d(
                        x=surf_res.grid_x,
                        y=[y_val] * len(surf_res.grid_x),
                        z=z_grid[y_idx],
                        mode="lines",
                        name=trace_name,
                        legendgroup=sl.label if n_slices > 1 else str(y_idx),
                        showlegend=(y_idx == 0) if n_slices > 1 else True,
                        line=dict(color=color, width=5),
                        hovertemplate=(
                            f"<b>{sl.label}</b><br>"
                            f"{feat_x}: %{{x:.3f}}<br>"
                            f"{feat_y}: %{{y:.3f}}<br>"
                            f"{z_label}: %{{z:.4f}}<extra></extra>"
                        ),
                    )
                )

        if show_zero_plane:
            fig.add_trace(
                go.Surface(
                    x=[surf_res.grid_x[0], surf_res.grid_x[-1]],
                    y=[surf_res.grid_y[0], surf_res.grid_y[-1]],
                    z=[[ref_z, ref_z], [ref_z, ref_z]],
                    showscale=False,
                    opacity=0.18,
                    colorscale=[[0, "#94A3B8"], [1, "#94A3B8"]],
                    hoverinfo="skip",
                )
            )

        if show_curr_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=[cx],
                    y=[cy],
                    z=[cz],
                    mode="markers",
                    name="Point courant",
                    marker=dict(size=6, color="#F59E0B", symbol="diamond"),
                )
            )

        fig.update_layout(
            **PLOT_BASE_LAYOUT,
            height=580,
            margin=dict(l=0, r=0, t=20, b=0),
            scene=dict(
                xaxis_title=feat_x,
                yaxis_title=feat_y,
                zaxis_title=z_label,
                camera=dict(eye=dict(x=1.6, y=-1.6, z=1.1)),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch")

    else:
        # 2D Contours (single or multi-panel when 3rd parameter slices exist)
        cols_n = min(n_slices, 3)
        rows_n = math.ceil(n_slices / cols_n)
        fig = make_subplots(
            rows=rows_n,
            cols=cols_n,
            subplot_titles=[sl.label for sl in surf_res.slices] if n_slices > 1 else None,
            horizontal_spacing=0.08,
            vertical_spacing=0.12,
        )
        all_vals = [
            v
            for sl in surf_res.slices
            for row in _transform_grid(sl.scores_grid, use_prob)
            for v in row
        ]
        zmin_g, zmax_g = min(all_vals), max(all_vals)

        for idx, sl in enumerate(surf_res.slices):
            r = idx // cols_n + 1
            c = idx % cols_n + 1
            z_grid = _transform_grid(sl.scores_grid, use_prob)
            fig.add_trace(
                go.Contour(
                    x=surf_res.grid_x,
                    y=surf_res.grid_y,
                    z=z_grid,
                    zmin=zmin_g,
                    zmax=zmax_g,
                    colorscale="RdBu",
                    reversescale=True,
                    contours=dict(showlabels=True),
                    showscale=(idx == 0),
                    colorbar=dict(title=z_label) if idx == 0 else None,
                ),
                row=r,
                col=c,
            )
            if show_curr_3d:
                fig.add_trace(
                    go.Scatter(
                        x=[cx],
                        y=[cy],
                        mode="markers",
                        showlegend=(idx == 0),
                        name="Point courant",
                        marker=dict(
                            color="#F59E0B",
                            size=9,
                            symbol="diamond",
                            line=dict(color="#111827", width=1.5),
                        ),
                    ),
                    row=r,
                    col=c,
                )
            fig.update_xaxes(title_text=feat_x, row=r, col=c)
            if c == 1:
                fig.update_yaxes(title_text=feat_y, row=r, col=c)

        fig.update_layout(
            **PLOT_BASE_LAYOUT,
            height=460 * rows_n,
            margin=dict(l=45, r=20, t=35, b=45),
        )
        st.plotly_chart(fig, width="stretch")


# ============================================================================
# Fragment 3: Contrôle & Attribution
# ============================================================================


@st.fragment
def render_control_tab() -> None:
    tb1, tb2, tb3, _ = st.columns([1.1, 1.1, 1.1, 4.7])
    with tb1:
        if st.button("Aléatoire", width="stretch", key="btn_rnd_all"):
            _sync_feature_widgets(model_key, inspector.sample_random_feature_vector())
            st.rerun(scope="fragment")
    with tb2:
        if st.button("Zéro", width="stretch", key="btn_zero_all"):
            _sync_feature_widgets(model_key, {k: 0.0 for k in inspector.feature_names})
            st.rerun(scope="fragment")
    with tb3:
        if st.button("Défaut", width="stretch", key="btn_def_all"):
            _sync_feature_widgets(model_key, inspector.get_default_feature_vector())
            st.rerun(scope="fragment")

    col_in, col_out = st.columns([1.25, 1.0], gap="large")

    with col_in:
        groups = [
            ("Action", [i for i in inspector.feature_infos if i.category == "action"]),
            ("Agent / Groupe", [i for i in inspector.feature_infos if i.category == "agent"]),
            ("Contexte", [i for i in inspector.feature_infos if i.category == "context"]),
        ]
        for g_title, infos in groups:
            if not infos:
                continue
            st.markdown(f"##### {g_title}")
            for info in infos:
                f_name = info.name
                w_key = f"ctrl_{model_key}_{f_name}"
                cur_val = float(st.session_state.features_dict.get(f_name, info.default_val))
                if w_key not in st.session_state:
                    st.session_state[w_key] = cur_val

                fc1, fc2 = st.columns([5.2, 0.7], vertical_alignment="bottom")
                with fc1:
                    if info.is_binary:
                        val = st.segmented_control(
                            f_name,
                            options=[0.0, 1.0],
                            format_func=_format_num,
                            key=w_key,
                            help=f"{info.description} · {info.formula}",
                        )
                        if val is not None:
                            st.session_state.features_dict[f_name] = float(val)
                    elif info.is_discrete:
                        val = st.segmented_control(
                            f_name,
                            options=[-1.0, 0.0, 1.0],
                            format_func=lambda v: f"{int(v):+d}" if v != 0 else "0",
                            key=w_key,
                            help=f"{info.description} · {info.formula}",
                        )
                        if val is not None:
                            st.session_state.features_dict[f_name] = float(val)
                    else:
                        val = st.slider(
                            f_name,
                            min_value=float(info.min_val),
                            max_value=float(info.max_val),
                            step=float(info.step_val),
                            key=w_key,
                            help=f"{info.description} · {info.formula}",
                        )
                        st.session_state.features_dict[f_name] = float(val)
                with fc2:
                    if st.button("🎲", key=f"rnd_{model_key}_{f_name}", help=f"Aléatoire ({f_name})"):
                        sampled = sample_feature_value(f_name)
                        st.session_state.features_dict[f_name] = sampled
                        st.session_state[w_key] = sampled
                        st.rerun(scope="fragment")

    with col_out:
        eval_res = inspector.evaluate_single_action(st.session_state.features_dict)
        badge_cls = "badge-pos" if eval_res.is_positive else "badge-neg"
        verdict = "Favorisée (S > 0)" if eval_res.is_positive else "Défavorisée (S ≤ 0)"
        prob = eval_res.confidence_probability or _sigmoid(eval_res.score)

        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-label">Sortie du réseau (Logit)</div>
                <div class="score-value">{eval_res.score:+.4f}</div>
                <span class="{badge_cls}">{verdict}</span>
                <span style="margin-left: 0.7rem; font-size: 0.85rem; opacity: 0.8;">
                    σ(S) = <b>{prob:.2%}</b>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Linear exact decomposition
        if eval_res.linear_breakdown is not None:
            st.markdown("##### Contributions linéaires (wᵢ · xᵢ)")
            items = list(eval_res.linear_breakdown.items())
            if eval_res.linear_bias is not None:
                items.append(("biais", eval_res.linear_bias))
            names = [it[0] for it in items]
            contribs = [it[1] for it in items]
            colors = ["#10B981" if c >= 0 else "#EF4444" for c in contribs]

            fig_lin = go.Figure(
                go.Bar(
                    x=contribs,
                    y=names,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{c:+.3f}" for c in contribs],
                    textposition="auto",
                )
            )
            fig_lin.update_layout(
                **PLOT_BASE_LAYOUT,
                margin=dict(l=10, r=10, t=8, b=30),
                height=max(200, 34 * len(names) + 40),
                xaxis_title="Contribution",
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_lin, width="stretch")

        # Signed gradient sensitivities
        st.markdown("##### Sensibilité locale (∂S / ∂xᵢ)")
        signed = eval_res.signed_gradients or eval_res.feature_sensitivities
        sens_items = sorted(signed.items(), key=lambda x: abs(x[1]), reverse=True)
        s_names = [it[0] for it in sens_items]
        s_vals = [it[1] for it in sens_items]
        s_colors = ["#10B981" if v >= 0 else "#EF4444" for v in s_vals]

        fig_sens = go.Figure(
            go.Bar(
                x=s_vals,
                y=s_names,
                orientation="h",
                marker_color=s_colors,
                text=[f"{v:+.3f}" for v in s_vals],
                textposition="auto",
                hovertemplate="<b>%{y}</b><br>∂S/∂x = %{x:+.4f}<extra></extra>",
            )
        )
        fig_sens.add_vline(x=0, line_color="rgba(148,163,184,0.6)", line_width=1)
        fig_sens.update_layout(
            **PLOT_BASE_LAYOUT,
            margin=dict(l=10, r=10, t=8, b=30),
            height=max(210, 34 * len(s_names) + 40),
            xaxis_title="Gradient ∂S/∂x",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_sens, width="stretch")

        # Training convergence history if present in checkpoint
        if inspector.manifest and inspector.manifest.training_history:
            with st.expander("Courbe d'entraînement d'origine"):
                hist = inspector.manifest.training_history
                gens = [h.get("generation", i) for i, h in enumerate(hist)]
                best_f = [h.get("best_fitness") for h in hist]
                mean_f = [h.get("gen_mean_fitness") for h in hist]
                fig_h = go.Figure()
                if any(v is not None for v in best_f):
                    fig_h.add_trace(
                        go.Scatter(
                            x=gens,
                            y=best_f,
                            mode="lines",
                            name="Meilleure",
                            line=dict(color="#10B981", width=2.2),
                        )
                    )
                if any(v is not None for v in mean_f):
                    fig_h.add_trace(
                        go.Scatter(
                            x=gens,
                            y=mean_f,
                            mode="lines",
                            name="Moyenne",
                            line=dict(color="#2563EB", width=1.6, dash="dot"),
                        )
                    )
                fig_h.update_layout(
                    **PLOT_BASE_LAYOUT,
                    height=220,
                    margin=dict(l=35, r=10, t=10, b=35),
                    xaxis_title="Génération",
                    yaxis_title="Fitness",
                    legend=dict(orientation="h", y=1.12, x=0),
                )
                st.plotly_chart(fig_h, width="stretch")


# ============================================================================
# Fragment 4: Simulation NK
# ============================================================================


@st.fragment
def render_nk_tab() -> None:
    if (
        st.session_state.nk_session is None
        or st.session_state.nk_session.n != nk_n
        or st.session_state.nk_session.k != nk_k
        or st.session_state.nk_session.interaction_type != nk_topology
        or st.session_state.nk_session.n_agents != sim_n_agents
        or st.session_state.nk_session.seed != nk_seed
    ):
        st.session_state.nk_session = RealNKSession(
            strategy=inspector.strategy,
            n=nk_n,
            k=nk_k,
            interaction_type=nk_topology,
            n_agents=sim_n_agents,
            seed=nk_seed,
            device=active_device,
        )

    nk_session: RealNKSession = st.session_state.nk_session
    diag = nk_session.evaluate_current_state()

    active_agent = 0
    if sim_n_agents > 1:
        agent_labels = [
            f"Agent {i} · f={diag['agents'][i]['current_fitness']:.4f} (best {diag['agents'][i]['best_fitness']:.4f})"
            for i in range(sim_n_agents)
        ]
        active_agent = st.selectbox(
            "Agent",
            options=list(range(sim_n_agents)),
            format_func=lambda idx: agent_labels[idx],
            index=min(st.session_state.selected_agent_idx, sim_n_agents - 1),
            key="nk_agent_sel",
        )
        st.session_state.selected_agent_idx = active_agent

    agent_data = diag["agents"][active_agent]
    cur_fit = agent_data["current_fitness"]
    best_fit = agent_data["best_fitness"]
    chosen_action = agent_data["chosen_action"]
    chosen_delta = agent_data["chosen_delta"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Étape", f"{nk_session.step_count}")
    k2.metric("Fitness f(x)", f"{cur_fit:.4f}", delta=f"{chosen_delta:+.4f}")
    k3.metric("Meilleure f_best", f"{best_fit:.4f}")
    if sim_n_agents > 1:
        k4.metric("Diversité (Hamming)", f"{diag['diversity']:.2f}")
    else:
        k4.metric("Stagnation", f"{agent_data['stagnation']}")

    # Bitstring display with chosen bit highlighted
    bitstring = agent_data["current_state"]
    bits_html = "".join(
        f'<span class="bit-cell {"bit-1" if b == 1 else "bit-0"}{" bit-chosen" if idx == chosen_action else ""}" '
        f'title="Bit {idx}">{b}</span>'
        for idx, b in enumerate(bitstring)
    )
    st.markdown(f'<div class="bit-row">{bits_html}</div>', unsafe_allow_html=True)

    # Action toolbar
    a1, a2, a3, a4, a5 = st.columns([2.0, 1.3, 1.2, 1.3, 1.6], vertical_alignment="bottom")
    with a1:
        if st.button(
            f"Appliquer choix (Bit {chosen_action}, Δ={chosen_delta:+.3f})",
            width="stretch",
            type="primary",
            key="nk_step_model",
        ):
            nk_session.step_model(active_agent)
            st.rerun(scope="fragment")
    with a2:
        if sim_n_agents > 1:
            if st.button("Avancer tous", width="stretch", key="nk_step_all"):
                nk_session.step_all_agents_model()
                st.rerun(scope="fragment")
        else:
            if st.button("+10 étapes", width="stretch", key="nk_step_10"):
                for _ in range(10):
                    nk_session.step_model(active_agent)
                st.rerun(scope="fragment")
    with a3:
        manual_bit = st.number_input(
            "Bit manuel",
            min_value=0,
            max_value=nk_n - 1,
            value=chosen_action,
            step=1,
            key="nk_manual_bit",
        )
    with a4:
        if st.button("Inverser bit", width="stretch", key="nk_apply_manual"):
            nk_session.step_manual(int(manual_bit), active_agent)
            st.rerun(scope="fragment")
    with a5:
        if st.button("Copier features → Plots", width="stretch", key="nk_copy_feats"):
            extracted = agent_data["candidate_actions"][chosen_action]["features"]
            _sync_feature_widgets(model_key, extracted)
            st.toast("Features copiées dans l'état de référence.")

    # Neighborhood & Trajectory side-by-side
    g1, g2 = st.columns([1.25, 1.0], gap="medium")
    with g1:
        cand_actions = agent_data["candidate_actions"]
        bits = [ca["bit_index"] for ca in cand_actions]
        deltas = [ca["delta_fitness"] for ca in cand_actions]
        logits = [ca["logit"] for ca in cand_actions]
        probs = [ca["probability"] for ca in cand_actions]
        bar_colors = [
            "#10B981" if bit == chosen_action else ("#3B82F6" if d > 0 else "#EF4444")
            for bit, d in zip(bits, deltas, strict=False)
        ]

        fig_actions = go.Figure(
            go.Bar(
                x=[f"{b}" for b in bits],
                y=logits,
                marker_color=bar_colors,
                customdata=list(zip(probs, deltas, strict=False)),
                hovertemplate=(
                    "<b>Bit %{x}</b><br>"
                    "Logit: %{y:+.4f}<br>"
                    "P: %{customdata[0]:.1%}<br>"
                    "Δf: %{customdata[1]:+.4f}<extra></extra>"
                ),
            )
        )
        fig_actions.update_layout(
            **PLOT_BASE_LAYOUT,
            title=dict(text=f"Voisinage ({nk_n} voisins · vert = choix)", font=dict(size=13)),
            xaxis_title="Bit",
            yaxis_title="Score (logit)",
            height=330,
            margin=dict(l=35, r=15, t=35, b=35),
        )
        st.plotly_chart(fig_actions, width="stretch")

    with g2:
        history = nk_session.trajectory_history
        steps = [h["step"] for h in history]
        fig_traj = go.Figure()
        if sim_n_agents == 1:
            fig_traj.add_trace(
                go.Scatter(
                    x=steps,
                    y=[h["fitness"][0] for h in history],
                    mode="lines+markers",
                    name="f(x)",
                    line=dict(color="#2563EB", width=2),
                    marker=dict(size=4),
                )
            )
            fig_traj.add_trace(
                go.Scatter(
                    x=steps,
                    y=[h["best_fitness"][0] for h in history],
                    mode="lines",
                    name="f_best",
                    line=dict(color="#10B981", width=2, dash="dash"),
                )
            )
        else:
            for a in range(sim_n_agents):
                fig_traj.add_trace(
                    go.Scatter(
                        x=steps,
                        y=[h["fitness"][a] for h in history],
                        mode="lines",
                        name=f"Agent {a}",
                        line=dict(color=CURVE_PALETTE[a % len(CURVE_PALETTE)], width=2),
                    )
                )
        fig_traj.update_layout(
            **PLOT_BASE_LAYOUT,
            title=dict(text="Trajectoire", font=dict(size=13)),
            xaxis_title="Étape",
            yaxis_title="Fitness",
            height=330,
            margin=dict(l=35, r=15, t=35, b=35),
            legend=dict(orientation="h", y=1.12, x=0),
        )
        st.plotly_chart(fig_traj, width="stretch")


# ============================================================================
# Main Tabs
# ============================================================================

tab_2d, tab_3d, tab_ctrl, tab_nk = st.tabs(
    [
        "Courbes 2D",
        "Surface & Courbes 3D",
        "Contrôle & Attribution",
        "Simulation NK",
    ]
)

with tab_2d:
    render_curves_2d_tab()

with tab_3d:
    render_surface_3d_tab()

with tab_ctrl:
    render_control_tab()

with tab_nk:
    render_nk_tab()
