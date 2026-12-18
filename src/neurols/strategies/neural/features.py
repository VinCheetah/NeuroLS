"""Feature extraction and specification DSL for Neural Local Search.

Translates problem states, candidate move deltas, multi-agent group metrics, and
action-specific peer distance transitions into structured tensor representations
of shape (B, N, num_features).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch

from neurols.core.group import GroupContext, GroupMetrics


def compute_normalized_ranks(delta_fitness: torch.Tensor) -> torch.Tensor:
    """Compute dual-pole normalized ranks for delta fitness across candidate actions.

    Strictly negative deltas are normalized to [-1, 0), neutral deltas (== 0) to 0.0,
    and strictly positive deltas to (0, 1]. Provides scale-invariance across different
    fitness ranges while preserving the exact zero boundary.

    Args:
        delta_fitness: Tensor of shape (B, N).

    Returns:
        Tensor of shape (B, N) containing normalized ranks in [-1.0, 1.0].
    """
    B, N = delta_fitness.shape
    device = delta_fitness.device

    n_neg = (delta_fitness < 0).sum(dim=1, keepdim=True)
    n_zero = (delta_fitness == 0).sum(dim=1, keepdim=True)
    n_pos = N - n_neg - n_zero

    idx = torch.arange(N, dtype=torch.int64, device=device).unsqueeze(0)  # (1, N)
    pos_denom = n_pos.clamp_min(1).float()
    neg_denom = n_neg.clamp_min(1).float()

    neg_ranks = (idx - n_neg).float() / neg_denom
    pos_ranks = (idx - n_neg - n_zero + 1).float() / pos_denom
    normalized_rank = torch.where(
        idx < n_neg,
        neg_ranks,
        torch.where(idx < n_neg + n_zero, torch.zeros_like(neg_ranks), pos_ranks),
    )

    sorted_vals, sorted_action = delta_fitness.sort(dim=-1, descending=False)
    ranked_delta = torch.empty((B, N), dtype=torch.float32, device=device)

    if N > 1 and (sorted_vals[:, 1:] == sorted_vals[:, :-1]).any():
        # Vectorized tie-averaging exploiting linearity of normalized_rank within each sign region
        same_adj = sorted_vals[:, 1:] == sorted_vals[:, :-1]
        false_col = torch.zeros((B, 1), dtype=torch.bool, device=device)
        eq_prev = torch.cat([false_col, same_adj], dim=1)
        eq_next = torch.cat([same_adj, false_col], dim=1)
        idx_exp = idx.expand(B, N)
        left = torch.where(~eq_prev, idx_exp, 0).cummax(dim=1).values
        right = (N - 1) - (
            torch.where(~eq_next, (N - 1) - idx_exp, 0)
            .flip(dims=(1,))
            .cummax(dim=1)
            .values.flip(dims=(1,))
        )
        row_ranks = 0.5 * (normalized_rank.gather(1, left) + normalized_rank.gather(1, right))
        ranked_delta.scatter_(1, sorted_action, row_ranks)
    else:
        ranked_delta.scatter_(1, sorted_action, normalized_rank)
    return ranked_delta


def compute_action_peer_deltas(
    states: torch.Tensor,
    group_ctx: GroupContext | None,
    sort_peers: bool = True,
    group_metrics: GroupMetrics | None = None,
    current_fitness: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute action-specific peer distance changes (-1 / 0 / +1) for each candidate 1-bit flip.

    For each candidate bit flip j in {0, ..., N-1} and each of the M agents in the group
    (canonically ordered by descending current fitness, best agent first):
    - 0.0 if the entry corresponds to the agent itself (revealing its rank position in the group).
    - -1.0 if x_m[j] != x_self[j] (flipping bit j decreases distance to agent m).
    - +1.0 if x_m[j] == x_self[j] (flipping bit j increases distance to agent m).
    """
    B, N = states.shape
    device = states.device

    if group_ctx is None or group_ctx.n_agents <= 1 or not group_ctx.config.share_info:
        n_cols = group_ctx.n_agents if group_ctx is not None and group_ctx.n_agents > 1 else 1
        zeros_peers = torch.zeros((B, N, n_cols), device=device, dtype=torch.float32)
        zeros_net = torch.zeros((B, N, 1), device=device, dtype=torch.float32)
        return zeros_peers, zeros_net

    M = group_ctx.n_agents
    if B % M != 0:
        raise ValueError(f"Batch size B={B} must be divisible by n_agents M={M}")
    G = B // M
    D = N
    states_grouped = states.reshape(G, M, D)

    if sort_peers and group_metrics is not None and group_metrics.ordered_agent_indices.shape[-1] == M:
        ordered_idx = group_metrics.ordered_agent_indices.reshape(G, M, M)[:, 0, :]  # (G, M)
    elif sort_peers and current_fitness is not None:
        fitness_grouped = current_fitness.reshape(G, M)
        _, ordered_idx = fitness_grouped.sort(dim=-1, descending=True, stable=True)  # (G, M)
    else:
        ordered_idx = torch.arange(M, device=device).unsqueeze(0).expand(G, M)

    ordered_states = torch.gather(
        states_grouped, dim=1, index=ordered_idx.unsqueeze(-1).expand(G, M, D)
    )  # (G, M, D)

    diff = states_grouped.unsqueeze(2) != ordered_states.unsqueeze(1)  # (G, M, M, D)
    peer_deltas_raw = torch.where(diff, -1.0, 1.0)  # (G, M, M, D)

    arange_m = torch.arange(M, device=device).view(1, M, 1)
    self_mask = ordered_idx.unsqueeze(1) == arange_m  # (G, M, M)
    peer_deltas_raw.masked_fill_(self_mask.unsqueeze(-1), 0.0)

    peer_deltas = peer_deltas_raw.permute(0, 1, 3, 2).reshape(B, N, M)

    if group_metrics is None and current_fitness is None and sort_peers and M > 1:
        peer_deltas, _ = peer_deltas.sort(dim=-1, descending=False)

    net_peer_delta = peer_deltas.sum(dim=-1, keepdim=True) / float(M - 1)
    return peer_deltas, net_peer_delta


# ============================================================================
# Feature Registry & Descriptors
# ============================================================================


@dataclass(frozen=True)
class FeatureDescriptor:
    """Metadata describing an individual feature channel."""

    name: str
    category: Literal["action", "agent", "context"]
    description: str
    formula: str
    is_multi_agent: bool
    dim_fn: Callable[[int], int]
    uses_memory_horizon: bool = False

    def get_dimension(self, n_agents: int, memory_horizon: int | None = None) -> int:
        if self.is_multi_agent and n_agents <= 1:
            return 0
        if self.uses_memory_horizon and self.name == "tabu_history":
            if memory_horizon is not None:
                return max(1, int(memory_horizon))
            return 1
        return self.dim_fn(n_agents)


FEATURE_REGISTRY: dict[str, FeatureDescriptor] = {
    # --- Action-Specific Features ---
    "delta": FeatureDescriptor(
        name="delta",
        category="action",
        description="Raw fitness change delta_f(x, j) for flipping candidate bit j",
        formula="f(x ^ e_j) - f(x)",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "ranked_delta": FeatureDescriptor(
        name="ranked_delta",
        category="action",
        description="Dual-pole normalized rank of delta_f(x, j) across all N candidate moves in [-1, 1]",
        formula="dual_pole_rank(delta)",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "peer_deltas": FeatureDescriptor(
        name="peer_deltas",
        category="action",
        description="M distance changes in {-1, 0, +1} towards each agent in group (ordered by current fitness; 0 for self)",
        formula="0 if self, -1 if x_i[j] != x_m[j] else +1",
        is_multi_agent=True,
        dim_fn=lambda m: m,
    ),
    "net_peer_delta": FeatureDescriptor(
        name="net_peer_delta",
        category="action",
        description="Mean distance change across all (M - 1) peers for candidate bit flip j in [-1, 1]",
        formula="mean_peer(peer_deltas)",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "group_mean_locus": FeatureDescriptor(
        name="group_mean_locus",
        category="action",
        description="Mean bit value across all agents in group for locus j in [0, 1]",
        formula="(1 / M) * sum_m x_m[j]",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "peers_mean_locus": FeatureDescriptor(
        name="peers_mean_locus",
        category="action",
        description="Mean bit value across other peers in group for locus j in [0, 1]",
        formula="(1 / (M - 1)) * sum_{m != i} x_m[j]",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "best_locus": FeatureDescriptor(
        name="best_locus",
        category="action",
        description="Bit value of current group best-performing agent for locus j in {0, 1}",
        formula="x_{group_best}[j]",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "current_locus": FeatureDescriptor(
        name="current_locus",
        category="action",
        description="Current state bit value x_i[j] in {0, 1}",
        formula="x_i[j]",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "random": FeatureDescriptor(
        name="random",
        category="action",
        description="Independent uniform random noise u ~ U(0, 1) per candidate bit j",
        formula="U(0, 1)",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "tabu": FeatureDescriptor(
        name="tabu",
        category="action",
        description="Tabu-style recency score in [0, 1] since last flip of bit j over horizon H (default N/4)",
        formula="max(0, 1 - (steps_since_flip(j) - 1) / H)",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
        uses_memory_horizon=True,
    ),
    "tabu_history": FeatureDescriptor(
        name="tabu_history",
        category="action",
        description="Binary indicator vector of the last H chosen bit flips (1 if action t-1-k == j else 0, default H=N/4)",
        formula="[1(a_{t-1-k} == j) for k in 0..H-1]",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
        uses_memory_horizon=True,
    ),
    # --- Agent / Group-Level Features ---
    "current_fitness": FeatureDescriptor(
        name="current_fitness",
        category="agent",
        description="Current agent objective fitness value f(x_i)",
        formula="f(x_i)",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "dist_group_barycentre": FeatureDescriptor(
        name="dist_group_barycentre",
        category="agent",
        description="Normalized Hamming / L1 distance to group barycentre in [0, 1]",
        formula="(1 / N) * sum_j |x_i[j] - x_group_mean[j]|",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "dist_others_barycentre": FeatureDescriptor(
        name="dist_others_barycentre",
        category="agent",
        description="Normalized Hamming distance to barycentre of peers in [0, 1]",
        formula="(1 / N) * sum_j |x_i[j] - x_peers_mean[j]|",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "peer_distances": FeatureDescriptor(
        name="peer_distances",
        category="agent",
        description="(M - 1) normalized Hamming distances to each peer (ordered by peer fitness)",
        formula="dist(x_i, x_peer_k) / N",
        is_multi_agent=True,
        dim_fn=lambda m: max(m - 1, 0),
    ),
    "delta_mean_score": FeatureDescriptor(
        name="delta_mean_score",
        category="agent",
        description="Fitness gap between current agent and group mean fitness",
        formula="f(x_i) - mean(f_group)",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    "peer_scores": FeatureDescriptor(
        name="peer_scores",
        category="agent",
        description="(M - 1) fitness scores of each peer (ordered by peer fitness)",
        formula="f(x_peer_k)",
        is_multi_agent=True,
        dim_fn=lambda m: max(m - 1, 0),
    ),
    "peer_delta_scores": FeatureDescriptor(
        name="peer_delta_scores",
        category="agent",
        description="(M - 1) delta fitness scores relative to each peer: f(self) - f(peer_k)",
        formula="f(x_i) - f(x_peer_k)",
        is_multi_agent=True,
        dim_fn=lambda m: max(m - 1, 0),
    ),
    "normalized_rank": FeatureDescriptor(
        name="normalized_rank",
        category="agent",
        description="Normalized fitness rank in group in [0.0, 1.0] (1.0 = best agent)",
        formula="rank / (M - 1)",
        is_multi_agent=True,
        dim_fn=lambda m: 1 if m > 1 else 0,
    ),
    # --- Context / Trajectory Features ---
    "fitness_gap_to_best": FeatureDescriptor(
        name="fitness_gap_to_best",
        category="context",
        description="Fitness gap between historical best so far and current fitness",
        formula="f_best - f(x_i)",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "step_progress": FeatureDescriptor(
        name="step_progress",
        category="context",
        description="Fraction of search budget elapsed: step / max_steps",
        formula="t / T",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
    "stagnation_ratio": FeatureDescriptor(
        name="stagnation_ratio",
        category="context",
        description="Normalized stagnation counter: steps_without_improvement / max_steps",
        formula="stagnation / T",
        is_multi_agent=False,
        dim_fn=lambda m: 1,
    ),
}

FEATURE_GROUPS: dict[str, list[str]] = {
    "minimal": ["delta"],
    "basic": ["delta", "ranked_delta"],
    "group_action": ["peer_deltas", "net_peer_delta", "group_mean_locus", "best_locus"],
    "action_all": [
        "delta",
        "ranked_delta",
        "peer_deltas",
        "net_peer_delta",
        "group_mean_locus",
        "peers_mean_locus",
        "best_locus",
        "current_locus",
        "random",
        "tabu",
        "tabu_history",
    ],
    "scores": ["current_fitness", "delta_mean_score", "peer_delta_scores", "normalized_rank"],
    "distances": ["dist_group_barycentre", "dist_others_barycentre", "peer_distances"],
    "group": [
        "peer_deltas",
        "net_peer_delta",
        "group_mean_locus",
        "peers_mean_locus",
        "best_locus",
        "current_fitness",
        "dist_group_barycentre",
        "dist_others_barycentre",
        "peer_distances",
        "delta_mean_score",
        "peer_scores",
        "peer_delta_scores",
        "normalized_rank",
    ],
    "context": ["fitness_gap_to_best", "step_progress", "stagnation_ratio"],
    "default": [
        "delta",
        "ranked_delta",
        "peer_deltas",
        "dist_others_barycentre",
        "normalized_rank",
    ],
    "all": list(FEATURE_REGISTRY.keys()),
}


def is_constant_over_actions(channel_name: str) -> bool:
    """Return True if a feature channel is constant across all N candidate moves.

    Agent-level and context-level features do not vary across candidate bit flips j,
    so in a purely linear policy (z_j = w^T x_j) they cancel out in argmax / softmax.
    """
    base_name = channel_name
    for prefix in (
        "peer_deltas",
        "peer_distances",
        "peer_scores",
        "peer_delta_scores",
        "tabu_history",
    ):
        if channel_name.startswith(f"{prefix}_"):
            base_name = prefix
            break
    desc = FEATURE_REGISTRY.get(base_name)
    return desc is not None and desc.category in ("agent", "context")


def resolve_feature_names(spec: str | list[str] | None) -> list[str]:
    """Parse a feature specification string or list into canonical feature names.

    Supports:
    - Group keywords prefixed with '@' (e.g. '@basic', '@scores', '@all')
    - Comma-separated names: "delta,ranked_delta,best_locus"
    - Exclusions with '-': "@all,-current_locus,-peer_scores"
    """
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return list(FEATURE_GROUPS["default"])

    if isinstance(spec, str):
        tokens = [t.strip() for t in spec.replace(";", ",").split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in spec if str(t).strip()]

    included: list[str] = []
    excluded: set[str] = set()

    for token in tokens:
        token_clean = token.lower()
        is_exclude = False
        if token_clean.startswith("-") or token_clean.startswith("no-"):
            is_exclude = True
            token_clean = token_clean.lstrip("-").removeprefix("no-")

        key = token_clean.lstrip("@")

        if key in FEATURE_GROUPS:
            items = FEATURE_GROUPS[key]
            if is_exclude:
                excluded.update(items)
            else:
                for item in items:
                    if item not in included:
                        included.append(item)
        else:
            if key not in FEATURE_REGISTRY:
                raise ValueError(
                    f"Unknown feature or keyword '{token}'. "
                    f"Available features: {list(FEATURE_REGISTRY.keys())}, "
                    f"Available groups: {['@' + g for g in FEATURE_GROUPS.keys()]}"
                )
            if is_exclude:
                excluded.add(key)
            elif key not in included:
                included.append(key)

    final_features = [f for f in included if f not in excluded]
    return final_features if final_features else ["delta"]


# ============================================================================
# Feature Configuration & Extractor
# ============================================================================


@dataclass(frozen=True)
class FeatureConfig:
    """Configures which feature channels are extracted for neural policies."""

    features: list[str] = field(default_factory=lambda: list(FEATURE_GROUPS["default"]))
    memory_horizon: int | None = None
    problem_dim: int | None = None

    @classmethod
    def from_specs(
        cls,
        spec: str | list[str] | None = None,
        memory_horizon: int | None = None,
        problem_dim: int | None = None,
    ) -> FeatureConfig:
        """Create FeatureConfig by parsing a user-defined feature string or keyword list."""
        if memory_horizon is not None and memory_horizon < 1:
            raise ValueError(f"memory_horizon must be >= 1, got {memory_horizon}")
        return cls(
            features=resolve_feature_names(spec),
            memory_horizon=memory_horizon,
            problem_dim=problem_dim,
        )

    def resolve_memory_horizon(self, problem_dim: int | None = None) -> int:
        """Return effective memory horizon H (explicit memory_horizon, else max(1, N // 4))."""
        if self.memory_horizon is not None:
            return max(1, int(self.memory_horizon))
        effective_n = problem_dim if problem_dim is not None else self.problem_dim
        if effective_n is not None:
            return max(1, int(effective_n) // 4)
        return 1

    @property
    def uses_group_information(self) -> bool:
        """Whether any configured feature uses multi-agent group metrics."""
        return any(
            FEATURE_REGISTRY[f].is_multi_agent for f in self.features if f in FEATURE_REGISTRY
        )

    @property
    def uses_random(self) -> bool:
        """Whether any configured feature requires stochastic sampling."""
        return "random" in self.features

    @property
    def uses_memory(self) -> bool:
        """Whether any configured feature requires per-action flip memory."""
        return any(f in ("tabu", "tabu_history") for f in self.features)

    def get_feature_names(self, n_agents: int = 1) -> list[str]:
        """Ordered list of expanded feature channel names given agent count."""
        names: list[str] = []
        horizon = self.resolve_memory_horizon()
        for feat in self.features:
            desc = FEATURE_REGISTRY.get(feat)
            if desc is None:
                continue
            dim = desc.get_dimension(n_agents, memory_horizon=horizon)
            if dim == 0:
                continue
            if dim == 1:
                names.append(feat)
            else:
                for k in range(dim):
                    names.append(f"{feat}_{k}")
        return names if names else ["delta"]

    def get_num_features(self, n_agents: int = 1) -> int:
        """Total number of scalar feature values per action given agent count."""
        return len(self.get_feature_names(n_agents))


class FeatureExtractor:
    """Extracts candidate move feature tensors of shape (B, N, F) for neural policies."""

    def __init__(self, config: FeatureConfig | None = None, n_agents: int = 1) -> None:
        self.config = config or FeatureConfig()
        self.n_agents = n_agents

    def extract(
        self,
        states: torch.Tensor,
        deltas: torch.Tensor,
        current_fitness: torch.Tensor,
        best_fitness: torch.Tensor,
        group_ctx: GroupContext | None,
        group_metrics: GroupMetrics | None,
        step: int,
        max_steps: int,
        stagnation_counter: torch.Tensor,
        last_flip_step: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
        random_values: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Extract structured feature tensor of shape (B, N, F)."""
        B, N = deltas.shape
        device = deltas.device
        M = self.n_agents
        configured_horizon = self.config.resolve_memory_horizon()
        sharing_enabled = (
            M > 1
            and group_ctx is not None
            and group_metrics is not None
            and group_ctx.config.share_info
        )

        feature_tensors: list[torch.Tensor] = []
        cached_ranks: torch.Tensor | None = None
        cached_peer_deltas: torch.Tensor | None = None
        cached_net_peer_delta: torch.Tensor | None = None

        for feat in self.config.features:
            desc = FEATURE_REGISTRY.get(feat)
            if desc is None:
                continue

            dim = desc.get_dimension(M, memory_horizon=configured_horizon)
            if dim == 0:
                continue

            if feat == "delta":
                feature_tensors.append(deltas.unsqueeze(-1).float())

            elif feat == "ranked_delta":
                if cached_ranks is None:
                    cached_ranks = compute_normalized_ranks(deltas).unsqueeze(-1)
                feature_tensors.append(cached_ranks)

            elif feat == "peer_deltas":
                if sharing_enabled:
                    if cached_peer_deltas is None:
                        cached_peer_deltas, cached_net_peer_delta = compute_action_peer_deltas(
                            states=states,
                            group_ctx=group_ctx,
                            sort_peers=True,
                            group_metrics=group_metrics,
                            current_fitness=current_fitness,
                        )
                    feature_tensors.append(cached_peer_deltas)
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, dim), device=device, dtype=torch.float32)
                    )

            elif feat == "net_peer_delta":
                if sharing_enabled:
                    if cached_net_peer_delta is None:
                        if group_metrics is not None:
                            # O(B * N) exact computation via others_barycentre for binary states
                            cached_net_peer_delta = (
                                (2.0 * states.float() - 1.0)
                                * (2.0 * group_metrics.others_barycentre - 1.0)
                            ).unsqueeze(-1)
                        else:
                            cached_peer_deltas, cached_net_peer_delta = compute_action_peer_deltas(
                                states=states,
                                group_ctx=group_ctx,
                                sort_peers=True,
                                group_metrics=group_metrics,
                                current_fitness=current_fitness,
                            )
                    feature_tensors.append(cached_net_peer_delta)
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, 1), device=device, dtype=torch.float32)
                    )

            elif feat == "group_mean_locus":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(group_metrics.group_barycentre.unsqueeze(-1))
                else:
                    feature_tensors.append(states.float().unsqueeze(-1))

            elif feat == "peers_mean_locus":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(group_metrics.others_barycentre.unsqueeze(-1))
                else:
                    feature_tensors.append(states.float().unsqueeze(-1))

            elif feat == "best_locus":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.current_best_agent_states.float().unsqueeze(-1)
                    )
                else:
                    feature_tensors.append(states.float().unsqueeze(-1))

            elif feat == "current_locus":
                feature_tensors.append(states.float().unsqueeze(-1))

            elif feat == "random":
                if random_values is not None:
                    feature_tensors.append(random_values.unsqueeze(-1).float())
                else:
                    rand_vals = torch.rand(
                        (B, N, 1),
                        generator=generator,
                        device=device,
                        dtype=torch.float32,
                    )
                    feature_tensors.append(rand_vals)

            elif feat == "tabu":
                if last_flip_step is None:
                    feature_tensors.append(
                        torch.zeros((B, N, 1), device=device, dtype=torch.float32)
                    )
                else:
                    horizon = float(self.config.resolve_memory_horizon(problem_dim=N))
                    has_flipped = last_flip_step >= 0
                    steps_since = (step - last_flip_step).clamp_min(1).float()
                    recency = (1.0 - (steps_since - 1.0) / horizon).clamp(0.0, 1.0)
                    tabu_score = torch.where(has_flipped, recency, torch.zeros_like(recency))
                    feature_tensors.append(tabu_score.unsqueeze(-1))

            elif feat == "tabu_history":
                if action_history is None:
                    feature_tensors.append(
                        torch.zeros((B, N, dim), device=device, dtype=torch.float32)
                    )
                else:
                    if action_history.shape[1] >= dim:
                        hist = action_history[:, :dim]
                    else:
                        pad = torch.full(
                            (B, dim - action_history.shape[1]),
                            -1,
                            dtype=action_history.dtype,
                            device=device,
                        )
                        hist = torch.cat([action_history, pad], dim=1)
                    bit_indices = torch.arange(N, device=device, dtype=hist.dtype).view(1, N, 1)
                    hist_indicator = (hist.unsqueeze(1) == bit_indices).float()
                    feature_tensors.append(hist_indicator)

            elif feat == "current_fitness":
                feature_tensors.append(
                    current_fitness.unsqueeze(1).unsqueeze(-1).expand(B, N, 1).float()
                )

            elif feat == "dist_group_barycentre":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.dist_group_barycentre.unsqueeze(1)
                        .unsqueeze(-1)
                        .expand(B, N, 1)
                        .float()
                    )
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, 1), device=device, dtype=torch.float32)
                    )

            elif feat == "dist_others_barycentre":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.dist_others_barycentre.unsqueeze(1)
                        .unsqueeze(-1)
                        .expand(B, N, 1)
                        .float()
                    )
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, 1), device=device, dtype=torch.float32)
                    )

            elif feat == "peer_distances":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.ordered_peer_distances.unsqueeze(1)
                        .expand(B, N, M - 1)
                        .float()
                    )
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, dim), device=device, dtype=torch.float32)
                    )

            elif feat == "delta_mean_score":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.delta_mean_score.unsqueeze(1)
                        .unsqueeze(-1)
                        .expand(B, N, 1)
                        .float()
                    )
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, 1), device=device, dtype=torch.float32)
                    )

            elif feat == "peer_scores":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.ordered_peer_scores.unsqueeze(1).expand(B, N, M - 1).float()
                    )
                else:
                    feature_tensors.append(
                        current_fitness.unsqueeze(1).unsqueeze(-1).expand(B, N, dim).float()
                    )

            elif feat == "peer_delta_scores":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.ordered_peer_delta_scores.unsqueeze(1)
                        .expand(B, N, M - 1)
                        .float()
                    )
                else:
                    feature_tensors.append(
                        torch.zeros((B, N, dim), device=device, dtype=torch.float32)
                    )

            elif feat == "normalized_rank":
                if sharing_enabled and group_metrics is not None:
                    feature_tensors.append(
                        group_metrics.ranks.unsqueeze(1).unsqueeze(-1).expand(B, N, 1).float()
                    )
                else:
                    feature_tensors.append(
                        torch.full((B, N, 1), 0.5, device=device, dtype=torch.float32)
                    )

            elif feat == "fitness_gap_to_best":
                fit_gap = (
                    (best_fitness - current_fitness).unsqueeze(1).unsqueeze(-1).expand(B, N, 1)
                )
                feature_tensors.append(fit_gap.float())

            elif feat == "step_progress":
                prog = torch.full(
                    (B, N, 1), step / max(max_steps, 1), device=device, dtype=torch.float32
                )
                feature_tensors.append(prog)

            elif feat == "stagnation_ratio":
                stag = (
                    (stagnation_counter.float() / max(max_steps, 1))
                    .unsqueeze(1)
                    .unsqueeze(-1)
                    .expand(B, N, 1)
                )
                feature_tensors.append(stag)

        if not feature_tensors:
            feature_tensors.append(deltas.unsqueeze(-1).float())

        return torch.cat(feature_tensors, dim=-1)
