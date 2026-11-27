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

    Negative deltas are normalized to [-1, 0] and positive deltas to (0, 1].
    Provides scale-invariance across different fitness ranges.

    Args:
        delta_fitness: Tensor of shape (B, N).

    Returns:
        Tensor of shape (B, N) containing normalized ranks in [-1.0, 1.0].
    """
    B, N = delta_fitness.shape
    device = delta_fitness.device

    number_positive = (delta_fitness > 0).sum(dim=1, keepdim=True)
    number_negative = N - number_positive

    test_range = torch.arange(1, N + 1, dtype=torch.float32, device=device)
    rank = test_range.unsqueeze(0) - number_negative  # (B, N)
    pos_denom = number_positive.clamp_min(1)
    neg_denom = number_negative.clamp_min(1)

    normalized_rank = torch.where(
        rank <= 0,
        (rank - 1) / neg_denom,
        rank / pos_denom,
    )

    sorted_vals, sorted_action = delta_fitness.sort(dim=-1, descending=False)
    ranked_delta = torch.zeros((B, N), dtype=torch.float32, device=device)

    if N > 1 and (sorted_vals[:, 1:] == sorted_vals[:, :-1]).any():
        # Average ranks across tied delta values to preserve permutation equivariance
        row_ranks = normalized_rank.clone()
        for b in range(B):
            if (sorted_vals[b, 1:] == sorted_vals[b, :-1]).any():
                _, inv, counts = torch.unique_consecutive(
                    sorted_vals[b], return_inverse=True, return_counts=True
                )
                sums = torch.zeros(counts.shape[0], dtype=torch.float32, device=device)
                sums.scatter_add_(0, inv, normalized_rank[b])
                row_ranks[b] = (sums / counts.float())[inv]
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
    """Compute action-specific peer distance changes (+1 / -1) for each candidate 1-bit flip.

    For each candidate bit flip j in {0, ..., N-1} and peer m:
    - Flipping bit j increases distance to peer m by +1 if x_m[j] == x_self[j].
    - Flipping bit j decreases distance to peer m by -1 if x_m[j] != x_self[j].

    Peers are canonically ordered by descending current fitness (best peer first) to provide
    a consistent, permutation-invariant semantic representation.
    """
    B, N = states.shape
    device = states.device

    if group_ctx is None or group_ctx.n_agents <= 1 or not group_ctx.config.share_info:
        n_peers = max(group_ctx.n_agents - 1 if group_ctx is not None else 1, 1)
        zeros_peers = torch.zeros((B, N, n_peers), device=device, dtype=torch.float32)
        zeros_net = torch.zeros((B, N, 1), device=device, dtype=torch.float32)
        return zeros_peers, zeros_net

    G = group_ctx.n_groups
    M = group_ctx.n_agents
    D = N
    states_grouped = states.view(G, M, D)

    eye = torch.eye(M, device=device, dtype=torch.bool).unsqueeze(0)

    if group_metrics is not None and group_metrics.ordered_peer_indices.shape[-1] == M - 1:
        ordered_peer_idx = group_metrics.ordered_peer_indices.view(G, M, M - 1)
    elif current_fitness is not None and sort_peers:
        fitness_grouped = current_fitness.view(G, M)
        peer_fit_matrix = fitness_grouped.unsqueeze(1).expand(G, M, M).clone()
        peer_fit_masked = peer_fit_matrix.masked_fill(eye, -float("inf"))
        _, sorted_peer_idx = peer_fit_masked.sort(dim=-1, descending=True)
        ordered_peer_idx = sorted_peer_idx[:, :, : M - 1]
    else:
        ordered_peer_idx = (
            torch.arange(M, device=device).expand(G, M, M).masked_select(~eye).view(G, M, M - 1)
        )

    gather_idx = ordered_peer_idx.unsqueeze(-1).expand(G, M, M - 1, D)
    ordered_peer_states = torch.gather(
        states_grouped.unsqueeze(1).expand(G, M, M, D), dim=2, index=gather_idx
    )

    diff = states_grouped.unsqueeze(2) != ordered_peer_states  # (G, M, M - 1, D)
    peer_deltas_raw = torch.where(diff, -1.0, 1.0)  # (G, M, M - 1, D)

    peer_deltas = peer_deltas_raw.permute(0, 1, 3, 2).reshape(B, N, M - 1)

    if group_metrics is None and current_fitness is None and sort_peers and (M - 1) > 1:
        peer_deltas, _ = peer_deltas.sort(dim=-1, descending=False)

    net_peer_delta = peer_deltas.mean(dim=-1, keepdim=True)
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

    def get_dimension(self, n_agents: int) -> int:
        if self.is_multi_agent and n_agents <= 1:
            return 0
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
        description="(M - 1) distance changes in {-1, +1} towards each peer (ordered by peer fitness)",
        formula="-1 if x_i[j] != x_peer[j] else +1",
        is_multi_agent=True,
        dim_fn=lambda m: max(m - 1, 0),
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
        "best_locus",
        "dist_others_barycentre",
        "normalized_rank",
    ],
    "all": list(FEATURE_REGISTRY.keys()),
}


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

    @classmethod
    def from_specs(cls, spec: str | list[str] | None = None) -> FeatureConfig:
        """Create FeatureConfig by parsing a user-defined feature string or keyword list."""
        return cls(features=resolve_feature_names(spec))

    @property
    def uses_group_information(self) -> bool:
        """Whether any configured feature uses multi-agent group metrics."""
        return any(
            FEATURE_REGISTRY[f].is_multi_agent for f in self.features if f in FEATURE_REGISTRY
        )

    def get_feature_names(self, n_agents: int = 1) -> list[str]:
        """Ordered list of expanded feature channel names given agent count."""
        names: list[str] = []
        for feat in self.features:
            desc = FEATURE_REGISTRY.get(feat)
            if desc is None:
                continue
            dim = desc.get_dimension(n_agents)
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
    ) -> torch.Tensor:
        """Extract structured feature tensor of shape (B, N, F)."""
        B, N = deltas.shape
        device = deltas.device
        M = self.n_agents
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

            dim = desc.get_dimension(M)
            if dim == 0:
                continue

            if feat == "delta":
                feature_tensors.append(deltas.unsqueeze(-1).float())

            elif feat == "ranked_delta":
                if cached_ranks is None:
                    cached_ranks = compute_normalized_ranks(deltas).unsqueeze(-1)
                feature_tensors.append(cached_ranks)

            elif feat in ("peer_deltas", "net_peer_delta"):
                if cached_peer_deltas is None and sharing_enabled:
                    cached_peer_deltas, cached_net_peer_delta = compute_action_peer_deltas(
                        states=states,
                        group_ctx=group_ctx,
                        sort_peers=True,
                        group_metrics=group_metrics,
                        current_fitness=current_fitness,
                    )
                if feat == "peer_deltas":
                    if sharing_enabled and cached_peer_deltas is not None:
                        feature_tensors.append(cached_peer_deltas)
                    else:
                        feature_tensors.append(
                            torch.zeros((B, N, dim), device=device, dtype=torch.float32)
                        )
                elif feat == "net_peer_delta":
                    if sharing_enabled and cached_net_peer_delta is not None:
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
