"""Multi-agent coordination and group context for Local Search.

Provides structured information sharing across groups of agents exploring
the same problem landscape instance, including pairwise distances, group rankings,
ordered peer dynamics, barycentre statistics, and diversity tracking.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from neurols.core.device import resolve_device
from neurols.types import DeviceType


@dataclass(frozen=True)
class GroupConfig:
    """Configuration governing multi-agent groups and information sharing.

    Attributes:
        n_agents: Number of agents in each group (M >= 1). If 1, runs in single-agent mode.
        share_info: Whether agents within a group share peer states, distances, ranks, and scores.
    """

    n_agents: int = 1
    share_info: bool = True

    def __post_init__(self) -> None:
        if self.n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {self.n_agents}")

    @property
    def is_multi_agent(self) -> bool:
        """True if more than 1 agent operates per group."""
        return self.n_agents > 1


class GroupContext:
    """Manages multi-agent group dynamics, metrics, and shared state across a batch.

    The batch is assumed to consist of G groups, each containing M agents, for a total
    batch size of B = G * M. Agents within the same group explore the same problem
    instance and restart, and can share metrics according to the GroupConfig.
    """

    def __init__(
        self,
        config: GroupConfig,
        n_instances: int,
        n_restarts: int,
        device: DeviceType | None = None,
    ) -> None:
        self.config = config
        self.n_instances = n_instances
        self.n_restarts = n_restarts
        self.n_groups = n_instances * n_restarts
        self.n_agents = config.n_agents
        self.total_batch_size = self.n_groups * self.n_agents
        self.device = resolve_device(device)

        # Preallocate group index mappings and reusable masks
        self.group_ids = torch.repeat_interleave(
            torch.arange(self.n_groups, device=self.device), self.n_agents
        )
        self.agent_in_group_ids = torch.arange(self.n_agents, device=self.device).repeat(
            self.n_groups
        )
        self._eye = torch.eye(self.n_agents, device=self.device, dtype=torch.bool).unsqueeze(0)
        self._arange_m = torch.arange(self.n_agents, device=self.device, dtype=torch.int64)
        self._desc_ranks = torch.arange(
            self.n_agents - 1, -1, -1, device=self.device, dtype=torch.float32
        )

    def _helpers_for_device(
        self, dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached (eye, arange_m, desc_ranks) tensors on `dev`."""
        if self._eye.device != dev:
            self._eye = self._eye.to(dev)
            self._arange_m = self._arange_m.to(dev)
            self._desc_ranks = self._desc_ranks.to(dev)
        return self._eye, self._arange_m, self._desc_ranks

    def update(
        self,
        states: torch.Tensor,
        current_fitness: torch.Tensor,
        best_fitness: torch.Tensor,
        best_states: torch.Tensor,
    ) -> GroupMetrics:
        """Compute all group-level metrics and shared information for the current step.

        Args:
            states: Current states tensor, shape (B, dimension).
            current_fitness: Current fitness tensor, shape (B,).
            best_fitness: Best fitness achieved so far by each agent, shape (B,).
            best_states: Best states achieved so far by each agent, shape (B, dimension).

        Returns:
            GroupMetrics containing extracted relational features and diversity measures.
        """
        B, D = states.shape
        M = self.n_agents
        dev = states.device

        if M == 1 or not self.config.is_multi_agent:
            zeros_b = torch.zeros(B, device=dev, dtype=torch.float32)
            zeros_bm = torch.zeros((B, 0), device=dev, dtype=torch.float32)
            zeros_idx = torch.zeros((B, 0), device=dev, dtype=torch.int64)
            zeros_agent_idx = torch.zeros((B, 1), device=dev, dtype=torch.int64)
            return GroupMetrics(
                pairwise_distances=torch.zeros((B, 1), device=dev),
                mean_peer_distance=zeros_b,
                min_peer_distance=zeros_b,
                group_diversity=0.0,
                group_best_fitness=best_fitness.clone(),
                group_best_states=best_states.clone(),
                fitness_diff_to_group_best=zeros_b,
                ranks=torch.ones(B, device=dev, dtype=torch.float32),
                group_mean_fitness=current_fitness.clone(),
                delta_mean_score=zeros_b,
                group_barycentre=states.float(),
                dist_group_barycentre=zeros_b,
                others_barycentre=states.float(),
                dist_others_barycentre=zeros_b,
                ordered_agent_indices=zeros_agent_idx,
                ordered_peer_indices=zeros_idx,
                ordered_peer_distances=zeros_bm,
                ordered_peer_scores=zeros_bm,
                ordered_peer_delta_scores=zeros_bm,
                current_best_agent_states=states.clone(),
            )

        if B % M != 0:
            raise ValueError(f"Batch size B={B} must be divisible by n_agents M={M}")
        G = B // M
        eye, arange_m, desc_ranks = self._helpers_for_device(dev)

        # Reshape to (G, M, D) and (G, M)
        states_grouped = states.reshape(G, M, D)
        fitness_grouped = current_fitness.reshape(G, M)
        best_fitness_grouped = best_fitness.reshape(G, M)
        best_states_grouped = best_states.reshape(G, M, D)

        # 1. Pairwise Hamming Distances within each group: shape (G, M, M)
        diffs = states_grouped.unsqueeze(2) != states_grouped.unsqueeze(1)  # (G, M, M, D)
        pairwise_dist = diffs.sum(dim=-1).float()  # (G, M, M)
        pairwise_dist_flat = pairwise_dist.reshape(B, M)

        # Mean peer distance (excluding self distance of 0)
        sum_dist = pairwise_dist.sum(dim=-1)  # (G, M)
        mean_peer_dist = (sum_dist / max(M - 1, 1)).reshape(B)

        # Min peer distance (excluding self distance)
        dist_no_self = pairwise_dist.masked_fill(eye, float("inf"))
        min_peer_dist, _ = dist_no_self.min(dim=-1)
        min_peer_dist = min_peer_dist.reshape(B)

        # Group diversity: average pairwise distance over all distinct pairs
        distinct_sum = pairwise_dist.sum(dim=(-1, -2)) / 2.0  # (G,)
        n_pairs = (M * (M - 1)) / 2.0
        group_diversity_val = (distinct_sum / n_pairs).mean().item()

        # 2. Historical Group Best Fitness & States
        max_best_fit, best_agent_idx = best_fitness_grouped.max(dim=1)  # (G,)
        group_best_fit = max_best_fit.unsqueeze(1).expand(G, M).reshape(B)
        gather_idx = best_agent_idx.view(G, 1, 1).expand(G, 1, D)
        group_best_states_per_group = best_states_grouped.gather(1, gather_idx).squeeze(1)
        group_best_states = group_best_states_per_group.unsqueeze(1).expand(G, M, D).reshape(B, D)
        fitness_diff = group_best_fit - current_fitness

        # 3. Single canonical sort of current fitness per group (descending: best first)
        sorted_fit, sorted_idx = fitness_grouped.sort(dim=-1, descending=True, stable=True)  # (G, M)

        # Current Best Agent in Group
        curr_best_agent_idx = sorted_idx[:, 0]
        curr_gather_idx = curr_best_agent_idx.view(G, 1, 1).expand(G, 1, D)
        curr_best_states_per_group = states_grouped.gather(1, curr_gather_idx).squeeze(1)
        current_best_agent_states = (
            curr_best_states_per_group.unsqueeze(1).expand(G, M, D).reshape(B, D)
        )

        # 4. Ranks within group (normalized [0, 1], where 1.0 is highest fitness)
        ranks_in_group = torch.empty((G, M), device=dev, dtype=torch.float32)
        ranks_in_group.scatter_(1, sorted_idx, desc_ranks.expand(G, M))
        ranks_normalized = (ranks_in_group / (M - 1)).reshape(B)

        # 5. Group Mean Fitness & Delta score to average
        group_mean_fit = fitness_grouped.mean(dim=1, keepdim=True).expand(G, M).reshape(B)
        delta_mean_score = current_fitness - group_mean_fit

        # 6. Group Barycentre and Others' Barycentre
        states_float = states_grouped.float()
        group_barycentre_g = states_float.mean(dim=1)  # (G, D)
        group_barycentre = group_barycentre_g.unsqueeze(1).expand(G, M, D).reshape(B, D)

        # Hamming / L1 distance to group barycentre normalized by D
        dist_group_barycentre = (
            torch.abs(states_float - group_barycentre_g.unsqueeze(1)).mean(dim=-1).reshape(B)
        )

        # Barycentre of others (excluding self)
        sum_states = states_float.sum(dim=1, keepdim=True)  # (G, 1, D)
        others_barycentre_g = (sum_states - states_float) / (M - 1)  # (G, M, D)
        others_barycentre = others_barycentre_g.reshape(B, D)

        # Distance to others' barycentre normalized by D
        dist_others_barycentre = (
            torch.abs(states_float - others_barycentre_g).mean(dim=-1).reshape(B)
        )

        # 7. Ordered Agents (all M) & Ordered Peers (M - 1) derived from the single group sort
        sorted_idx_exp = sorted_idx.unsqueeze(1).expand(G, M, M)
        sorted_fit_exp = sorted_fit.unsqueeze(1).expand(G, M, M)
        not_self = sorted_idx_exp != arange_m.view(1, M, 1)
        ordered_peer_indices = sorted_idx_exp.masked_select(not_self).view(G, M, M - 1)
        ordered_peer_scores = sorted_fit_exp.masked_select(not_self).view(G, M, M - 1)

        # Reuse precomputed pairwise_dist instead of recomputing (G, M, M-1, D) comparisons
        ordered_peer_distances = (
            torch.gather(pairwise_dist, dim=2, index=ordered_peer_indices) / float(D)
        )

        # Ordered peer delta scores: f(self) - f(peer)
        self_fit_expanded = fitness_grouped.unsqueeze(2).expand(G, M, M - 1)
        ordered_peer_delta_scores = self_fit_expanded - ordered_peer_scores  # (G, M, M - 1)

        return GroupMetrics(
            pairwise_distances=pairwise_dist_flat,
            mean_peer_distance=mean_peer_dist,
            min_peer_distance=min_peer_dist,
            group_diversity=group_diversity_val,
            group_best_fitness=group_best_fit,
            group_best_states=group_best_states,
            fitness_diff_to_group_best=fitness_diff,
            ranks=ranks_normalized,
            group_mean_fitness=group_mean_fit,
            delta_mean_score=delta_mean_score,
            group_barycentre=group_barycentre,
            dist_group_barycentre=dist_group_barycentre,
            others_barycentre=others_barycentre,
            dist_others_barycentre=dist_others_barycentre,
            ordered_agent_indices=sorted_idx_exp.reshape(B, M),
            ordered_peer_indices=ordered_peer_indices.reshape(B, M - 1),
            ordered_peer_distances=ordered_peer_distances.reshape(B, M - 1),
            ordered_peer_scores=ordered_peer_scores.reshape(B, M - 1),
            ordered_peer_delta_scores=ordered_peer_delta_scores.reshape(B, M - 1),
            current_best_agent_states=current_best_agent_states,
        )


@dataclass(frozen=True)
class GroupMetrics:
    """Computed multi-agent metrics at a given local search step.

    Attributes:
        pairwise_distances: Tensor of shape (B, M) with Hamming distances to group members.
        mean_peer_distance: Average distance to peers per agent, shape (B,).
        min_peer_distance: Distance to the closest peer per agent, shape (B,).
        group_diversity: Scalar mean diversity (average pairwise Hamming distance) across groups.
        group_best_fitness: Highest fitness found so far within the agent's group, shape (B,).
        group_best_states: Best state found so far within the agent's group, shape (B, D).
        fitness_diff_to_group_best: Difference between group best fitness and current fitness, shape (B,).
        ranks: Normalized fitness rank within group in [0.0, 1.0], shape (B,).
        group_mean_fitness: Average fitness of agents in the group, shape (B,).
        delta_mean_score: Current fitness minus group mean fitness, shape (B,).
        group_barycentre: Centroid of all agents in the group, shape (B, D).
        dist_group_barycentre: Normalized Hamming distance to group barycentre, shape (B,).
        others_barycentre: Centroid of other peers in the group, shape (B, D).
        dist_others_barycentre: Normalized Hamming distance to others' barycentre, shape (B,).
        ordered_agent_indices: Indices of all M agents sorted by descending current fitness, shape (B, M).
        ordered_peer_indices: Indices of peers sorted by descending fitness, shape (B, M - 1).
        ordered_peer_distances: Normalized Hamming distance to peers sorted by fitness, shape (B, M - 1).
        ordered_peer_scores: Fitness scores of peers sorted by descending fitness, shape (B, M - 1).
        ordered_peer_delta_scores: Score delta (self - peer) sorted by peer fitness, shape (B, M - 1).
        current_best_agent_states: State of the best-performing agent in current step, shape (B, D).
    """

    pairwise_distances: torch.Tensor
    mean_peer_distance: torch.Tensor
    min_peer_distance: torch.Tensor
    group_diversity: float
    group_best_fitness: torch.Tensor
    group_best_states: torch.Tensor
    fitness_diff_to_group_best: torch.Tensor
    ranks: torch.Tensor
    group_mean_fitness: torch.Tensor
    delta_mean_score: torch.Tensor
    group_barycentre: torch.Tensor
    dist_group_barycentre: torch.Tensor
    others_barycentre: torch.Tensor
    dist_others_barycentre: torch.Tensor
    ordered_agent_indices: torch.Tensor
    ordered_peer_indices: torch.Tensor
    ordered_peer_distances: torch.Tensor
    ordered_peer_scores: torch.Tensor
    ordered_peer_delta_scores: torch.Tensor
    current_best_agent_states: torch.Tensor
