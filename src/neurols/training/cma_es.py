"""CMA-ES Neuroevolution Optimizer for Neural Local Search.

Optimizes neural network policy parameters using Covariance Matrix Adaptation
Evolution Strategy (Hansen, 2016), leveraging vectorized batched rollouts for high throughput.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import cma
import numpy as np
import torch

from neurols.core.group import GroupConfig
from neurols.core.problem import BatchedProblem
from neurols.core.runner import BatchedRunner
from neurols.strategies.neural.neural_strategy import NeuralLocalSearchStrategy
from neurols.training.base import BaseOptimizer, GenerationRecord, TrainResult
from neurols.types import DeviceType


class CMAESOptimizer(BaseOptimizer):
    """CMA-ES parameter optimizer for neural local search policies."""

    def __init__(
        self,
        strategy: NeuralLocalSearchStrategy,
        problem: BatchedProblem,
        eval_restarts: int = 8,
        eval_steps: int = 50,
        population_size: int | None = None,
        sigma0: float = 0.5,
        group_config: GroupConfig | None = None,
        use_common_random_numbers: bool = True,
        seed: int | None = 42,
        device: DeviceType | None = None,
    ) -> None:
        super().__init__(
            strategy=strategy,
            problem=problem,
            eval_restarts=eval_restarts,
            eval_steps=eval_steps,
            group_config=group_config,
            device=device,
        )
        self.sigma0 = sigma0
        self.seed = seed
        self.use_common_random_numbers = use_common_random_numbers

        # Ensure strategy n_agents matches group_config
        if self.strategy.n_agents != self.group_config.n_agents:
            self.strategy.n_agents = self.group_config.n_agents
            self.strategy.extractor.n_agents = self.group_config.n_agents

        # Initial parameter vector from policy
        self.x0 = self.strategy.get_weights_vector()
        self.dimension = len(self.x0)

        # Configure CMA options with an isolated RNG so instances never interfere
        self._np_rng = np.random.default_rng(seed)
        cma_opts: dict[str, Any] = {
            "verb_disp": 0,
            "verb_log": 0,
            "randn": lambda r, c: self._np_rng.standard_normal((r, c)),
        }
        if population_size is not None:
            cma_opts["popsize"] = population_size

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.es = cma.CMAEvolutionStrategy(self.x0, self.sigma0, cma_opts)
        self.population_size = self.es.popsize

        # Generation counter & best tracker
        self.generation = 0
        self.best_weights: np.ndarray = self.x0.copy()
        self.total_evaluations = 0
        self._n_instances = int(getattr(self.problem, "n_instances", 1))

        # Fixed validation states for consistent cross-generation best_weights selection
        val_restarts = max(self.eval_restarts * 2, 16)
        self._val_seed: int | None = (self.seed + 999999) if self.seed is not None else None
        g_val = torch.Generator(device=self.device)
        if self._val_seed is not None:
            g_val.manual_seed(self._val_seed)
        self._val_states = self.problem.sample_initial_states(
            (self._n_instances * val_restarts * self.group_config.n_agents,), generator=g_val
        )
        self.initial_fitness = self.evaluate_candidate(
            self.x0, initial_states=self._val_states, seed=self._val_seed
        )
        # Preserve x0 as incumbent so generation 0 can never regress below initial_fitness
        self.best_fitness = self.initial_fitness

    @property
    def val_states(self) -> torch.Tensor:
        """Validation initial states used for incumbent selection."""
        return self._val_states

    @property
    def val_seed(self) -> int | None:
        """Validation RNG seed used for incumbent selection."""
        return self._val_seed

    def _sample_generation_states(self, gen_seed: int | None = None) -> torch.Tensor | None:
        """Sample common random initial states for the current generation.

        Reduces candidate evaluation variance within the generation while rotating
        states across generations to prevent catastrophic overfitting to fixed initial states.
        """
        if not self.use_common_random_numbers:
            return None
        B = self._n_instances * self.eval_restarts * self.group_config.n_agents
        g = torch.Generator(device=self.device)
        effective_seed = (
            gen_seed
            if gen_seed is not None
            else ((self.seed + self.generation * 1000) if self.seed is not None else None)
        )
        if effective_seed is not None:
            g.manual_seed(effective_seed)
        return self.problem.sample_initial_states((B,), generator=g)

    def evaluate_candidate(
        self,
        candidate_weights: np.ndarray,
        initial_states: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> float:
        """Evaluate a single candidate parameter vector on benchmark landscape.

        For multi-agent groups, scores the team's best achieved fitness per restart,
        aligning neuroevolution directly with cooperative collective search performance.

        Returns:
            Scalar objective score (average best fitness across restarts).
        """
        self.strategy.set_weights_vector(candidate_weights)
        runner = BatchedRunner(
            problem=self.problem,
            strategy=self.strategy,
            max_steps=self.eval_steps,
            group_config=self.group_config,
            record_history=False,
            device=self.device,
        )

        init_s = (
            initial_states
            if initial_states is not None
            else (self._sample_generation_states() if self.use_common_random_numbers else None)
        )
        per_restart = self._n_instances * self.group_config.n_agents
        n_restarts = init_s.shape[0] // per_restart if init_s is not None else self.eval_restarts
        traj = runner.run(
            n_instances=self._n_instances,
            n_restarts=n_restarts,
            initial_states=init_s,
            seed=seed,
        )

        return traj.average_group_best_fitness

    def step(self) -> GenerationRecord:
        """Execute one generation of CMA-ES."""
        t0 = time.perf_counter()
        candidates = self.es.ask()  # List of candidate vectors
        scores: list[float] = []

        # Per-generation CRN seed shared across initial states and stochastic policy rollouts
        if self.seed is not None:
            gen_seed: int | None = self.seed + self.generation * 1000
        elif self.use_common_random_numbers:
            gen_seed = int(np.random.SeedSequence().generate_state(1)[0])
        else:
            gen_seed = None

        # Common initial states shared across all candidates in this generation
        gen_states = self._sample_generation_states(gen_seed=gen_seed)

        # Evaluate candidate population
        for cand in candidates:
            score = self.evaluate_candidate(cand, initial_states=gen_states, seed=gen_seed)
            scores.append(score)
            self.total_evaluations += 1

        # Tell CMA-ES: minimizes objective, so pass negative fitness
        losses = [-s for s in scores]
        self.es.tell(candidates, losses)

        # Consistent validation evaluation across generations to track true best_weights
        gen_best_cand = candidates[int(np.argmax(scores))]
        xfavorite = np.asarray(self.es.result.xfavorite, dtype=self.x0.dtype)
        for val_cand in (xfavorite, gen_best_cand):
            val_score = self.evaluate_candidate(
                val_cand, initial_states=self._val_states, seed=self._val_seed
            )
            if val_score > self.best_fitness:
                self.best_fitness = val_score
                self.best_weights = val_cand.copy()

        elapsed = time.perf_counter() - t0
        scores_arr = np.array(scores, dtype=np.float32)

        record = GenerationRecord(
            generation=self.generation,
            best_fitness=self.best_fitness,
            gen_best_fitness=float(np.max(scores_arr)),
            gen_mean_fitness=float(np.mean(scores_arr)),
            gen_std_fitness=float(np.std(scores_arr)),
            sigma=float(self.es.sigma),
            elapsed_time=elapsed,
            metadata={
                "popsize": self.population_size,
                "gen_min_fitness": float(np.min(scores_arr)),
                "gen_median_fitness": float(np.median(scores_arr)),
                "total_evaluations": self.total_evaluations,
                "initial_fitness": self.initial_fitness,
            },
        )
        self.generation += 1
        return record

    def train(
        self,
        n_generations: int,
        callback: Callable[[GenerationRecord], None] | None = None,
    ) -> TrainResult:
        """Run CMA-ES neuroevolution for n_generations."""
        start_time = time.perf_counter()
        history: list[GenerationRecord] = []

        for _ in range(n_generations):
            rec = self.step()
            history.append(rec)
            if callback is not None:
                callback(rec)

        total_elapsed = time.perf_counter() - start_time

        # Update strategy with best discovered parameters
        self.strategy.set_weights_vector(self.best_weights)

        return TrainResult(
            best_weights=self.best_weights,
            best_fitness=self.best_fitness,
            history=history,
            total_generations=n_generations,
            total_evaluations=self.total_evaluations,
            total_time_seconds=total_elapsed,
        )
