# NeuroLS: Local Search & Neuroevolution Framework

[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-green.svg)](https://pytest.org/)

**NeuroLS** est un framework modulaire, typé et vectorisé pour la recherche locale (Local Search) et la neuroévolution (**CMA-ES**). Il permet d'étudier des heuristiques classiques, des métaheuristiques et des politiques neuronales en configuration **mono-agent** ou **multi-agents** avec partage d'informations modulable.

---

## 🌟 Points Clés & Fonctionnalités

1. **Architecture Unifiée & Typage Strict** :
   - Typage moderne (PEP 585/604/695), protocoles et classes de base (`BatchedProblem`, `BaseStrategy`, `BaseOptimizer`).
   - Registres unifiés pour les stratégies (`CLASSICAL_REGISTRY`, `resolve_strategy`) et les politiques neuronales (`POLICY_REGISTRY`, `create_policy`).
   - Contrats de déterminisme explicites (`is_deterministic`, `state_dependent_deterministic`).

2. **Calculs par Batch Vectorisés (PyTorch)** :
   - Évaluation simultanée d'instances, de restarts et de groupes multi-agents via `BatchedRunner`.
   - Mode pas-à-pas `TraditionalRunner` pour le débogage unitaire.

3. **Multi-Agent & Partage d'Informations** :
   - `GroupConfig(n_agents, share_info)` contrôle le partage d'informations (distances aux pairs `peer_deltas`, barycentres, classements, scores).
   - Suivi dynamique de la diversité de population (distance de Hamming moyenne).

4. **Problèmes de Recherche Locale** :
   - **NK Landscapes** (`NKLandscape`, `MultiNKLandscape`) : topologie adjacente ou aléatoire, calcul vectorisé des $\Delta f$.
   - **OneMax** : problème linéaire de validation.

5. **Stratégies de Recherche** :
   - **Classiques** : `HillClimber`, `FirstImprovement`, `RandomWalk`, `TabuSearch`.
   - **Neuronales** (`NeuralLocalSearchStrategy`) avec 3 architectures permutation-équivariantes :
     - `linear` (`LinearScorer`) : modèle linéaire interprétable
     - `mlp` (`MLPPolicy`) : MLP par action (couches cachées configurables, `(10, 5)` par défaut)
     - `invariant` (`InvariantNNet`) : réseau DeepSets permutation-équivariant sur le voisinage

6. **Neuroévolution & Registre de Modèles (CMA-ES)** :
   - Optimisation via `CMAESOptimizer` avec Common Random Numbers (CRN).
   - Sauvegarde complète et reproductible (`ModelManifest`) via `neurols.training.registry`.

7. **Visualisation & Interprétabilité** :
   - `ModelInspector` et `RealNKSession` (sensibilités par gradient, courbes 1D/2D, tableau de bord Streamlit optionnel).
   - Commandes CLI complètes avec Rich & Typer : `run`, `train`, `benchmark`, `explore`, `models`, `features`, `interpret`.

---

## 📁 Structure du Projet

```text
src/neurols/
├── types.py                  # Protocoles, Enums, TypedDicts, StoppingCriteria
├── core/
│   ├── problem.py            # BaseProblem, BatchedProblem
│   ├── group.py              # GroupConfig, GroupContext, GroupMetrics
│   ├── trajectory.py         # Trajectory, synthèses et extractions
│   └── runner.py             # BatchedRunner & TraditionalRunner
├── problems/
│   ├── nk_landscape.py       # NKLandscape, MultiNKLandscape
│   └── onemax.py             # OneMax
├── strategies/
│   ├── base.py               # BaseStrategy
│   ├── registry.py           # Registre unifié & factory des stratégies
│   ├── tuning.py             # HyperparameterTuner (GridSearch, RandomSearch)
│   ├── classical/            # HillClimber, FirstImprovement, RandomWalk, TabuSearch
│   └── neural/
│       ├── features.py       # FeatureConfig, FeatureExtractor, DSL (@basic, @all, ...)
│       ├── policy.py         # LinearScorer, MLPPolicy, InvariantNNet, POLICY_REGISTRY
│       └── neural_strategy.py# NeuralLocalSearchStrategy
├── training/
│   ├── base.py               # BaseOptimizer, GenerationRecord, TrainResult
│   ├── cma_es.py             # CMAESOptimizer
│   └── registry.py           # ModelManifest, save/load/list/delete checkpoints
├── analysis/
│   ├── metrics.py            # AUC, temps d'atteinte, taux de succès
│   ├── experiment.py         # ExperimentLogger, ComparisonResult
│   ├── multi_agent_study.py  # MultiAgentStudy, ModelSpec, suites prédéfinies
│   ├── plotting.py           # Graphiques matplotlib & sélecteur de plots
│   └── interpretability.py   # ModelInspector, RealNKSession
├── vis/
│   └── dashboard.py          # Dashboard interactif Streamlit
└── cli/
    ├── args.py               # Options Typer partagées
    ├── helpers.py            # Helpers d'entraînement, plots et affichage Rich
    └── app.py                # Commandes Typer (run, train, benchmark, explore, models, features, interpret)
```

---

## 🚀 Installation

Avec `uv` :
```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
# Optionnel pour le dashboard Streamlit :
uv pip install -e ".[dev,vis]"
```

Lancer les tests et vérifier le linting :
```bash
uv run pytest
uv run ruff check .
```

---

## 💻 Utilisation de la CLI

### 1. Exécuter une recherche locale (Mono ou Multi-Agent)
```bash
# Mono-agent classique
neurols run -s HillClimber -n 25 -k 3 --steps 100 --restarts 8

# Groupe Multi-Agent avec stratégie neuronale entraînée à la volée
neurols run -s neural --policy-type mlp -f @basic,peer_deltas -n 25 -k 4 --steps 100 -r 4 -m 4 --train
```

### 2. Entraîner une politique neuronale avec CMA-ES
```bash
neurols train --policy-type mlp --hidden-layers 10,5 -f @basic -n 20 -k 3 -g 15 -p 12 --eval-restarts 8 --eval-steps 40
```

### 3. Comparer plusieurs stratégies (Benchmark)
```bash
neurols benchmark -n 25 -k 3 --preset architectures --steps 100 --restarts 16 --out experiments/benchmark

# Étude multi-agents (sweep sur M=1, 4, 8)
neurols benchmark -n 25 -k 3 --preset multiagent --agents 1,4,8 --steps 80 -r 12 --out experiments/multiagent
```

### 4. Gestion centralisée des modèles (`neurols models`)
```bash
# Lister et filtrer les réseaux sauvegardés dans workspace/models/
neurols models list --policy mlp -n 32 -k 4
neurols models show <model_id>
neurols models tag <model_id> --add best
neurols models rename <model_id> <nouveau_nom>
neurols models rebuild-index
```

### 5. Campagnes d'expérimentations, Slurm GPU & Agrégation (`neurols exp`)
```bash
# 1. Créer un fichier YAML de campagne (presets: standard, multiagent, architectures)
neurols exp init ma_campagne --preset multiagent

# 2. Planifier la grille de jobs et les groupes de comparaison
neurols exp plan ma_campagne.yaml

# 3. Générer (et soumettre) les scripts Slurm sbatch --array (1 GPU/job)
neurols exp slurm ma_campagne --submit

# 4. Suivre l'avancement ou relancer uniquement les jobs en échec/en attente
neurols exp status ma_campagne
neurols exp slurm ma_campagne --only-pending --submit

# 5. Réunir et comparer les résultats comparables (CSV, JSON, Wilcoxon, plots, Markdown & LaTeX)
neurols exp collect ma_campagne
```

### 6. Explorer et interpréter un modèle
```bash
neurols explore -M <model_id> -n 32 -k 4
neurols features
neurols interpret --cli --policy-type linear -f @basic -n 12 -k 2
neurols interpret -M <model_id>
```
