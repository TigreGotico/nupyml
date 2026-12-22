# nupyml.evolutionary
<!-- agent-hint
covers: public classes and functions of nupyml.evolutionary, with signatures
source: nupyml/evolutionary/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

34 classes and 6 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AgeFitnessParetoOptimization` | class | `(fitness, n_var, bounds, pop_size=50, max_iter=100, mutation=0.2, random_state=None)` | Fight premature convergence by making AGE a second objective (Schmidt & Lipson, 2011). |
| `AntColonyOptimization` | class | `(n_ants=20, alpha=1.0, beta=3.0, evaporation=0.5, iterations=100, random_state=None)` | Build tours from a shared PHEROMONE trail (Dorigo, 1992). |
| `BinaryGeneticAlgorithm` | class | `(func, n_bits, population_size=50, n_generations=100, crossover_rate=0.8, mutation_rate=None, selection='tournament', tournament_k=3, elitism=1, random_state=None)` | A GA over bit strings -- the original formulation. |
| `CMAES` | class | `(func, x0, sigma=0.5, population_size=None, n_generations=200, random_state=None)` | Covariance matrix adaptation evolution strategy. |
| `CartesianGP` | class | `(n_inputs=1, n_nodes=20, generations=300, n_offspring=8, random_state=None)` | Genetic programming over an indexed GRAPH of nodes (Miller, 2000). |
| `CompactGA` | class | `(n_bits, virtual_pop=50, max_iter=5000, random_state=None)` | A genetic algorithm compressed to a PROBABILITY VECTOR (Harik, 1999). |
| `CooperativeCoevolution` | class | `(fitness, n_var, bounds, n_subcomponents=2, pop_size=30, max_iter=100, mutation=0.2, random_state=None)` | Divide a hard problem into subcomponents evolved SEPARATELY (Potter & De Jong, 1994). |
| `DifferentialEvolution` | class | `(func, bounds, population_size=None, F=0.8, CR=0.9, n_generations=200, strategy='rand1bin', random_state=None)` | DE: use the population's own spread as the mutation step. |
| `EvolutionStrategy` | class | `(func, x0, sigma=0.5, population_size=None, mu=None, n_generations=200, random_state=None)` | (mu, lambda)-ES with self-adaptive step size: the simple ancestor. |
| `GAFeatureSelector` | class | `(estimator, cv=3, scoring=None, population_size=30, n_generations=20, size_penalty=0.001, tournament_k=3, random_state=None)` | Choose a feature subset with a genetic algorithm. |
| `GASearchCV` | class | `(estimator, param_space, cv=3, scoring=None, refit=True, population_size=20, n_generations=15, random_state=None)` | Hyperparameter search by genetic algorithm. |
| `GeneExpressionProgramming` | class | `(n_inputs=1, head_len=8, pop_size=200, generations=100, mutation_rate=0.1, random_state=None)` | Programs as fixed-length LINEAR genes that are always valid (Ferreira, 2001). |
| `GeneticAlgorithm` | class | `(func, bounds, population_size=50, n_generations=100, crossover_rate=0.8, mutation_rate=0.1, mutation_sigma=0.1, selection='tournament', tournament_k=3, elitism=1, random_state=None)` | A GA over real-valued vectors. |
| `GeneticProgram` | class | `(n_features, functions=('add', 'sub', 'mul', 'div'), population_size=200, n_generations=30, max_depth=4, tournament_k=3, crossover_rate=0.9, mutation_rate=0.1, parsimony_coefficient=0.001, const_range=(-5.0, 5.0), random_state=None)` | Evolve expression trees against an arbitrary fitness function. |
| `GrammaticalEvolution` | class | `(grammar, fitness, genome_length=40, pop_size=200, generations=60, max_wraps=3, random_state=None)` | Generate programs from a GRAMMAR via an integer genotype (O'Neill & Ryan). |
| `GreyWolfOptimizer` | class | `(fitness, n_var, bounds, n_wolves=20, max_iter=200, random_state=None)` | Continuous optimisation modelled on wolf-pack hunting (Mirjalili, 2014). |
| `HarmonySearch` | class | `(fitness, n_var, bounds, memory_size=30, hmcr=0.9, par=0.3, bandwidth=0.05, iterations=2000, random_state=None)` | Improvise solutions like a musician tuning a chord (Geem et al., 2001). |
| `IslandModelGA` | class | `(fitness, bounds, n_islands=4, pop_size=20, n_gen=50, migration_interval=10, migration_size=2, mutation=0.1, random_state=None)` | Several sub-populations evolving in parallel, with periodic MIGRATION. |
| `MAPElites` | class | `(fitness, descriptor_fn, bounds, descriptor_bounds, grid_shape=(10, 10), n_iter=2000, mutation=0.1, random_state=None)` | Illuminate a behaviour space: keep the best individual PER CELL |
| `MOEAD` | class | `(objectives, n_var, bounds, pop_size=50, generations=100, n_neighbors=10, F=0.5, random_state=None)` | Multi-objective by DECOMPOSITION into scalar subproblems (Zhang & Li, 2007). |
| `MemeticAlgorithm` | class | `(fitness, n_var, bounds, pop_size=30, generations=50, local_steps=10, local_sigma=0.1, random_state=None)` | A GA that also does LOCAL SEARCH (Moscato, 1989). |
| `NEAT` | class | `(n_inputs, n_outputs, pop_size=150, generations=80, add_conn_rate=0.3, add_node_rate=0.1, weight_mut=0.8, random_state=None)` | Evolve a network's TOPOLOGY, not just its weights (Stanley & Miikkulainen, 2002). |
| `NSGA2` | class | `(func, bounds, n_objectives=2, population_size=50, n_generations=100, crossover_rate=0.9, mutation_rate=None, eta_c=15.0, eta_m=20.0, random_state=None)` | Evolve the Pareto front rather than a single solution. |
| `Node` | class | `(op=None, children=None, value=None, var=None)` | One node of an expression tree: a function, a variable, or a constant. |
| `NoveltySearch` | class | `(behavior_fn, bounds, pop_size=30, n_gen=50, k=5, mutation=0.15, random_state=None)` | Reward behavioural NOVELTY, not fitness (Lehman & Stanley, 2011). |
| `ParticleSwarm` | class | `(func, bounds, n_particles=30, n_iterations=200, w=(0.9, 0.4), c1=1.5, c2=1.5, random_state=None)` | PSO: candidates with momentum, pulled between memory and gossip. |
| `SHADE` | class | `(fitness, n_var, bounds, pop_size=50, generations=200, memory_size=10, p_best=0.1, random_state=None)` | Differential evolution that ADAPTS its own knobs (Tanabe & Fukunaga, 2013). |
| `SPEA2` | class | `(objectives, n_var, bounds, pop_size=50, archive_size=50, generations=100, random_state=None)` | Strength-Pareto EA 2: rank by dominance AND density (Zitzler, 2001). |
| `SimulatedAnnealing` | class | `(func, x0, bounds=None, T0='auto', T_min=1e-06, alpha=0.99, n_iterations=5000, step_size=0.1, initial_acceptance=0.8, random_state=None)` | Accept worse solutions early, stop accepting them later. |
| `SurrogateAssistedEA` | class | `(fitness, n_var, bounds, surrogate=None, pop_size=40, max_iter=30, eval_fraction=0.3, mutation=0.2, random_state=None)` | Replace an EXPENSIVE fitness with a learned model most of the time (Jin, 2011). |
| `SymbolicRegressor` | class | `(population_size=500, n_generations=30, max_depth=4, functions=('add', 'sub', 'mul', 'div'), tournament_k=3, crossover_rate=0.9, mutation_rate=0.1, parsimony_coefficient=0.001, const_range=(-5.0, 5.0), random_state=None)` | Regression that returns an EQUATION. |
| `TabuSearch` | class | `(func, x0, bounds, n_iterations=200, n_neighbors=20, tenure=10, step_size=0.1, random_state=None)` | Always take the best available move; forbid going straight back. |
| `UMDA` | class | `(n_bits, pop_size=100, select_frac=0.5, generations=100, random_state=None)` | Evolve a DISTRIBUTION over good solutions, not a population (Muhlenbein, 1996). |
| `WhaleOptimization` | class | `(fitness, n_var, bounds, n_whales=30, max_iter=200, b=1.0, random_state=None)` | Continuous optimisation modelled on humpback BUBBLE-NET hunting (Mirjalili, 2016). |
| `lexicase_selection` | function | `(errors, rng=None)` | Select a parent CASE BY CASE, keeping specialists (Spector, 2012). |
| `non_dominated_sort` | function | `(objectives)` | Sort into fronts: front 0 is dominated by nothing, front 1 only by front |
| `pareto_front` | function | `(objectives)` | Indices of the non-dominated solutions -- the trade-off curve itself. |
| `rank_selection` | function | `(fitness, n_select, pressure=1.7, rng=None)` | Probability from fitness ORDER, not magnitude. |
| `roulette_selection` | function | `(fitness, n_select, rng=None)` | Probability proportional to fitness. Included mainly as a cautionary tale. |
| `tournament_selection` | function | `(fitness, n_select, k=3, rng=None)` | Pick ``k`` at random, return the best. Repeat. |

---
[← nupyml.ensemble](ensemble.md) · [Home](../index.md) · [nupyml.explain →](explain.md)
