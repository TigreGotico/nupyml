# Evolutionary & Numerical Optimization

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.evolutionary` — tested in `test/test_evolutionary.py`

- `IslandModelGA` — Several sub-populations evolving in parallel, with periodic MIGRATION.
- `NoveltySearch` — Reward behavioural NOVELTY, not fitness (Lehman & Stanley, 2011).
- `MAPElites` — Illuminate a behaviour space: keep the best individual PER CELL
- `NEAT` — Evolve a network's TOPOLOGY, not just its weights (Stanley & Miikkulainen, 2002).
- `MOEAD` — Multi-objective by DECOMPOSITION into scalar subproblems (Zhang & Li, 2007).
- `GrammaticalEvolution` — Generate programs from a GRAMMAR via an integer genotype (O'Neill & Ryan).
- `AntColonyOptimization` — Build tours from a shared PHEROMONE trail (Dorigo, 1992).
- `UMDA` — Evolve a DISTRIBUTION over good solutions, not a population (Muhlenbein, 1996).
- `CompactGA` — A genetic algorithm compressed to a PROBABILITY VECTOR (Harik, 1999).
- `SPEA2` — Strength-Pareto EA 2: rank by dominance AND density (Zitzler, 2001).
- `CartesianGP` — Genetic programming over an indexed GRAPH of nodes (Miller, 2000).
- `GreyWolfOptimizer` — Continuous optimisation modelled on wolf-pack hunting (Mirjalili, 2014).
- `GeneExpressionProgramming` — Programs as fixed-length LINEAR genes that are always valid (Ferreira, 2001).
- `HarmonySearch` — Improvise solutions like a musician tuning a chord (Geem et al., 2001).
- `MemeticAlgorithm` — A GA that also does LOCAL SEARCH (Moscato, 1989).
- `lexicase_selection` — Select a parent CASE BY CASE, keeping specialists (Spector, 2012).
- `SHADE` — Differential evolution that ADAPTS its own knobs (Tanabe & Fukunaga, 2013).
- `WhaleOptimization` — Continuous optimisation modelled on humpback BUBBLE-NET hunting (Mirjalili, 2016).
- `CooperativeCoevolution` — Divide a hard problem into subcomponents evolved SEPARATELY (Potter & De Jong, 1994).
- `SurrogateAssistedEA` — Replace an EXPENSIVE fitness with a learned model most of the time (Jin, 2011).
- `AgeFitnessParetoOptimization` — Fight premature convergence by making AGE a second objective (Schmidt & Lipson, 2011).
- `GeneticAlgorithm` — A GA over real-valued vectors.
- `BinaryGeneticAlgorithm` — A GA over bit strings -- the original formulation.
- `tournament_selection` — Pick ``k`` at random, return the best. Repeat.
- `roulette_selection` — Probability proportional to fitness. Included mainly as a cautionary tale.
- `rank_selection` — Probability from fitness ORDER, not magnitude.
- `CMAES` — Covariance matrix adaptation evolution strategy.
- `EvolutionStrategy` — (mu, lambda)-ES with self-adaptive step size: the simple ancestor.
- `DifferentialEvolution` — DE: use the population's own spread as the mutation step.
- `ParticleSwarm` — PSO: candidates with momentum, pulled between memory and gossip.
- `SimulatedAnnealing` — Accept worse solutions early, stop accepting them later.
- `TabuSearch` — Always take the best available move; forbid going straight back.
- `NSGA2` — Evolve the Pareto front rather than a single solution.
- `pareto_front` — Indices of the non-dominated solutions -- the trade-off curve itself.
- `non_dominated_sort` — Sort into fronts: front 0 is dominated by nothing, front 1 only by front
- `SymbolicRegressor` — Regression that returns an EQUATION.
- `GeneticProgram` — Evolve expression trees against an arbitrary fitness function.
- `GAFeatureSelector` — Choose a feature subset with a genetic algorithm.
- `GASearchCV` — Hyperparameter search by genetic algorithm.

## `nupyml.optimize` — tested in `test/test_optimizations.py`

- `linprog_simplex` — Minimise ``c·x`` subject to ``A_ub x <= b_ub`` and ``x >= 0`` (b_ub >= 0).
- `quadratic_program` — Minimise ``0.5 x'Px + q'x`` s.t. ``Gx <= h`` by the ACTIVE-SET method.
- `conjugate_gradient` — Solve ``A x = b`` for symmetric positive-definite ``A`` (Hestenes-Stiefel).
- `fista` — FISTA: accelerated proximal gradient for ``min f(x) + g(x)`` (Beck-Teboulle).
- `soft_threshold` — Prox of the L1 norm: shrink toward zero by ``thresh``, clamping at 0.
- `lasso_fista` — Solve the lasso ``0.5||Xw - y||^2 + alpha||w||_1`` with FISTA.
- `admm_lasso` — Solve the lasso by ADMM -- split the smooth fit from the L1 penalty.
- `nelder_mead` — Nelder-Mead: minimise using only function VALUES, no gradient.
- `simulated_annealing` — Simulated annealing: escape local minima by accepting UPHILL moves early.
- `particle_swarm` — Particle swarm: a population that steers toward good regions collectively.
- `lbfgs` — Newton-like steps from a LIMITED MEMORY of past gradients (Nocedal, 1980).
- `levenberg_marquardt` — Interpolate between gradient descent and Gauss-Newton (Levenberg 1944; ...).
- `frank_wolfe` — Optimize over a constraint set WITHOUT ever projecting (Frank & Wolfe, 1956).
- `powell` — Minimise using only function VALUES -- no gradient (Powell, 1964).
- `cross_entropy_method` — Optimize by SAMPLING and refitting the elite (Rubinstein, 1997).
- `trust_region_newton_cg` — Second-order steps you can TRUST, by bounding their size (Steihaug, 1983).
- `interior_point_qp` — Solve a constrained QP by walking down the MIDDLE of the feasible set
- `spsa` — Estimate a gradient from TWO function evaluations (Spall, 1992).
- `owlqn` — L-BFGS extended to an L1 penalty (Andrew & Gao, 2007).
- `basin_hopping` — Hop between BASINS to escape local minima (Wales & Doye, 1997).
- `slsqp` — Solve an equality-constrained problem by a sequence of QPs (Kraft, 1988).
- `augmented_lagrangian` — Drive a constraint exact by updating MULTIPLIERS (Hestenes; Powell, 1969).
- `svrg` — SGD with the convergence of full-batch, via a SNAPSHOT (Johnson & Zhang, 2013).
- `saga` — Variance reduction with a gradient TABLE, no snapshots (Defazio, 2014).
- `mirror_descent` — Gradient descent in the RIGHT geometry -- here the simplex (Nemirovski, 1983).
- `proximal_newton` — Second-order curvature on the smooth part of an L1 problem (Lee, 2014).
- `nonlinear_conjugate_gradient` — Minimise a smooth function along CONJUGATE directions (Fletcher & Reeves, 1964).
- `subgradient_method` — Minimise a CONVEX but non-smooth function using any subgradient (Shor, 1985).
- `pattern_search` — Minimise using only function values, on a MESH that adapts (Torczon, 1997).
- `douglas_rachford` — Minimise ``f(x) + g(x)`` using only each term's PROXIMAL operator (Lions & Mercier, 1979).
- `chambolle_pock` — Solve a saddle-point problem by PRIMAL-DUAL splitting (Chambolle & Pock, 2011).

## `nupyml.optimal_transport` — tested in `test/test_optimal_transport.py`

- `sinkhorn` — Entropic optimal transport by Sinkhorn iterations.
- `wasserstein_distance` — The optimal-transport distance between two point sets (uniform weights).
- `barycenter` — The Wasserstein "average" of several distributions on a shared support.
- `ot_domain_adaptation` — Transport labelled SOURCE points onto the TARGET distribution.
- `mmd` — Maximum Mean Discrepancy: a kernel test of whether two samples MATCH.
- `energy_distance` — Energy distance: MMD's kernel-free cousin, using plain distances.
- `sinkhorn_unbalanced` — Unbalanced OT: relax the marginal constraints so mass can be created/destroyed.
- `sliced_wasserstein` — Average 1-D Wasserstein distance over many random PROJECTIONS.
- `gromov_wasserstein` — Align distributions living in DIFFERENT spaces, via intra-domain distances.
- `ot_mapping` — Barycentric transport MAP: where does each source point go in the target?

_Total public names on this page: 80._
