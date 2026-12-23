# nupyml.optimize
<!-- agent-hint
covers: public classes and functions of nupyml.optimize, with signatures
source: nupyml/optimize/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 32 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `admm_lasso` | function | `(X, y, alpha, rho=1.0, n_iter=200)` | Solve the lasso by ADMM -- split the smooth fit from the L1 penalty. |
| `augmented_lagrangian` | function | `(f, grad, x0, constraint, constraint_jac, rho0=1.0, max_outer=30, max_inner=100, tol=1e-08)` | Drive a constraint exact by updating MULTIPLIERS (Hestenes; Powell, 1969). |
| `basin_hopping` | function | `(f, x0, step_size=1.0, n_iter=100, T=1.0, local=None, random_state=None)` | Hop between BASINS to escape local minima (Wales & Doye, 1997). |
| `chambolle_pock` | function | `(K, Kt, prox_fs, prox_g, x0, sigma=None, tau=None, theta=1.0, L=None, max_iter=300)` | Solve a saddle-point problem by PRIMAL-DUAL splitting (Chambolle & Pock, 2011). |
| `conjugate_gradient` | function | `(A, b, x0=None, tol=1e-10, max_iter=None)` | Solve ``A x = b`` for symmetric positive-definite ``A`` (Hestenes-Stiefel). |
| `cross_entropy_method` | function | `(f, x0, sigma0=1.0, pop_size=50, elite_frac=0.2, max_iter=100, tol=1e-08, random_state=None)` | Optimize by SAMPLING and refitting the elite (Rubinstein, 1997). |
| `douglas_rachford` | function | `(prox_f, prox_g, x0, gamma=1.0, max_iter=500, tol=1e-09)` | Minimise ``f(x) + g(x)`` using only each term's PROXIMAL operator (Lions & Mercier, 1979). |
| `fista` | function | `(grad_f, prox, x0, L, n_iter=200)` | FISTA: accelerated proximal gradient for ``min f(x) + g(x)`` (Beck-Teboulle). |
| `frank_wolfe` | function | `(grad, linear_oracle, x0, max_iter=200, tol=1e-08)` | Optimize over a constraint set WITHOUT ever projecting (Frank & Wolfe, 1956). |
| `greedy_set_cover` | function | `(sets, *, weights=None, universe=None, lazy=True)` | Choose sets until each item of the universe is in one of them. |
| `interior_point_qp` | function | `(P, q, G=None, h=None, max_iter=100, tol=1e-08)` | Solve a constrained QP by walking down the MIDDLE of the feasible set |
| `lasso_fista` | function | `(X, y, alpha, n_iter=500)` | Solve the lasso ``0.5\|\|Xw - y\|\|^2 + alpha\|\|w\|\|_1`` with FISTA. |
| `lbfgs` | function | `(f, grad, x0, m=10, max_iter=200, tol=1e-06, c1=0.0001, c2=0.9)` | Newton-like steps from a LIMITED MEMORY of past gradients (Nocedal, 1980). |
| `levenberg_marquardt` | function | `(residuals, jacobian, x0, max_iter=100, tol=1e-08, lam0=0.001)` | Interpolate between gradient descent and Gauss-Newton (Levenberg 1944; ...). |
| `linprog_simplex` | function | `(c, A_ub, b_ub, max_iter=1000)` | Minimise ``c·x`` subject to ``A_ub x <= b_ub`` and ``x >= 0``. |
| `mirror_descent` | function | `(grad, x0, eta=0.1, max_iter=500, tol=1e-09)` | Gradient descent in the RIGHT geometry -- here the simplex (Nemirovski, 1983). |
| `nelder_mead` | function | `(f, x0, step=0.5, max_iter=1000, tol=1e-08)` | Nelder-Mead: minimise using only function VALUES, no gradient. |
| `nonlinear_conjugate_gradient` | function | `(f, grad, x0, method='polak-ribiere', max_iter=500, tol=1e-06)` | Minimise a smooth function along CONJUGATE directions (Fletcher & Reeves, 1964). |
| `owlqn` | function | `(f, grad, x0, l1=0.1, m=10, max_iter=200, tol=1e-06)` | L-BFGS extended to an L1 penalty (Andrew & Gao, 2007). |
| `particle_swarm` | function | `(f, bounds, n_particles=30, max_iter=200, w=0.7, c1=1.5, c2=1.5, random_state=None)` | Particle swarm: a population that steers toward good regions collectively. |
| `pattern_search` | function | `(f, x0, step=1.0, shrink=0.5, expand=1.0, tol=1e-08, max_iter=1000)` | Minimise using only function values, on a MESH that adapts (Torczon, 1997). |
| `powell` | function | `(f, x0, max_iter=100, tol=1e-08)` | Minimise using only function VALUES -- no gradient (Powell, 1964). |
| `proximal_newton` | function | `(smooth_grad, smooth_hess, x0, l1=0.1, max_iter=100, tol=1e-08, inner_iter=200)` | Second-order curvature on the smooth part of an L1 problem (Lee, 2014). |
| `quadratic_program` | function | `(P, q, G=None, h=None, max_iter=100)` | Minimise ``0.5 x'Px + q'x`` s.t. ``Gx <= h`` by the ACTIVE-SET method. |
| `saga` | function | `(grad_i, x0, n_samples, lr=0.05, epochs=50, random_state=None)` | Variance reduction with a gradient TABLE, no snapshots (Defazio, 2014). |
| `simulated_annealing` | function | `(f, x0, bounds=None, T0=1.0, cooling=0.995, max_iter=5000, random_state=None)` | Simulated annealing: escape local minima by accepting UPHILL moves early. |
| `slsqp` | function | `(f, grad, x0, eq_constraint, eq_jac, max_iter=100, tol=1e-08)` | Solve an equality-constrained problem by a sequence of QPs (Kraft, 1988). |
| `soft_threshold` | function | `(x, thresh)` | Prox of the L1 norm: shrink toward zero by ``thresh``, clamping at 0. |
| `spsa` | function | `(f, x0, a=0.1, c=0.1, alpha=0.602, gamma=0.101, max_iter=1000, random_state=None)` | Estimate a gradient from TWO function evaluations (Spall, 1992). |
| `subgradient_method` | function | `(subgrad, x0, step='1/k', step_size=0.1, max_iter=1000, f=None)` | Minimise a CONVEX but non-smooth function using any subgradient (Shor, 1985). |
| `svrg` | function | `(grad_i, x0, n_samples, lr=0.05, epochs=50, random_state=None)` | SGD with the convergence of full-batch, via a SNAPSHOT (Johnson & Zhang, 2013). |
| `trust_region_newton_cg` | function | `(f, grad, hessp, x0, max_iter=100, tol=1e-06, max_radius=10.0)` | Second-order steps you can TRUST, by bounding their size (Steihaug, 1983). |

---
[← nupyml.optimal_transport](optimal_transport.md) · [Home](../index.md) · [nupyml.ordinal →](ordinal.md)
