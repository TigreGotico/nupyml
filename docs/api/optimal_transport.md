# nupyml.optimal_transport
<!-- agent-hint
covers: public classes and functions of nupyml.optimal_transport, with signatures
source: nupyml/optimal_transport/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 10 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `barycenter` | function | `(distributions, weights=None, reg=0.1, n_iter=100)` | The Wasserstein "average" of several distributions on a shared support. |
| `energy_distance` | function | `(X, Y)` | Energy distance: MMD's kernel-free cousin, using plain distances. |
| `gromov_wasserstein` | function | `(D1, D2, a=None, b=None, reg=0.05, n_iter=100)` | Align distributions living in DIFFERENT spaces, via intra-domain distances. |
| `mmd` | function | `(X, Y, gamma=1.0)` | Maximum Mean Discrepancy: a kernel test of whether two samples MATCH. |
| `ot_domain_adaptation` | function | `(X_source, y_source, X_target, reg=0.1)` | Transport labelled SOURCE points onto the TARGET distribution. |
| `ot_mapping` | function | `(Xs, Xt, reg=0.1, p=2)` | Barycentric transport MAP: where does each source point go in the target? |
| `sinkhorn` | function | `(a, b, cost, reg=0.1, n_iter=200, tol=1e-09)` | Entropic optimal transport by Sinkhorn iterations. |
| `sinkhorn_unbalanced` | function | `(a, b, cost, reg=0.1, reg_marginal=1.0, n_iter=200)` | Unbalanced OT: relax the marginal constraints so mass can be created/destroyed. |
| `sliced_wasserstein` | function | `(X, Y, n_projections=50, p=2, random_state=None)` | Average 1-D Wasserstein distance over many random PROJECTIONS. |
| `wasserstein_distance` | function | `(x, y, p=2, reg=None)` | The optimal-transport distance between two point sets (uniform weights). |

---
[← nupyml.nonparametric](nonparametric.md) · [Home](../index.md) · [nupyml.optimize →](optimize.md)
