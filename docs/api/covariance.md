# nupyml.covariance
<!-- agent-hint
covers: public classes and functions of nupyml.covariance, with signatures
source: nupyml/covariance/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `EmpiricalCovariance` | class | `()` | The plain sample covariance -- the baseline the others improve on. |
| `GraphicalLasso` | class | `(alpha=0.1, max_iter=100, tol=0.0001)` | A SPARSE precision matrix: learn the graph of direct relationships. |
| `LedoitWolf` | class | `()` | Shrinkage toward the identity, at the PROVABLY optimal intensity. |
| `MinCovDet` | class | `(support_fraction=None, n_trials=30, random_state=None)` | Minimum Covariance Determinant: fit the covariance to the CLEAN core. |
| `OAS` | class | `()` | Oracle Approximating Shrinkage: a shrinkage formula tuned for Gaussians. |
| `ShrunkCovariance` | class | `(shrinkage=0.1)` | Blend the sample covariance with a scaled identity, at a FIXED intensity. |

---
[← nupyml.copula](copula.md) · [Home](../index.md) · [nupyml.cross_decomposition →](cross_decomposition.md)
