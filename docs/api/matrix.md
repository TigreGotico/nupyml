# nupyml.matrix
<!-- agent-hint
covers: public classes and functions of nupyml.matrix, with signatures
source: nupyml/matrix/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

2 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `RobustPCA` | class | `(lam=None, mu=None, max_iter=200, tol=1e-07)` | Split a matrix into LOW-RANK + SPARSE parts (Candès et al., 2011). |
| `SoftImpute` | class | `(lam=1.0, max_iter=200, tol=1e-06)` | Matrix completion by iterative soft-thresholded SVD (Mazumder et al., 2010). |
| `singular_value_threshold` | function | `(X, tau)` | Proximal operator of the NUCLEAR norm: soft-threshold the singular values. |

---
[← nupyml.manifold](manifold.md) · [Home](../index.md) · [nupyml.meta →](meta.md)
