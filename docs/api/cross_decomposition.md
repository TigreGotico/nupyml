# nupyml.cross_decomposition
<!-- agent-hint
covers: public classes and functions of nupyml.cross_decomposition, with signatures
source: nupyml/cross_decomposition/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

3 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `CCA` | class | `(n_components=2, reg=1e-06)` | Canonical Correlation Analysis: the maximally CORRELATED directions. |
| `PLSCanonical` | class | `(n_components=2, scale=True, max_iter=500, tol=1e-08)` | PLS in symmetric (canonical) mode -- both blocks treated as targets. |
| `PLSRegression` | class | `(n_components=2, scale=True, max_iter=500, tol=1e-08)` | Partial Least Squares: project X onto directions that predict Y. |

---
[← nupyml.covariance](covariance.md) · [Home](../index.md) · [nupyml.datasets →](datasets.md)
