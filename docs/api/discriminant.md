# nupyml.discriminant
<!-- agent-hint
covers: public classes and functions of nupyml.discriminant, with signatures
source: nupyml/discriminant/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `LinearDiscriminantAnalysis` | class | `(n_components=None, reg=1e-06, shrinkage=None)` | One Gaussian for each class, with one covariance for all classes. |
| `QuadraticDiscriminantAnalysis` | class | `(reg_param=1e-06)` |  |
| `RegularizedDiscriminantAnalysis` | class | `(pooling=0.5, shrinkage=0.0)` | Friedman's regularised discriminant analysis (Friedman, 1989). |
| `StreamingLinearDiscriminantAnalysis` | class | `(reg=1e-06)` | Streaming LDA: one mean per class and one shared covariance. |

---
[← nupyml.decomposition](decomposition.md) · [Home](../index.md) · [nupyml.drift →](drift.md)
