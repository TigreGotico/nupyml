# nupyml.base
<!-- agent-hint
covers: public classes and functions of nupyml.base, with signatures
source: nupyml/base.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 4 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BaseEstimator` | class | `()` | Base class for all estimators. |
| `ClassifierMixin` | class | `()` |  |
| `ClusterMixin` | class | `()` |  |
| `DensityMixin` | class | `()` |  |
| `RegressorMixin` | class | `()` |  |
| `TransformerMixin` | class | `()` |  |
| `check_is_fitted` | function | `(estimator, attributes=None)` |  |
| `clone` | function | `(estimator)` | Return an unfitted copy of ``estimator`` with the same parameters. |
| `get_tags` | function | `(estimator)` | Return the tags of ``estimator``: the data it accepts. |
| `is_fitted` | function | `(estimator)` |  |

---
[← nupyml.autograd](autograd.md) · [Home](../index.md) · [nupyml.calibration →](calibration.md)
