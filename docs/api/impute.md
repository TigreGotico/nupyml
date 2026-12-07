# nupyml.impute
<!-- agent-hint
covers: public classes and functions of nupyml.impute, with signatures
source: nupyml/impute/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `IterativeImputer` | class | `(estimator=None, max_iter=10, tol=0.001, missing_values=nan, random_state=None)` | Round-robin regression imputation (MICE-style, ridge by default). |
| `KNNImputer` | class | `(n_neighbors=5, weights='uniform', missing_values=nan)` | Impute from the k nearest neighbors under nan-euclidean distance. |
| `MissingIndicator` | class | `(missing_values=nan, features='missing-only')` | Base class for all estimators. |
| `SimpleImputer` | class | `(missing_values=nan, strategy='mean', fill_value=None)` | Base class for all estimators. |

---
[← nupyml.imbalance](imbalance.md) · [Home](../index.md) · [nupyml.inference →](inference.md)
