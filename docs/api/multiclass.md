# nupyml.multiclass
<!-- agent-hint
covers: public classes and functions of nupyml.multiclass, with signatures
source: nupyml/multiclass/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ClassifierChain` | class | `(estimator, order=None, random_state=None)` | Chain of binary classifiers; each sees earlier predictions as features. |
| `MultiOutputClassifier` | class | `(estimator)` | One independent classifier per output column. |
| `MultiOutputRegressor` | class | `(estimator)` |  |
| `OneVsOneClassifier` | class | `(estimator)` |  |
| `OneVsRestClassifier` | class | `(estimator)` |  |
| `OutputCodeClassifier` | class | `(estimator, code_size=1.5, random_state=None)` | Error-correcting output codes. |

---
[← nupyml.model_selection](model_selection.md) · [Home](../index.md) · [nupyml.multilabel →](multilabel.md)
