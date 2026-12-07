# nupyml.tree
<!-- agent-hint
covers: public classes and functions of nupyml.tree, with signatures
source: nupyml/tree/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `DecisionTreeClassifier` | class | `(criterion='gini', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, min_impurity_decrease=0.0, ccp_alpha=0.0, monotonic_cst=None, random_state=None)` | A classification tree. Leaves store class counts; ``predict_proba`` |
| `DecisionTreeRegressor` | class | `(criterion='squared_error', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, min_impurity_decrease=0.0, ccp_alpha=0.0, monotonic_cst=None, random_state=None)` | A regression tree. Leaves store the mean of their samples. |
| `LinearTreeRegressor` | class | `(max_depth=3, min_samples_leaf=10, alpha=1.0)` | A regression tree with LINEAR models in the leaves (piecewise-linear). |
| `ObliviousDecisionTreeClassifier` | class | `(max_depth=4, n_thresholds=32)` | Oblivious decision tree for classification (majority-vote leaves). |
| `ObliviousDecisionTreeRegressor` | class | `(max_depth=4, n_thresholds=32)` | Oblivious decision tree for regression (mean-value leaves). |

---
[← nupyml.topic](topic.md) · [Home](../index.md) · [nupyml.tsclass →](tsclass.md)
