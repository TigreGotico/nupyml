# nupyml.imbalance
<!-- agent-hint
covers: public classes and functions of nupyml.imbalance, with signatures
source: nupyml/imbalance/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

12 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ADASYN` | class | `(k_neighbors=5, random_state=None)` | Adaptive synthesis: MORE synthetic points where the minority is hard. |
| `BalancedRandomForest` | class | `(n_estimators=50, max_depth=None, random_state=None)` | A random forest where every tree trains on a balanced bootstrap. |
| `BorderlineSMOTE` | class | `(k_neighbors=5, random_state=None)` | SMOTE that synthesises ONLY near the decision boundary. |
| `CondensedNearestNeighbour` | class | `()` | Hart's condensed nearest neighbour rule (Hart, 1968). |
| `EasyEnsemble` | class | `(estimator=None, n_estimators=10, random_state=None)` | Bag several INDEPENDENT balanced learners over different undersamples. |
| `EditedNearestNeighbours` | class | `(n_neighbors=3)` | Wilson's edited nearest neighbour rule (Wilson, 1972). |
| `NearMiss` | class | `(n_neighbors=3)` | Undersample the majority by keeping points CLOSEST to the minority. |
| `RUSBoost` | class | `(n_estimators=50, learning_rate=1.0, random_state=None)` | AdaBoost that random-undersamples the majority before each weak learner. |
| `RandomOverSampler` | class | `(random_state=None)` | Duplicate minority points until the classes balance. |
| `RandomUnderSampler` | class | `(random_state=None)` | Drop majority points until the classes balance. |
| `SMOTE` | class | `(k_neighbors=5, random_state=None)` | Synthetic Minority Over-sampling: interpolate, do not copy. |
| `TomekLinks` | class | `()` | Clean the boundary by removing majority points in Tomek links. |

---
[← nupyml.image](image.md) · [Home](../index.md) · [nupyml.impute →](impute.md)
