# nupyml.active
<!-- agent-hint
covers: public classes and functions of nupyml.active, with signatures
source: nupyml/active/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 6 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `core_set` | function | `(X_pool, X_labelled=None, n_instances=1)` | Greedy k-center: pick points that best COVER the space, model-free. |
| `entropy_sampling` | function | `(model, X, n_instances=1)` | Query where the full predictive distribution is most uncertain (highest |
| `expected_model_change` | function | `(model, X, n_instances=1)` | Query the point whose label would most CHANGE the model. |
| `margin_sampling` | function | `(model, X, n_instances=1)` | Query where the top TWO classes are closest -- the smallest margin. |
| `query_by_committee` | function | `(models, X, n_instances=1)` | Query where a COMMITTEE of models disagrees most (vote entropy). |
| `uncertainty_sampling` | function | `(model, X, n_instances=1)` | Query where the model's TOP prediction is least confident. |

---
[Home](../index.md) · [nupyml.anomaly →](anomaly.md)
