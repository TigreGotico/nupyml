# nupyml.metric_learning
<!-- agent-hint
covers: public classes and functions of nupyml.metric_learning, with signatures
source: nupyml/metric_learning/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ITML` | class | `(gamma=1.0, n_constraints=200, max_iter=1000, random_state=None)` | Information-Theoretic Metric Learning: stay close to a prior metric. |
| `LFDA` | class | `(n_components=None, n_neighbors=7)` | Local Fisher Discriminant Analysis: LDA that respects MULTIMODAL classes. |
| `LMNN` | class | `(k=3, mu=0.5, max_iter=100, learning_rate=0.001, random_state=None)` | Large Margin Nearest Neighbours: pull targets in, push impostors out. |
| `NCA` | class | `(n_components=None, max_iter=100, learning_rate=0.01, random_state=None)` | Learn a linear transform that makes leave-one-out kNN work. |
| `RCA` | class | `(n_components=None)` | Relevant Component Analysis: whiten away WITHIN-chunk variation. |

---
[← nupyml.meta](meta.md) · [Home](../index.md) · [nupyml.metrics →](metrics.md)
