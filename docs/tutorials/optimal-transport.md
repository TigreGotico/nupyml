# Optimal transport and metric learning
<!-- agent-hint
covers: the optimal_transport and metric_learning packages
source: nupyml/optimal_transport/, nupyml/metric_learning/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: graphs-and-embeddings.md
-->

Optimal transport measures the cost of moving one distribution onto another. `metric_learning` learns the distance itself.

## Example

```python
import numpy as np
from nupyml.optimal_transport import wasserstein_distance

a = np.array([0.0, 1.0, 2.0])
b = np.array([1.0, 2.0, 3.0])
print(wasserstein_distance(a, b))
# 1.0
```

## Optimal transport

| Function | Notes |
| :--- | :--- |
| `sinkhorn` | Entropic regularisation |
| `wasserstein_distance` | Exact in one dimension by sort and match |
| `sinkhorn_unbalanced` | Mass relaxed. It resists outliers |
| `sliced_wasserstein` | Random one-dimensional projections for high dimensions |
| `gromov_wasserstein` | Aligns distributions in different spaces, from structure only |
| `barycenter`, `ot_mapping`, `ot_domain_adaptation` | Barycentres, barycentric mapping and domain adaptation |
| `mmd`, `energy_distance` | Two-sample distances |

## Metric learning

`ITML` (LogDet), `LFDA` (locally weighted LDA), `RCA` (whitens within-chunklet variation), `LMNN` and `NCA`.

---
[← Multi-label and active learning](multilabel-and-active.md) · [Home](../index.md) · [Graphs and embeddings →](graphs-and-embeddings.md)
