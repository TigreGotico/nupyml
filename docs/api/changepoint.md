# nupyml.changepoint
<!-- agent-hint
covers: public classes and functions of nupyml.changepoint, with signatures
source: nupyml/changepoint/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 4 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `binary_segmentation` | function | `(signal, penalty=None, max_cps=None)` | Greedy segmentation: split at the single best point, then recurse. |
| `bocpd` | function | `(signal, hazard=0.01, mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0, prune=0.0)` | Bayesian Online Change-Point Detection: a posterior over the last change. |
| `cusum` | function | `(signal, threshold=None, drift=0.0)` | CUSUM: flag a mean shift from when the cumulative sum starts drifting. |
| `pelt` | function | `(signal, penalty=None)` | PELT: the OPTIMAL segmentation under a per-change penalty, in ~O(n). |

---
[← nupyml.causal](causal.md) · [Home](../index.md) · [nupyml.cluster →](cluster.md)
