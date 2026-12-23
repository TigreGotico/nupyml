# nupyml.changepoint
<!-- agent-hint
covers: public classes and functions of nupyml.changepoint, with signatures
source: nupyml/changepoint/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 9 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `bic_speaker_change` | function | `(features, penalty_weight=1.0, window=100, step=50, min_size=None, reg=1e-06)` | Find speaker turns in a sequence of frames by the BIC criterion. |
| `binary_segmentation` | function | `(signal, penalty=None, max_cps=None)` | Greedy segmentation: split at the single best point, then recurse. |
| `bocpd` | function | `(signal, hazard=0.01, mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0, prune=0.0)` | Bayesian Online Change-Point Detection: a posterior over the last change. |
| `cusum` | function | `(signal, threshold=None, drift=0.0)` | CUSUM: flag a mean shift from when the cumulative sum starts drifting. |
| `e_divisive` | function | `(signal, alpha=1.0, min_size=30, sig_level=0.05, n_permutations=199, max_changes=None, random_state=None)` | E-divisive: find changes in distribution by energy distance. |
| `ewma_chart` | function | `(signal, mean=None, std=None, lam=0.2, limit=3.0)` | EWMA control chart: flag when a weighted average of the past leaves its band. |
| `pelt` | function | `(signal, penalty=None)` | PELT: the OPTIMAL segmentation under a per-change penalty, in ~O(n). |
| `shewhart_chart` | function | `(signal, mean=None, std=None, limit=3.0)` | Shewhart individuals chart: flag samples outside ``mean +- limit * std``. |
| `wild_binary_segmentation` | function | `(signal, threshold=None, n_intervals=5000, random_state=None)` | Binary segmentation that searches many random sub-intervals. |

---
[← nupyml.causal](causal.md) · [Home](../index.md) · [nupyml.cluster →](cluster.md)
