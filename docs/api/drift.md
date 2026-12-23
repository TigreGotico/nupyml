# nupyml.drift
<!-- agent-hint
covers: public classes and functions of nupyml.drift, with signatures
source: nupyml/drift/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ADWIN` | class | `(delta=0.002)` | ADaptive WINdowing: keep a window, split it where the means diverge. |
| `DDM` | class | `(warning_level=2.0, drift_level=3.0, min_samples=30)` | Drift Detection Method: watch a classifier's error rate rise. |
| `EDDM` | class | `(warning_level=0.95, drift_level=0.9, min_errors=30)` | Early Drift Detection Method: watch the SPACING between errors. |
| `FOCuS` | class | `(threshold=10.0, mean=None, std=1.0)` | Functional Online CuSUM: CUSUM for every size of change at once. |
| `KSWIN` | class | `(alpha=0.005, window_size=100, stat_size=30)` | Kolmogorov-Smirnov Windowing: distribution-free drift on window shape. |
| `PageHinkley` | class | `(delta=0.5, threshold=10.0)` | The Page-Hinkley test: a cumulative sum that trips on a sustained shift. |

---
[← nupyml.discriminant](discriminant.md) · [Home](../index.md) · [nupyml.dummy →](dummy.md)
