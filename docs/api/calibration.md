# nupyml.calibration
<!-- agent-hint
covers: public classes and functions of nupyml.calibration, with signatures
source: nupyml/calibration/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BetaCalibration` | class | `()` | Beta calibration: a flexible 2-parameter map for binary probabilities |
| `CalibratedClassifierCV` | class | `(estimator, method='sigmoid', cv=5)` | Calibrate a classifier's scores with cross-validated Platt/isotonic maps. |
| `HistogramBinning` | class | `(n_bins=10)` | Calibrate binary probabilities by BINNING and using each bin's accuracy. |
| `TemperatureScaling` | class | `(max_iter=200)` | Divide the logits by a single learned temperature ``T`` (Guo et al., 2017). |
| `expected_calibration_error` | function | `(y_true, probs, n_bins=10)` | ECE: the gap between confidence and accuracy, averaged over bins. |

---
[← nupyml.base](base.md) · [Home](../index.md) · [nupyml.causal →](causal.md)
