# nupyml.calibration
<!-- agent-hint
covers: public classes and functions of nupyml.calibration, with signatures
source: nupyml/calibration/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 5 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BetaCalibration` | class | `()` | Beta calibration: a flexible 2-parameter map for binary probabilities |
| `CalibratedClassifierCV` | class | `(estimator, method='sigmoid', cv=5)` | Calibrate a classifier's scores with cross-validated Platt/isotonic maps. |
| `HistogramBinning` | class | `(n_bins=10)` | Calibrate binary probabilities by BINNING and using each bin's accuracy. |
| `TemperatureScaling` | class | `(max_iter=200)` | Divide the logits by a single learned temperature ``T`` (Guo et al., 2017). |
| `expected_calibration_error` | function | `(y_true, probs, n_bins=10)` | ECE: the gap between confidence and accuracy, averaged over bins. |
| `learn_then_test` | function | `(losses, alpha, delta=0.1, method='hb', correction='bonferroni', starts=None)` | The columns of ``losses`` whose risk is at most alpha. |
| `rcps_threshold` | function | `(losses, lambdas, alpha, delta=0.1, method='wsr')` | The smallest parameter whose risk is at most alpha, with probability 1 - delta. |
| `risk_p_value` | function | `(losses, alpha, method='hb')` | A p-value for the hypothesis that the risk is above ``alpha``. |
| `risk_upper_bound` | function | `(losses, delta=0.1, method='wsr')` | An upper bound on the risk that holds with probability 1 - delta. |

---
[← nupyml.base](base.md) · [Home](../index.md) · [nupyml.causal →](causal.md)
