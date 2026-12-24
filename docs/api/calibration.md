# nupyml.calibration
<!-- agent-hint
covers: public classes and functions of nupyml.calibration, with signatures
source: nupyml/calibration/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BBQCalibration` | class | `(C=10.0)` | Average many histogram binnings, weighted by their Bayesian score. |
| `BetaCalibration` | class | `()` | Beta calibration: a flexible 2-parameter map for binary probabilities |
| `CalibratedClassifierCV` | class | `(estimator, method='sigmoid', cv=5)` | Calibrate a classifier's scores with cross-validated Platt/isotonic maps. |
| `DirichletCalibration` | class | `(reg_lambda=0.001, reg_mu=None, max_iter=1000)` | Calibrate multiclass probabilities with a linear map of their logarithms. |
| `HistogramBinning` | class | `(n_bins=10)` | Calibrate binary probabilities by BINNING and using each bin's accuracy. |
| `TemperatureScaling` | class | `(max_iter=200)` | Divide the logits by a single learned temperature ``T`` (Guo et al., 2017). |
| `conformal_risk_control` | function | `(losses, lambdas, alpha, max_loss=1.0)` | The smallest parameter whose expected loss on a new item is at most alpha. |
| `expected_calibration_error` | function | `(y_true, probs, n_bins=10)` | ECE: the gap between confidence and accuracy, averaged over bins. |
| `learn_then_test` | function | `(losses, alpha, delta=0.1, method='hb', correction='bonferroni', starts=None)` | The columns of ``losses`` whose risk is at most alpha. |
| `rcps_threshold` | function | `(losses, lambdas, alpha, delta=0.1, method='wsr')` | The smallest parameter whose risk is at most alpha, with probability 1 - delta. |
| `risk_p_value` | function | `(losses, alpha, method='hb')` | A p-value for the hypothesis that the risk is above ``alpha``. |
| `risk_upper_bound` | function | `(losses, delta=0.1, method='wsr')` | An upper bound on the risk that holds with probability 1 - delta. |

---
[← nupyml.base](base.md) · [Home](../index.md) · [nupyml.causal →](causal.md)
