# nupyml.calibration
<!-- agent-hint
covers: public classes and functions of nupyml.calibration, with signatures
source: nupyml/calibration/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 2 functions. Read the docstring of each name for its parameters.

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

---
[← nupyml.base](base.md) · [Home](../index.md) · [nupyml.causal →](causal.md)
