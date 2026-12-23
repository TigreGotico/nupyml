# nupyml.survival
<!-- agent-hint
covers: public classes and functions of nupyml.survival, with signatures
source: nupyml/survival/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

8 classes and 4 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AFT` | class | `(max_iter=100)` | Accelerated Failure Time: model log-TIME directly, not the hazard. |
| `AalenAdditiveHazards` | class | `()` | Additive hazards regression -- effects that CHANGE over time. |
| `AalenJohansen` | class | `()` | Cumulative incidence under COMPETING RISKS (Aalen-Johansen estimator). |
| `CoxPH` | class | `(l2=0.0, max_iter=100, ties='breslow')` | Cox proportional hazards: what covariates DO to the risk. |
| `KaplanMeier` | class | `()` | The survival curve ``S(t) = P(event has not happened by t)``, censored-aware. |
| `NelsonAalen` | class | `()` | The cumulative hazard ``H(t)`` -- Kaplan-Meier's natural companion. |
| `RandomSurvivalForest` | class | `(n_estimators=50, max_depth=4, min_samples_leaf=10, max_features='sqrt', random_state=None)` | A random forest for censored time-to-event data. |
| `WeibullAFT` | class | `(max_iter=200)` | Parametric accelerated failure time with a Weibull baseline. |
| `brier_score` | function | `(durations, events, survival_pred, t, train_durations=None, train_events=None)` | IPCW Brier score at time ``t``: calibrated squared error under censoring. |
| `concordance_index` | function | `(durations, events, risk_scores)` | Harrell's C-index: does the model rank who-fails-first correctly? |
| `integrated_brier_score` | function | `(durations, events, survival_pred_fn, times)` | Average the Brier score over a grid of times -- one summary of calibration. |
| `time_dependent_auc` | function | `(durations, events, risk_scores, t)` | Cumulative/dynamic AUC at ``t``: can the risk score tell who fails by ``t`` |

---
[← nupyml.streaming](streaming.md) · [Home](../index.md) · [nupyml.svm →](svm.md)
