# Causal Inference & Survival Analysis

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.causal` — tested in `test/test_causal2.py`

- `InversePropensityWeighting` — Reweight the sample to mimic a randomised trial.
- `DoublyRobust` — Two models, and unbiased if EITHER one is right.
- `propensity_score` — P(treated | covariates): each subject's probability of getting treatment.
- `PropensityMatching` — Pair each treated subject with the untreated one most like them.
- `uplift_score` — Per-subject uplift: how much the treatment changes THIS person's outcome.
- `InstrumentalVariables` — Two-stage least squares -- identify an effect despite UNOBSERVED confounding.
- `DoubleML` — Double / debiased machine learning for the average treatment effect
- `TLearner` — CATE by fitting SEPARATE outcome models per treatment arm.
- `XLearner` — CATE that IMPUTES individual effects then models them (Künzel et al., 2019).
- `difference_in_differences` — The DiD estimator: subtract the control group's TREND from the treated's.
- `SyntheticControl` — Build a weighted combination of controls that mimics the treated unit
- `notears_linear` — NOTEARS: learn a causal DAG by CONTINUOUS optimization (Zheng et al., 2018).
- `CausalForest` — How the treatment effect VARIES across people (Wager & Athey, 2018).
- `RegressionDiscontinuity` — Identify an effect at a sharp CUTOFF rule (Thistlethwaite & Campbell, 1960).
- `RLearner` — Isolate the heterogeneous effect by RESIDUALISING (Nie & Wager, 2021).

## `nupyml.survival` — tested in `test/test_survival_advanced.py`

- `KaplanMeier` — The survival curve ``S(t) = P(event has not happened by t)``, censored-aware.
- `NelsonAalen` — The cumulative hazard ``H(t)`` -- Kaplan-Meier's natural companion.
- `CoxPH` — Cox proportional hazards: what covariates DO to the risk.
- `concordance_index` — Harrell's C-index: does the model rank who-fails-first correctly?
- `RandomSurvivalForest` — A random forest for censored time-to-event data.
- `AFT` — Accelerated Failure Time: model log-TIME directly, not the hazard.
- `AalenAdditiveHazards` — Additive hazards regression -- effects that CHANGE over time.
- `AalenJohansen` — Cumulative incidence under COMPETING RISKS (Aalen-Johansen estimator).
- `WeibullAFT` — Parametric accelerated failure time with a Weibull baseline.
- `brier_score` — IPCW Brier score at time ``t``: calibrated squared error under censoring.
- `integrated_brier_score` — Average the Brier score over a grid of times -- one summary of calibration.
- `time_dependent_auc` — Cumulative/dynamic AUC at ``t``: can the risk score tell who fails by ``t``

## `nupyml.changepoint` — tested in `test/test_survival_changepoint_copula.py`

- `pelt` — PELT: the OPTIMAL segmentation under a per-change penalty, in ~O(n).
- `binary_segmentation` — Greedy segmentation: split at the single best point, then recurse.
- `cusum` — CUSUM: flag a mean shift from when the cumulative sum starts drifting.
- `bocpd` — Bayesian Online Change-Point Detection: a posterior over the last change.

_Total public names on this page: 31._
