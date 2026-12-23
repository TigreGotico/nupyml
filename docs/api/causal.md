# nupyml.causal
<!-- agent-hint
covers: public classes and functions of nupyml.causal, with signatures
source: nupyml/causal/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

11 classes and 6 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `CausalForest` | class | `(n_estimators=100, max_depth=4, min_leaf=5, random_state=None)` | How the treatment effect VARIES across people (Wager & Athey, 2018). |
| `DoubleML` | class | `(outcome_model=None, treatment_model=None, cv=2, random_state=None)` | Double / debiased machine learning for the average treatment effect |
| `DoublyRobust` | class | `(outcome_model=None, propensity_model=None)` | Two models, and unbiased if EITHER one is right. |
| `InstrumentalVariables` | class | `()` | Two-stage least squares -- identify an effect despite UNOBSERVED confounding. |
| `InversePropensityWeighting` | class | `(propensity_model=None)` | Reweight the sample to mimic a randomised trial. |
| `PropensityMatching` | class | `(propensity_model=None, caliper=0.1)` | Pair each treated subject with the untreated one most like them. |
| `RLearner` | class | `(outcome_model=None, propensity_model=None)` | Isolate the heterogeneous effect by RESIDUALISING (Nie & Wager, 2021). |
| `RegressionDiscontinuity` | class | `(cutoff=0.0, bandwidth=None)` | Identify an effect at a sharp CUTOFF rule (Thistlethwaite & Campbell, 1960). |
| `SyntheticControl` | class | `(max_iter=5000, lr=0.01)` | Build a weighted combination of controls that mimics the treated unit |
| `TLearner` | class | `(base_estimator=None)` | CATE by fitting SEPARATE outcome models per treatment arm. |
| `XLearner` | class | `(base_estimator=None)` | CATE that IMPUTES individual effects then models them (Künzel et al., 2019). |
| `difference_in_differences` | function | `(y_control_pre, y_control_post, y_treated_pre, y_treated_post)` | The DiD estimator: subtract the control group's TREND from the treated's. |
| `notears_linear` | function | `(X, lambda1=0.1, max_iter=100, h_tol=1e-08, rho_max=1e+16)` | NOTEARS: learn a causal DAG by CONTINUOUS optimization (Zheng et al., 2018). |
| `propensity_score` | function | `(X, treatment, model=None)` | P(treated \| covariates): each subject's probability of getting treatment. |
| `self_normalized_ips` | function | `(rewards, logged_propensity, target_propensity)` | Value of a target policy, as a weighted mean of the logged rewards. |
| `switch_estimator` | function | `(rewards, actions, logging_policy, target_policy, reward_predictions=None, tau=None, max_reward=None, doubly_robust=False)` | SWITCH: importance weights where they are small, a reward model elsewhere. |
| `uplift_score` | function | `(model_treated, model_control, X)` | Per-subject uplift: how much the treatment changes THIS person's outcome. |

---
[← nupyml.calibration](calibration.md) · [Home](../index.md) · [nupyml.changepoint →](changepoint.md)
