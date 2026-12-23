# Statistics and inference
<!-- agent-hint
covers: the stats package (regression with inference, diagnostics) and the inference package (MCMC, variational methods, conformal prediction)
source: nupyml/stats/regression.py, nupyml/stats/diagnostics.py, nupyml/inference/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: index.md
-->

Most of the library predicts. The `stats` and `inference` packages quantify uncertainty: standard errors, p-values, confidence intervals and coverage guarantees.

## Example

```python
import numpy as np
from nupyml.ensemble import RandomForestRegressor
from nupyml.inference import ConformalRegressor
from nupyml.stats import OLS

rng = np.random.RandomState(0)
X = rng.normal(size=(100, 2))
y = 1.0 + 2.0 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=100)
model = OLS().fit(X, y)
print(model.summary())
print(model.conf_int().round(3))

X_big = rng.normal(size=(600, 2))
y_big = 1.0 + 2.0 * X_big[:, 0] - 0.5 * X_big[:, 1] + rng.normal(scale=0.5, size=600)
X_new = rng.normal(size=(2000, 2))
y_new = 1.0 + 2.0 * X_new[:, 0] - 0.5 * X_new[:, 1] + rng.normal(scale=0.5, size=2000)
cp = ConformalRegressor(RandomForestRegressor(n_estimators=20, random_state=0), random_state=0).fit(X_big, y_big)
lo, hi = cp.predict_interval(X_new, coverage=0.9)
print(round(float(((y_new >= lo) & (y_new <= hi)).mean()), 3))
# OLS   n=100   R2=0.9553   adjR2=0.9543   AIC=139.5   BIC=147.3
# --------------------------------------------------------------
# term              coef   std err       t    P>|t|    [0.025    0.975]
# const           0.9743    0.0484   20.14    0.000    0.8783    1.0703
# x0              2.0552    0.0469   43.84    0.000    1.9622    2.1483
# x1             -0.5270    0.0472  -11.17    0.000   -0.6206   -0.4334
# [[ 0.878  1.07 ]
#  [ 1.962  2.148]
#  [-0.621 -0.433]]
# 0.892
```

## stats: inference, not only point estimates

Every other regression in nupyml returns coefficients. The `stats` models return coefficients with the numbers that you need to reason about them.

| Class | Model |
| :--- | :--- |
| `OLS` | Least squares. Standard errors from the closed form `sigma^2 (X'X)^-1`. `cov_type` selects the covariance: `"nonrobust"`, `"HC0"`, `"HC1"`, `"HC2"` or `"HC3"` |
| `WLS` | Weighted least squares |
| `GLM` | Generalised linear model fitted by IRLS. `family` is `"gaussian"`, `"binomial"`, `"poisson"` or `"gamma"` |
| `Logit`, `Probit`, `Poisson` | Discrete-choice models fitted by maximum likelihood |

`summary()` returns the coefficient table as a string, with the standard error, t statistic, p-value and 95 percent interval of each term. For `OLS` and `WLS` the header has R squared, adjusted R squared, AIC and BIC, and the model holds `rsquared_`, `rsquared_adj_`, `fvalue_` and `f_pvalue_`. The header of `GLM`, `Logit` and `Poisson` has the log-likelihood, AIC and deviance. The fitted model also holds `bse_`, `tvalues_`, `pvalues_`, `aic_` and `bic_`. `fvalue_` is the overall F test: are the slopes jointly zero. `conf_int(alpha)` returns the interval of each coefficient. `anova_lm(*models)` compares nested `OLS` models with an F test.

The HC0 to HC3 sandwich estimators keep the standard errors valid when the error variance is not constant. The default is `"nonrobust"`. Use `"HC3"` for a small sample.

### Diagnostics

The tests that tell whether the assumptions of a regression hold.

| Function | Checks for |
| :--- | :--- |
| `durbin_watson(resid)`, `ljung_box` | Autocorrelation in the residuals |
| `breusch_pagan(resid, X)`, `white_test` | Heteroskedasticity |
| `jarque_bera(x)` | Non-normal residuals |
| `adf_test`, `kpss_test` | Non-stationarity and stationarity. The two tests have opposite null hypotheses |
| `granger_causality` | Whether one series helps to predict another |

The tests compare these functions with closed-form values and with `scipy.stats`, not with statsmodels.

## inference: Bayesian and distribution-free uncertainty

### Sampling and approximate inference

| Group | Classes |
| :--- | :--- |
| MCMC | `MetropolisHastings`, `GibbsSampler`, `HamiltonianMC`, `NUTS` (self-tuning HMC), `SliceSampler` (no tuning), `NestedSampling` (Bayesian evidence) |
| Variational and particle | `MeanFieldVI` (ADVI style), `SVGD` (Stein variational gradient descent), `ExpectationPropagationClassifier` (moment matching for a probit posterior) |
| Simulation based | `SequentialMonteCarlo`, `ABC`, `GPLVM`, `EnsembleKalmanFilter`, `RaoBlackwellisedParticleFilter`, `MarkovSwitchingModel`, `BayesianPMF` |
| Sparse and neural Bayes | `RelevanceVectorMachine`, `BayesianNeuralNetwork` (MC dropout), `SparseVariationalGP`, `BayesianQuadrature`, `DeterminantalPointProcess` |
| Optimisation | `BayesianOptimization` over a `GaussianProcessRegressor` |

### Conformal prediction

Conformal prediction wraps any model and gives prediction intervals or label sets with a guaranteed coverage rate. The guarantee needs only exchangeability. It needs no model of the noise, and it survives a badly misspecified predictor. A model that reports intervals from a model of the noise, such as a Gaussian process, is only as calibrated as that model.

| Class | Gives |
| :--- | :--- |
| `ConformalRegressor`, `ConformalClassifier` | Split-conformal intervals and label sets |
| `MondrianConformalRegressor` | Group-conditional intervals that adapt width across regions |
| `ConformalizedQuantileRegression` | Intervals with adaptive width and exact finite-sample coverage, from a pair of quantile regressors |
| `VennAbersCalibrator` | Probabilities as an interval `[p0, p1]`. The width signals the certainty of the calibration |
| `AdaptiveConformalInference` | Online conformal inference that keeps the long-run miss rate on target when the stream drifts |
| `APS`, `RAPS` | Adaptive prediction sets for classification. See the forms below the table |
| `JackknifePlus` | Jackknife+ and CV+ without a held-out split |
| `EnbPI` | Intervals for time series. `update(X, y)` replaces the oldest residuals by those of new rows |
| `DeepEnsemble` | Epistemic uncertainty from an ensemble |

`APS` and `RAPS` have three forms. Each covers the target or more:

| Parameters | Coverage | Sets |
| :--- | :--- | :--- |
| default | A little above the target on easy data, with no upper bound | The most likely label is in each set |
| `allow_empty=True` | At most `1 / (n + 1)` above the target for `n` calibration rows, when no two scores are equal | The smallest sets. Some are empty |
| `randomized=False` | Often near 1 | The largest sets, never empty |

The first two forms use random numbers, so a second `predict_set` call can give another set for the same row. A model with the same seed gives the same sequence of sets. When the classifier gives probability 0 to the true label in more than `alpha` of the rows, each `APS` set holds every class. `RAPS` adds these labels by rank, so its sets can be smaller.

`ConformalRegressor(estimator, calibration_fraction=0.3)` holds out part of the data to calibrate. The call `predict_interval(X, coverage=0.9)` returns the lower and upper bounds. The guarantee is on the average over data sets. The coverage of one data set is close to the target but not equal to it.

The coverage needs enough calibration rows: at least `coverage / (1 - coverage)`, which is 9 rows for 90%, 19 for 95% and 99 for 99%. With fewer rows no finite interval has the promised coverage. `ConformalRegressor` and `ConformalizedQuantileRegression` then return `(-inf, inf)`, and `ConformalClassifier` returns the set of all classes. `MondrianConformalRegressor` applies this rule in each group, so a small or unknown group gets an infinite interval.

`JackknifePlus` calibrates on all rows. With `cv = n` it is the jackknife+, and with K folds it is CV+. For each training row, it takes the prediction of the model that did not see this row, and subtracts or adds the residual of the row. The bounds are the ranks `floor(alpha (n + 1))` and `ceil((1 - alpha)(n + 1))` of these values. The proven coverage is `1 - 2 alpha` for the jackknife+ and `1 - 2 alpha - sqrt(2 / n)` for CV+ with equal folds (Barber et al., 2021). In practice it is close to `1 - alpha`.

### Risk control

Risk control chooses a threshold so that an error rate stays at or below a limit `alpha`. The statement holds with probability `1 - delta` over the draw of the calibration data. Give each calibration item a loss in [0, 1] at each value of the parameter. The calibration items must be independent draws from the distribution of the later data.

| Function in `nupyml.calibration` | Gives |
| :--- | :--- |
| `rcps_threshold` | The smallest parameter that keeps the limit, for a loss that never rises with the parameter |
| `learn_then_test` | All the parameters that keep the limit, for a loss in any order |
| `risk_upper_bound` | An upper bound on the mean of a bounded loss |
| `risk_p_value` | A p-value for the statement that the risk is above `alpha` |

A wake word detector shows the use. The loss is 1 when the detector misses a wake word. The parameter is `1 - threshold`, so that a larger value misses less.

```python
import numpy as np
from nupyml.calibration import rcps_threshold, learn_then_test

scores = np.random.default_rng(0).beta(8, 2, size=2000)      # scores of true wake words
lambdas = np.linspace(0, 1, 101)
missed = (scores[:, None] < 1 - lambdas[None, :]).astype(float)

lam = rcps_threshold(missed, lambdas, alpha=0.05, delta=0.1, method="binomial")
print(round(1 - lam, 2), missed[:, lambdas == lam].mean())
certified = learn_then_test(missed, alpha=0.05, delta=0.1, method="binomial")
print(len(certified), round(1 - lambdas[certified[0]], 2))
# 0.54 0.036
# 54 0.53
```

Use `method="binomial"` for a loss that is 0 or 1. The default of `rcps_threshold`, `"wsr"`, is for other bounded losses. It reads the items in their order, so do not sort them by loss. The Bonferroni correction of `learn_then_test` becomes stricter as the grid becomes larger. `correction="fixed_sequence"` avoids most of that cost when you know which parameters are the most likely to pass. The limit is on the mean loss. It is not a limit for each group of speakers.

---
[← Contributing](07-contributing.md) · [Home](index.md) · [Sequence labelling →](09-sequence-labelling.md)
