# Statistics & Nonparametric

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.stats` — tested in `test/test_stats_inference.py`

- `OLS` — Ordinary least squares with full inference.
- `WLS` — Weighted least squares: give each observation its own reliability.
- `GLM` — Generalized linear model by iteratively reweighted least squares (IRLS).
- `Logit` — Logistic regression as a GLM -- with the inference OLS-style tools lack.
- `Probit` — Probit regression: binary choice through the NORMAL CDF instead of logistic.
- `Poisson` — Poisson regression for COUNT data.
- `anova_lm` — Compare nested OLS models by an F-test on their residual sums of squares.
- `durbin_watson` — Test residuals for first-order autocorrelation. Returns the DW statistic.
- `ljung_box` — Test for autocorrelation up to ``lags`` jointly. Null: no autocorrelation.
- `breusch_pagan` — Test for heteroskedasticity. Null: the error variance is CONSTANT.
- `white_test` — Heteroskedasticity test that also catches NONLINEAR variance patterns.
- `jarque_bera` — Test for normality via skewness and kurtosis. Null: the data is normal.
- `adf_test` — Augmented Dickey-Fuller test for a UNIT ROOT. Null: the series is NON-stationary.
- `kpss_test` — KPSS test. Null: the series IS stationary (the reverse of ADF's null).
- `granger_causality` — Does the past of ``x`` help predict ``y``? Null: x does NOT Granger-cause y.

## `nupyml.nonparametric` — tested in `test/test_nonparametric.py`

- `LOESS` — Locally estimated scatterplot smoothing, with robustness iterations.
- `NadarayaWatson` — Weighted average of nearby targets. The simplest possible smoother.
- `LocalLinearRegression` — A weighted least-squares LINE fitted afresh at every query point.
- `GAM` — Additive model fitted by backfitting.
- `GAMClassifier` — A GAM for binary classification, by backfitting on the logit scale.
- `SplineTransformer` — Expand each feature into a spline basis.
- `natural_cubic_basis` — Natural cubic spline basis: piecewise cubics, joined smoothly, LINEAR at
- `MARS` — Multivariate adaptive regression splines.
- `RuleFit` — Rule ensemble + lasso: a forest's accuracy, a short list as the reason.
- `Rule` — A conjunction of thresholds read from one path down a tree.
- `KernelRidge` — Ridge regression in a kernel-induced feature space.
- `TotalLeastSquares` — Errors in the predictors too, not only the target.
- `LTSRegressor` — Least Trimmed Squares: fit the majority, ignore the worst residuals.
- `NonlinearLeastSquares` — Fit an arbitrary parametric model ``f(x, params)`` by Levenberg-Marquardt.
- `RVMRegressor` — Relevance vector machine: an SVM's sparsity, plus real probabilities.
- `BARTRegressor` — Bayesian Additive Regression Trees: a sum of trees, kept deliberately weak.
- `ConditionalKDE` — Nadaraya-Watson kernel estimate of the conditional density ``p(y | x)``.

## `nupyml.semi_supervised` — tested in `test/test_semisup_extra.py`

- `LabelPropagation` — Hard clamping on labeled points, row-normalized transition matrix.
- `LabelSpreading` — Soft clamping with the symmetric normalized Laplacian.
- `SelfTrainingClassifier` — Iteratively pseudo-label the most confident unlabeled points.
- `CoTraining` — Two classifiers on two feature VIEWS teach each other (Blum & Mitchell, 1998).
- `TriTraining` — Three classifiers; two agreeing teach the third (Zhou & Li, 2005).
- `PUClassifier` — Positive-Unlabeled learning by the Elkan-Noto method (2008).
- `fit` — see `semi_supervised.fit` docstring for parameters and behaviour.
- `predict_proba` — see `semi_supervised.predict_proba` docstring for parameters and behaviour.
- `predict` — see `semi_supervised.predict` docstring for parameters and behaviour.

_Total public names on this page: 41._
