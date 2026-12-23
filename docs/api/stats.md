# nupyml.stats
<!-- agent-hint
covers: public classes and functions of nupyml.stats, with signatures
source: nupyml/stats/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

8 classes and 9 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BettingConfidenceSequence` | class | `(alpha=0.05, c=0.5, grid=1000)` | Confidence interval for the mean of values in [0, 1], valid at every time. |
| `GLM` | class | `(family='gaussian', fit_intercept=True, max_iter=100, tol=1e-08)` | Generalized linear model by iteratively reweighted least squares (IRLS). |
| `Logit` | class | `(fit_intercept=True, max_iter=100, tol=1e-08)` | Logistic regression as a GLM -- with the inference OLS-style tools lack. |
| `OLS` | class | `(fit_intercept=True, cov_type='nonrobust')` | Ordinary least squares with full inference. |
| `Poisson` | class | `(fit_intercept=True, max_iter=100, tol=1e-08)` | Poisson regression for COUNT data. |
| `Probit` | class | `(fit_intercept=True, max_iter=100, tol=1e-08)` | Probit regression: binary choice through the NORMAL CDF instead of logistic. |
| `SPRT` | class | `(alpha=0.05, beta=0.05)` | Wald's sequential probability ratio test between two simple hypotheses. |
| `WLS` | class | `(fit_intercept=True, cov_type='nonrobust')` | Weighted least squares: give each observation its own reliability. |
| `adf_test` | function | `(x, max_lag=None)` | Augmented Dickey-Fuller test for a UNIT ROOT. Null: the series is NON-stationary. |
| `anova_lm` | function | `(*models)` | Compare nested OLS models by an F-test on their residual sums of squares. |
| `breusch_pagan` | function | `(resid, X)` | Test for heteroskedasticity. Null: the error variance is CONSTANT. |
| `durbin_watson` | function | `(resid)` | Test residuals for first-order autocorrelation. Returns the DW statistic. |
| `granger_causality` | function | `(y, x, max_lag=4)` | Does the past of ``x`` help predict ``y``? Null: x does NOT Granger-cause y. |
| `jarque_bera` | function | `(x)` | Test for normality via skewness and kurtosis. Null: the data is normal. |
| `kpss_test` | function | `(x, regression='c')` | KPSS test. Null: the series IS stationary (the reverse of ADF's null). |
| `ljung_box` | function | `(resid, lags=10)` | Test for autocorrelation up to ``lags`` jointly. Null: no autocorrelation. |
| `white_test` | function | `(resid, X)` | Heteroskedasticity test that also catches NONLINEAR variance patterns. |

---
[← nupyml.signal](signal.md) · [Home](../index.md) · [nupyml.streaming →](streaming.md)
