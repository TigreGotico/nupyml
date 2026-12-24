# nupyml.stats
<!-- agent-hint
covers: public classes and functions of nupyml.stats, with signatures
source: nupyml/stats/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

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
| `anderson_darling` | function | `(x)` | Anderson-Darling test that the data come from a normal law. |
| `anova_lm` | function | `(*models)` | Compare nested OLS models by an F-test on their residual sums of squares. |
| `approximate_randomisation_test` | function | `(y_true, pred_a, pred_b, metric, n_resamples=9999, alternative='two-sided', random_state=None)` | Approximate randomisation test for any metric of two systems. |
| `bartlett` | function | `(*groups)` | Bartlett's test for equal variances of normal samples. |
| `benjamini_hochberg` | function | `(p_values)` | Benjamini-Hochberg adjustment: control of the false discovery rate. |
| `benjamini_yekutieli` | function | `(p_values)` | Benjamini-Yekutieli adjustment: false discovery rate, any dependence. |
| `bonferroni` | function | `(p_values)` | Bonferroni adjustment: multiply each p-value by the number of tests. |
| `breusch_pagan` | function | `(resid, X)` | Test for heteroskedasticity. Null: the error variance is CONSTANT. |
| `cochran_q` | function | `(data, method='auto')` | Cochran's Q test that k binary treatments have the same success rate. |
| `delong_test` | function | `(y_true, score_a, score_b)` | DeLong's test that two ROC areas, measured on the same items, are equal. |
| `durbin_watson` | function | `(resid)` | Test residuals for first-order autocorrelation. Returns the DW statistic. |
| `fisher_exact` | function | `(table, alternative='two-sided')` | Fisher's exact test of independence in a 2x2 table of counts. |
| `five_by_two_cv` | function | `(estimator_a, estimator_b, X, y, scoring=None, random_state=None)` | Dietterich's 5x2cv paired t test of two learning algorithms. |
| `friedman` | function | `(data, method='auto')` | Friedman test that the treatments of a block design do not differ. |
| `granger_causality` | function | `(y, x, max_lag=4)` | Does the past of ``x`` help predict ``y``? Null: x does NOT Granger-cause y. |
| `hochberg` | function | `(p_values)` | Hochberg's step-up adjustment of p-values. |
| `holm` | function | `(p_values)` | Holm's step-down adjustment of p-values. |
| `jarque_bera` | function | `(x)` | Test for normality via skewness and kurtosis. Null: the data is normal. |
| `kpss_test` | function | `(x, regression='c')` | KPSS test. Null: the series IS stationary (the reverse of ADF's null). |
| `kruskal_wallis` | function | `(*groups, method='auto')` | Kruskal-Wallis H test that several independent samples have the same law. |
| `levene` | function | `(*groups, center='mean')` | Levene's test for equal variances, and the Brown-Forsythe form of it. |
| `lilliefors` | function | `(x, n_resamples=9999, random_state=None)` | Lilliefors test that the data come from a normal law. |
| `ljung_box` | function | `(resid, lags=10)` | Test for autocorrelation up to ``lags`` jointly. Null: no autocorrelation. |
| `mann_whitney_u` | function | `(x, y, alternative='two-sided', method='auto', correction=True)` | Mann-Whitney U test that two independent samples have the same law. |
| `mcnemar` | function | `(y_true, pred_a, pred_b, method='exact')` | McNemar's test that two classifiers have the same error rate. |
| `nemenyi` | function | `(data)` | Nemenyi comparison of all pairs of treatments after a Friedman test. |
| `paired_bootstrap_interval` | function | `(y_true, pred_a, pred_b, metric, confidence=0.95, n_resamples=2000, random_state=None)` | Percentile bootstrap interval for the metric of A minus the metric of B. |
| `white_test` | function | `(resid, X)` | Heteroskedasticity test that also catches NONLINEAR variance patterns. |
| `wilcoxon` | function | `(x, y=None, alternative='two-sided', method='auto', correction=False)` | Wilcoxon signed-rank test that paired differences are centred on zero. |

---
[← nupyml.signal](signal.md) · [Home](../index.md) · [nupyml.streaming →](streaming.md)
