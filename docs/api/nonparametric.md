# nupyml.nonparametric
<!-- agent-hint
covers: public classes and functions of nupyml.nonparametric, with signatures
source: nupyml/nonparametric/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

16 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BARTRegressor` | class | `(n_trees=50, n_draws=200, burn_in=100, max_depth=3, leaf_shrink=2.0, random_state=None)` | Bayesian Additive Regression Trees: a sum of trees, kept deliberately weak. |
| `ConditionalKDE` | class | `(bandwidth_x=1.0, bandwidth_y=0.5)` | Nadaraya-Watson kernel estimate of the conditional density ``p(y \| x)``. |
| `GAM` | class | `(n_knots=8, lam=1.0, max_iter=50, tol=1e-05)` | Additive model fitted by backfitting. |
| `GAMClassifier` | class | `(n_knots=8, lam=1.0, max_iter=25, tol=1e-05)` | A GAM for binary classification, by backfitting on the logit scale. |
| `KernelRidge` | class | `(alpha=1.0, kernel='rbf', gamma=1.0, degree=3, coef0=1.0)` | Ridge regression in a kernel-induced feature space. |
| `LOESS` | class | `(frac=0.3, degree=1, n_iter=3, kernel='tricube', ridge=1e-08)` | Locally estimated scatterplot smoothing, with robustness iterations. |
| `LTSRegressor` | class | `(h=None, n_starts=50, max_c_steps=20, random_state=None)` | Least Trimmed Squares: fit the majority, ignore the worst residuals. |
| `LocalLinearRegression` | class | `(bandwidth=0.5, kernel='tricube', ridge=1e-08)` | A weighted least-squares LINE fitted afresh at every query point. |
| `MARS` | class | `(max_terms=21, max_degree=2, penalty=3.0, min_samples_split=10)` | Multivariate adaptive regression splines. |
| `NadarayaWatson` | class | `(bandwidth=0.5, kernel='gaussian')` | Weighted average of nearby targets. The simplest possible smoother. |
| `NonlinearLeastSquares` | class | `(model, p0, loss='linear', max_nfev=1000)` | Fit an arbitrary parametric model ``f(x, params)`` by Levenberg-Marquardt. |
| `RVMRegressor` | class | `(kernel='rbf', gamma=1.0, max_iter=300, tol=0.001, alpha_threshold=10000.0)` | Relevance vector machine: an SVM's sparsity, plus real probabilities. |
| `Rule` | class | `(conditions)` | A conjunction of thresholds read from one path down a tree. |
| `RuleFit` | class | `(n_estimators=100, max_depth=3, alpha=0.1, include_linear=True, max_rules=2000, random_state=None)` | Rule ensemble + lasso: a forest's accuracy, a short list as the reason. |
| `SplineTransformer` | class | `(n_knots=5, knots='quantile', include_bias=False)` | Expand each feature into a spline basis. |
| `TotalLeastSquares` | class | `()` | Errors in the predictors too, not only the target. |
| `natural_cubic_basis` | function | `(x, knots)` | Natural cubic spline basis: piecewise cubics, joined smoothly, LINEAR at |

---
[← nupyml.nn](nn.md) · [Home](../index.md) · [nupyml.optimal_transport →](optimal_transport.md)
