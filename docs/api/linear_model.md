# nupyml.linear_model
<!-- agent-hint
covers: public classes and functions of nupyml.linear_model, with signatures
source: nupyml/linear_model/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ARDRegression` | class | `(max_iter=300, tol=0.001, alpha_1=1e-06, alpha_2=1e-06, lambda_1=1e-06, lambda_2=1e-06, threshold_lambda=10000.0, fit_intercept=True)` | Automatic relevance determination: a per-feature prior precision, so |
| `AROWClassifier` | class | `(r=1.0, fit_intercept=True, max_iter=10, shuffle=True, random_state=None)` | Adaptive regularisation of weights, diagonal form (Crammer et al., 2009). |
| `AnalyticIncrementalClassifier` | class | `(alpha=1.0, n_expanded=None, random_state=None)` | Ridge classifier that adds classes without a second pass over old data. |
| `BayesianRidge` | class | `(max_iter=300, tol=0.001, alpha_1=1e-06, alpha_2=1e-06, lambda_1=1e-06, lambda_2=1e-06, fit_intercept=True)` | Ridge with alpha/lambda learned by evidence maximization. |
| `ElasticNet` | class | `(alpha=1.0, l1_ratio=0.5, fit_intercept=True, max_iter=1000, tol=0.0001)` | Both penalties at once: ``alpha * (l1_ratio*\|\|w\|\|_1 + (1-l1_ratio)/2*\|\|w\|\|^2)``. |
| `ElasticNetCV` | class | `(l1_ratio=0.5, alphas=None, n_alphas=20, fit_intercept=True, cv=5, max_iter=1000, tol=0.0001)` |  |
| `GammaRegressor` | class | `(alpha=1.0, fit_intercept=True, max_iter=200, tol=1e-08)` |  |
| `HuberRegressor` | class | `(epsilon=1.35, alpha=0.0001, max_iter=200, tol=1e-06, fit_intercept=True)` | Huber loss with a jointly-fitted scale: quadratic near zero, linear in |
| `Lars` | class | `(n_nonzero_coefs=None, fit_intercept=True, lasso=False, eps=1e-12)` | Least Angle Regression: the whole path, one variable at a time. |
| `Lasso` | class | `(alpha=1.0, fit_intercept=True, max_iter=1000, tol=0.0001)` | L1-penalised least squares: ``\|\|y - Xw\|\|^2 + alpha*\|\|w\|\|_1``. |
| `LassoCV` | class | `(alphas=None, n_alphas=20, fit_intercept=True, cv=5, max_iter=1000, tol=0.0001)` |  |
| `LassoLars` | class | `(n_nonzero_coefs=None, fit_intercept=True, eps=1e-12)` | LARS tracing the exact lasso path (features may leave the active set). |
| `LinearRegression` | class | `(fit_intercept=True)` | Ordinary least squares: minimise ``\|\|y - Xw\|\|^2``. |
| `LinearSVR` | class | `(epsilon=0.0, C=1.0, max_iter=1000, tol=0.0001, learning_rate=0.01, random_state=None)` | Linear support vector regression: the epsilon-insensitive tube. |
| `LogisticRegression` | class | `(C=1.0, fit_intercept=True, max_iter=200, tol=1e-06, l1_ratio=0.0)` | Linear classification by maximum likelihood. A classifier, despite the name. |
| `LogisticRegressionCV` | class | `(Cs=10, cv=5, fit_intercept=True, max_iter=200, scoring=None)` |  |
| `MultiTaskElasticNet` | class | `(alpha=1.0, l1_ratio=0.5, max_iter=1000, tol=0.0001)` | MultiTaskLasso with an added ridge term -- shared support, softer selection. |
| `MultiTaskLasso` | class | `(alpha=1.0, max_iter=1000, tol=0.0001)` | Lasso across several targets that should share their support. |
| `NBSVMClassifier` | class | `(C=1.0, beta=0.25, alpha=1.0, binarize=True, fit_intercept=True, max_iter=1000, tol=1e-06)` | Linear SVM with naive Bayes features (Wang and Manning, 2012). |
| `OrthogonalMatchingPursuit` | class | `(n_nonzero_coefs=None, tol=None, fit_intercept=True)` | Greedy forward selection on the residual correlation. |
| `PassiveAggressiveClassifier` | class | `(C=1.0, variant='pa1', fit_intercept=True, max_iter=10, shuffle=True, random_state=None)` | Passive-aggressive online classifier (Crammer et al., 2006). |
| `PassiveAggressiveRegressor` | class | `(C=1.0, epsilon=0.1, variant='pa1', fit_intercept=True, max_iter=10, shuffle=True, random_state=None)` | Passive-aggressive online regression (Crammer et al., 2006). |
| `Perceptron` | class | `(max_iter=1000, eta0=1.0, shuffle=True, random_state=None, tol=None, n_iter_no_change=5)` | Correct the weights after each mistake, and only then. |
| `PoissonRegressor` | class | `(alpha=1.0, fit_intercept=True, max_iter=200, tol=1e-08)` |  |
| `QuantileRegressor` | class | `(quantile=0.5, alpha=1.0, fit_intercept=True)` | Pinball-loss regression, solved as a linear program. |
| `RANSACRegressor` | class | `(estimator=None, min_samples=None, residual_threshold=None, max_trials=100, stop_probability=0.99, random_state=None)` | Random sample consensus: fit on minimal subsets, keep the model with |
| `Ridge` | class | `(alpha=1.0, fit_intercept=True)` | Least squares with an L2 penalty: ``\|\|y - Xw\|\|^2 + alpha*\|\|w\|\|^2``. |
| `RidgeCV` | class | `(alphas=(0.1, 1.0, 10.0), fit_intercept=True, cv=5)` |  |
| `RidgeClassifier` | class | `(alpha=1.0, fit_intercept=True)` | Classification by regressing on +-1 targets, with an L2 penalty. |
| `SCWClassifier` | class | `(C=1.0, eta=0.9, variant='scw1', fit_intercept=True, max_iter=10, shuffle=True, random_state=None)` | Exact soft confidence-weighted learning, diagonal form (Wang et al., 2012). |
| `SGDClassifier` | class | `(loss='hinge', alpha=0.0001, max_iter=1000, tol=0.001, learning_rate='optimal', batch_size=32, random_state=None, penalty='l2', l1_ratio=0.15, eta0=0.01, power_t=0.25, n_iter_no_change=3)` | Linear classification by mini-batch stochastic gradient descent. |
| `SGDRegressor` | class | `(alpha=0.0001, max_iter=1000, tol=0.0001, learning_rate=0.01, batch_size=32, random_state=None, penalty='l2', l1_ratio=0.15, eta0=0.01, power_t=0.25, n_iter_no_change=3)` | Least squares by mini-batch stochastic gradient descent. |
| `TheilSenRegressor` | class | `(n_subsamples=None, max_subpopulation=1000, fit_intercept=True, max_iter=300, tol=0.001, random_state=None)` | Spatial median of least-squares fits over random subsets: breaks down |
| `TweedieRegressor` | class | `(power=0.0, alpha=1.0, link='auto', fit_intercept=True, max_iter=200, tol=1e-08)` |  |
| `WinnowClassifier` | class | `(alpha=2.0, threshold=None, max_iter=10, shuffle=True, random_state=None)` | Winnow: online learning with multiplicative updates (Littlestone, 1988). |

---
[← nupyml.kernel_approximation](kernel_approximation.md) · [Home](../index.md) · [nupyml.manifold →](manifold.md)
