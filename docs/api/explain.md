# nupyml.explain
<!-- agent-hint
covers: public classes and functions of nupyml.explain, with signatures
source: nupyml/explain/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 9 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `Anchors` | class | `(model, threshold=0.95, n_samples=500, random_state=None)` | Find a high-precision IF-THEN rule that ANCHORS a prediction. |
| `ExplainableBoostingClassifier` | class | `(n_bins=32, n_rounds=200, learning_rate=0.1, random_state=None)` | EBM for binary classification (logistic loss; shapes are in log-odds). |
| `ExplainableBoostingRegressor` | class | `(n_bins=32, n_rounds=200, learning_rate=0.1, random_state=None)` | EBM for regression (squared-error, so the gradient is the residual). |
| `KernelSHAP` | class | `(n_samples=200, random_state=None)` | Shapley-value attributions: the UNIQUE fair credit assignment. |
| `LIME` | class | `(n_samples=1000, kernel_width=0.75, random_state=None)` | Local Interpretable Model-agnostic Explanations. |
| `TreeSHAP` | class | `(tree_model)` | Exact Shapley feature attributions for a single nupyml decision tree. |
| `accumulated_local_effects` | function | `(model, X, feature, n_bins=20)` | ALE: the unbiased replacement for a partial-dependence plot. |
| `counterfactual` | function | `(model, x, X_background, desired_class=None, n_iter=2000, random_state=None)` | Find the NEAREST input that flips the prediction -- an actionable "what-if". |
| `h_statistic` | function | `(model, X, feature_a, feature_b, grid_resolution=10)` | Friedman's H-statistic: how much of the (a, b) effect is INTERACTION. |
| `ice` | function | `(estimator, X, feature, grid=None, n_points=50, predict_method='predict')` | Individual Conditional Expectation: one PDP curve PER row, not averaged. |
| `integrated_gradients` | function | `(grad_fn, x, baseline=None, n_steps=50)` | Attribution for a differentiable model, by integrating along a path. |
| `knn_shapley` | function | `(X_train, y_train, X_test, y_test, n_neighbors=5)` | Exact Shapley value of each training row for a k-nearest-neighbour model. |
| `partial_dependence` | function | `(estimator, X, feature, grid=None, n_points=50, predict_method='predict')` | How the average prediction moves as one feature sweeps its range. |
| `permutation_importance` | function | `(estimator, X, y, scoring=None, n_repeats=5, random_state=None)` | Global importance by breaking one feature at a time. |
| `surrogate_tree` | function | `(model, X, max_depth=3, task='classification', random_state=None)` | Fit an interpretable decision tree to the black box's OWN predictions. |

---
[← nupyml.evolutionary](evolutionary.md) · [Home](../index.md) · [nupyml.export →](export.md)
