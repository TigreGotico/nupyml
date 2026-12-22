# Estimators
<!-- agent-hint
covers: the estimator contract (fit, predict, get_params, clone), pipelines, cross-validation, grid search, metrics and check_estimator
source: nupyml/base.py, nupyml/utils/estimator_checks.py, nupyml/pipeline/, nupyml/model_selection/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 03-neural-networks.md
-->

Every classic model in nupyml is an estimator. One contract lets a `Pipeline` hold any transformer, a `GridSearchCV` tune any model and `clone` copy any estimator.

## Example

```python
from nupyml.base import clone
from nupyml.datasets import load_iris
from nupyml.linear_model import LogisticRegression
from nupyml.metrics import accuracy_score, f1_score
from nupyml.model_selection import GridSearchCV, cross_val_score
from nupyml.pipeline import make_pipeline
from nupyml.preprocessing import StandardScaler
from nupyml.utils.estimator_checks import check_estimator

X, y = load_iris(return_X_y=True)
model = LogisticRegression(C=1.0, max_iter=200)
print(model.get_params())
copy = clone(model).set_params(C=10.0)
print(copy.C, model.C)
print(hasattr(model, "coef_"), hasattr(model.fit(X, y), "coef_"))
print(model.coef_.shape)

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
print(cross_val_score(pipe, X, y, cv=5).round(3))
grid = GridSearchCV(pipe, {"logisticregression__C": [0.1, 1.0, 10.0]}, cv=5).fit(X, y)
print(grid.best_params_, round(grid.best_score_, 3))
pred = pipe.fit(X, y).predict(X)
print(round(accuracy_score(y, pred), 3), round(f1_score(y, pred, average="macro"), 3))
print(len(check_estimator(LogisticRegression())))
# {'C': 1.0, 'fit_intercept': True, 'max_iter': 200, 'tol': 1e-06}
# 10.0 1.0
# False True
# (3, 4)
# [0.967 0.967 0.967 0.933 0.933]
# {'logisticregression__C': 10.0} 0.96
# 0.973 0.973
# 13
```

## The contract

- `fit` and `predict`, or `fit` and `transform`, as the estimator needs. `fit` returns `self`, so `Model().fit(X, y).predict(X)` chains.
- `__init__` only stores its arguments, unchanged. It does no validation, coercion or computation. `clone` rebuilds an estimator from `get_params`, so anything that `__init__` alters is altered again on every clone.
- Learning happens in `fit` only.
- Learned attributes end in an underscore, such as `coef_` and `labels_`. `check_is_fitted` uses the underscore to tell a fitted estimator from a fresh one.
- `get_params`, `set_params` and `clone` round-trip. Nested parameters use the double underscore: `logisticregression__C`.

The mixins give default behaviour. `ClassifierMixin` and `RegressorMixin` give `score`. `TransformerMixin` gives `fit_transform`. `ClusterMixin` gives `fit_predict`. `DensityMixin` marks density estimators.

Tags tell `check_estimator` which data an estimator accepts. `nupyml.base.DEFAULT_TAGS` holds the default of each tag. A class sets the tags that are different in a dict `_estimator_tags`, as a class attribute, or as a property when a tag depends on a parameter. `nupyml.base.get_tags(estimator)` returns all the tags.

| Tag | When it is `True` |
| :--- | :--- |
| `binary_only` | The classifier accepts two classes only |
| `requires_positive_X` | Each feature value must be zero or more |
| `requires_positive_y` | No target value can be negative. Some models also refuse zero |
| `non_deterministic` | Two fits with the same seed can give different results |

## Sparse input

The linear models (`nupyml.linear_model`) and the naive Bayes models (`nupyml.naive_bayes`) accept a `scipy.sparse` matrix or array in `fit`, `partial_fit` and each prediction method. The results are equal to the results on the dense copy to 1e-10. `tests/test_sparse_input.py` checks this for each class, and `benchmarks/sparse_input_report.py` writes the differences to `benchmarks/results/sparse_input.json`.

```python
from scipy import sparse
from nupyml.naive_bayes import MultinomialNB

X = sparse.csr_array([[2, 0, 1], [0, 3, 0], [1, 0, 0], [0, 1, 2]])
y = [0, 1, 0, 1]
print(MultinomialNB().fit(X, y).predict(X))
# [0 1 0 1]
```

| Fit | Sparse `X` |
| :--- | :--- |
| `LogisticRegression`, `LogisticRegressionCV`, `SGDClassifier`, `SGDRegressor`, `MultinomialNB`, `ComplementNB`, `BernoulliNB` | Stays sparse. The fit uses only products with `X`. Use these models for wide text features. |
| The other linear models, `GaussianNB`, `CategoricalNB` | Becomes a dense copy. The solver needs dense columns: least squares, coordinate descent, LARS or a linear program. |

A prediction of a linear model is a product with `X`, so `X` stays sparse. `BayesianRidge`, `RANSACRegressor`, `GaussianNB` and `CategoricalNB` make a dense copy to predict. `BernoulliNB` makes a dense copy when `binarize` is below 0, because each zero then becomes 1. A sparse `X` that contains NaN or infinity raises the same `ValueError` as a dense `X`.

The splitters of `nupyml.model_selection` accept CSR input. The folds are equal to the folds of the dense copy. A 1-D sparse array raises the same `ValueError` as a 1-D dense array.

`train_test_split`, `cross_val_score` and `cross_val_predict` accept each `scipy.sparse` format and give CSR parts. Each `permutation_importance`, in `nupyml.model_selection` and in `nupyml.explain`, takes a dense array only. It raises a `TypeError` for sparse input.

The sequence taggers accept sparse sentences too. Refer to [Sequence labelling](09-sequence-labelling.md).

## Several target columns

These linear regressors accept `y` of shape `(n_samples, n_targets)`: `LinearRegression`, `Ridge`, `RidgeCV`, `Lasso`, `ElasticNet`, `Lars`, `LassoLars`, `OrthogonalMatchingPursuit` and `RANSACRegressor`. `coef_` then has the shape `(n_targets, n_features)`, and `predict` gives `(n_samples, n_targets)`. A `y` of one column gives the same 1-D result as a 1-D `y`. `RidgeCV` selects one `alpha` for all targets.

`MultiTaskLasso` and `MultiTaskElasticNet` select one set of features for all targets. The other linear regressors accept one target only.

## A target with one class

A classifier that finds a boundary by optimisation needs two classes. `LogisticRegression`, `LogisticRegressionCV`, `SGDClassifier`, `Perceptron`, `ExpectationPropagationClassifier`, `OrdinalLogistic` and `nupyml.explain.ExplainableBoostingClassifier` raise a `ValueError` in `fit` for a `y` with one class. `RidgeClassifier`, the naive Bayes models and the tree and neighbour classifiers give that class for each row. `OneVsRestClassifier` also gives that class. Other meta-estimators raise the error of the classifier that they fit.

## Check your own estimator

`check_estimator` runs the contract against any estimator. It returns the names of the checks that ran and raises `AssertionError` at the first violation.

`nupyml.registry.all_estimators()` lists each public estimator class as `(name, class)`. `tests/test_registry.py` runs `check_estimator` over that list. `tests/conformance_xfail.json` names each class that fails and the first check that it fails. A class that is in the file has a contract defect, or the check cannot test it. There are two causes of the second kind:

- The class takes input that is not a table of numbers, such as text, graphs or sequences, and the check has no data for it.
- The signature of `fit` is `fit(X, y=None)`. The check then calls `fit(X)` with no `y` and treats the estimator as unsupervised. The search classes and `SelectFromModel` need a `y` and fail for this reason.

`benchmarks/conformance_report.py` rebuilds the file.

`nupyml.registry.public_classes()` lists each public class. A class is public when no part of its module path and no part of its name starts with an underscore. A class is also public when a public package holds it under a public name. PEP 8 gives the underscore rule. That each other name is public is the rule of this project. `benchmarks/registry_count.py` counts the public classes with these rules and without `__all__`, and writes the two counts to `benchmarks/results/registry_count.json`. `tests/test_registry_contract.py` fails when the counts are different.

| Check | Rule |
| :--- | :--- |
| `check_get_params_returns_init_args` | `get_params` exposes exactly the constructor arguments |
| `check_init_does_not_modify_params` | `__init__` stores parameters unchanged |
| `check_set_params_roundtrip` | `set_params` and `get_params` agree |
| `check_clone_is_independent` | A clone shares no state with the original |
| `check_repr_does_not_raise` | `repr` works |
| `check_fit_returns_self` | `fit` returns `self` |
| `check_fitted_attributes_have_trailing_underscore` | Learned attributes end in an underscore |
| `check_predict_before_fit_raises` | An unfitted estimator raises |
| `check_predict_shape_and_dtype` | `predict` has the right shape and dtype |
| `check_predict_proba_is_a_distribution` | Probabilities sum to 1 |
| `check_transform_shape` | `transform` has the right shape |
| `check_fit_is_deterministic` | Two fits with the same seed agree |
| `check_refit_overwrites` | A second `fit` does not blend with the first |

## Pipelines

`Pipeline` and `make_pipeline` chain transformers and one final estimator. `FeatureUnion` joins feature sets side by side. `ColumnTransformer` applies different transformers to different columns. Pass the whole pipeline to `cross_val_score`. Each step is then refitted inside each fold, so the test fold never leaks into scaling or selection. See [Evaluation and tuning](tutorials/evaluation-and-tuning.md).

A step with the value `"passthrough"` or `None` does nothing. The data goes to the next step unchanged.

## Cross-validation, search and metrics

| Task | Use |
| :--- | :--- |
| Hold out a test set | `train_test_split` |
| Score with folds | `cross_val_score`, `cross_val_predict` with `KFold`, `StratifiedKFold`, `GroupKFold` or `TimeSeriesSplit` |
| Tune parameters | `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HyperbandSearchCV`, `BOHBSearchCV`, `TPESearchCV` |
| Diagnose fit | `learning_curve`, `validation_curve`, `permutation_importance` |
| Judge predictions | `nupyml.metrics`: 41 functions for classification, regression, ranking and clustering |

`scoring` takes a string such as `"roc_auc"`. `get_scorer_names()` lists the strings.

Each search class, `evolutionary.GASearchCV` included, has one base class. After `fit`, each search has `cv_results_`, `best_params_` and `best_score_`. With `refit=True`, it also has `best_estimator_`, and `predict`, `predict_proba` and `score` use it. With `refit=False`, these three methods raise `RuntimeError`.

A search never selects a candidate with a score of `nan`. It raises `ValueError` if no candidate has a score. `GASearchCV` gives a candidate whose fit fails a score of `nan`. In the other six searches, the error of that candidate stops `fit`.

## Reference

| Capability | Where it is available |
| :--- | :--- |
| `sample_weight` in `fit` | Examples: eight linear models, the decision trees, forests, extra-trees, bagging, `GradientBoostingRegressor`, `HistGradientBoosting*`, naive Bayes, `SVC`, `NuSVC`, `SVR`, `KMeans` |
| `partial_fit` | Examples: `SGDClassifier`, `SGDRegressor`, four naive Bayes classes, `StandardScaler`, `MinMaxScaler`, `MiniBatchKMeans`, `IncrementalPCA`, `MondrianForest` |
| `warm_start` | Forests, extra-trees, `GradientBoostingRegressor`, `MLPClassifier`, `MLPRegressor` |

Persistence: the classic estimators have no save and load methods. `nn.Module` has `save` and `load`. See [Neural networks](03-neural-networks.md).

---
[← Install and first model](01-install.md) · [Home](index.md) · [Neural networks →](03-neural-networks.md)
