# nupyml.model_selection
<!-- agent-hint
covers: public classes and functions of nupyml.model_selection, with signatures
source: nupyml/model_selection/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

20 classes and 9 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BOHBSearchCV` | class | `(estimator, param_distributions, max_resource=1.0, eta=3, min_resource=30, gamma=0.25, cv=None, scoring=None, refit=True, random_state=None)` | BOHB = Hyperband's schedule + TPE's PROPOSALS (Falkner et al., 2018). |
| `GridSearchCV` | class | `(estimator, param_grid, cv=None, scoring=None, refit=True)` | Score every combination of ``param_grid``. |
| `GroupKFold` | class | `(n_splits=5)` | K-fold with non-overlapping groups, balanced by group size. |
| `HalvingGridSearchCV` | class | `(estimator, param_grid, factor=3, min_resources=None, cv=None, scoring=None, refit=True, random_state=None)` | Successive halving over a full grid, growing the sample budget. |
| `HyperbandSearchCV` | class | `(estimator, param_distributions, max_resource=1.0, eta=3, min_resource=30, cv=None, scoring=None, refit=True, random_state=None)` | Hyperband: hedge across DIFFERENT successive-halving aggressions. |
| `KFold` | class | `(n_splits=5, shuffle=False, random_state=None)` |  |
| `LeaveOneOut` | class | `()` |  |
| `LeavePOut` | class | `(p=2)` |  |
| `ParameterGrid` | class | `(param_grid)` |  |
| `ParameterSampler` | class | `(param_distributions, n_iter, random_state=None)` | Sample parameter dicts. Values may be lists or scipy frozen dists. |
| `PredefinedSplit` | class | `(test_fold)` |  |
| `RandomizedSearchCV` | class | `(estimator, param_distributions, n_iter=10, cv=None, scoring=None, refit=True, random_state=None)` |  |
| `RepeatedKFold` | class | `(n_splits=5, n_repeats=10, random_state=None)` |  |
| `RepeatedStratifiedKFold` | class | `(n_splits=5, n_repeats=10, random_state=None)` |  |
| `ShuffleSplit` | class | `(n_splits=10, test_size=0.1, train_size=None, random_state=None)` |  |
| `StratifiedGroupKFold` | class | `(n_splits=5)` | Greedy stratified assignment of whole groups to folds. |
| `StratifiedKFold` | class | `(n_splits=5, shuffle=False, random_state=None)` |  |
| `StratifiedShuffleSplit` | class | `(n_splits=10, test_size=0.1, train_size=None, random_state=None)` |  |
| `TPESearchCV` | class | `(estimator, param_distributions, n_iter=30, n_startup=10, gamma=0.25, n_candidates=24, cv=None, scoring=None, refit=True, random_state=None)` | Tree-structured Parzen Estimator: MODEL the good region, sample toward it. |
| `TimeSeriesSplit` | class | `(n_splits=5, max_train_size=None, test_size=None, gap=0)` |  |
| `check_scoring` | function | `(scoring)` | None -> None (estimator.score), str -> scorer, callable -> itself. |
| `cross_val_predict` | function | `(estimator, X, y=None, cv=None)` |  |
| `cross_val_score` | function | `(estimator, X, y=None, cv=None, scoring=None)` |  |
| `get_scorer` | function | `(name)` |  |
| `get_scorer_names` | function | `()` |  |
| `learning_curve` | function | `(estimator, X, y, train_sizes=array([0.1  , 0.325, 0.55 , 0.775, 1.   ]), cv=None, scoring=None, random_state=None, shuffle=False)` | Scores on the first ``train_sizes`` rows of each training fold. |
| `permutation_importance` | function | `(estimator, X, y, n_repeats=5, scoring=None, random_state=None)` |  |
| `train_test_split` | function | `(*arrays, test_size=0.25, train_size=None, random_state=None, shuffle=True, stratify=None)` |  |
| `validation_curve` | function | `(estimator, X, y, param_name, param_range, cv=None, scoring=None)` |  |

---
[← nupyml.mixture](mixture.md) · [Home](../index.md) · [nupyml.multiclass →](multiclass.md)
