# Model Selection & Metrics

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.model_selection` — tested in `test/test_scale_search.py`

- `train_test_split` — see `model_selection.train_test_split` docstring for parameters and behaviour.
- `KFold` — see `model_selection.KFold` docstring for parameters and behaviour.
- `StratifiedKFold` — see `model_selection.StratifiedKFold` docstring for parameters and behaviour.
- `LeaveOneOut` — see `model_selection.LeaveOneOut` docstring for parameters and behaviour.
- `cross_val_score` — see `model_selection.cross_val_score` docstring for parameters and behaviour.
- `cross_val_predict` — see `model_selection.cross_val_predict` docstring for parameters and behaviour.
- `ParameterGrid` — see `model_selection.ParameterGrid` docstring for parameters and behaviour.
- `GridSearchCV` — see `model_selection.GridSearchCV` docstring for parameters and behaviour.
- `HyperbandSearchCV` — Hyperband: hedge across DIFFERENT successive-halving aggressions.
- `TPESearchCV` — Tree-structured Parzen Estimator: MODEL the good region, sample toward it.
- `BOHBSearchCV` — BOHB = Hyperband's schedule + TPE's PROPOSALS (Falkner et al., 2018).
- `GroupKFold` — K-fold with non-overlapping groups, balanced by group size.
- `StratifiedGroupKFold` — Greedy stratified assignment of whole groups to folds.
- `TimeSeriesSplit` — see `model_selection.TimeSeriesSplit` docstring for parameters and behaviour.
- `ShuffleSplit` — see `model_selection.ShuffleSplit` docstring for parameters and behaviour.
- `StratifiedShuffleSplit` — see `model_selection.StratifiedShuffleSplit` docstring for parameters and behaviour.
- `RepeatedKFold` — see `model_selection.RepeatedKFold` docstring for parameters and behaviour.
- `RepeatedStratifiedKFold` — see `model_selection.RepeatedStratifiedKFold` docstring for parameters and behaviour.
- `LeavePOut` — see `model_selection.LeavePOut` docstring for parameters and behaviour.
- `PredefinedSplit` — see `model_selection.PredefinedSplit` docstring for parameters and behaviour.
- `ParameterSampler` — Sample parameter dicts; values may be lists or scipy frozen dists.
- `RandomizedSearchCV` — see `model_selection.RandomizedSearchCV` docstring for parameters and behaviour.
- `HalvingGridSearchCV` — Successive halving over a full grid, growing the sample budget.
- `learning_curve` — see `model_selection.learning_curve` docstring for parameters and behaviour.
- `validation_curve` — see `model_selection.validation_curve` docstring for parameters and behaviour.
- `permutation_importance` — see `model_selection.permutation_importance` docstring for parameters and behaviour.
- `get_scorer` — see `model_selection.get_scorer` docstring for parameters and behaviour.
- `get_scorer_names` — see `model_selection.get_scorer_names` docstring for parameters and behaviour.
- `check_scoring` — None -> None (estimator.score); str -> scorer; callable -> itself.
- `split` — see `model_selection.split` docstring for parameters and behaviour.
- `get_n_splits` — see `model_selection.get_n_splits` docstring for parameters and behaviour.
- `get_params` — see `model_selection.get_params` docstring for parameters and behaviour.
- `set_params` — see `model_selection.set_params` docstring for parameters and behaviour.
- `fit` — see `model_selection.fit` docstring for parameters and behaviour.
- `predict` — see `model_selection.predict` docstring for parameters and behaviour.
- `predict_proba` — see `model_selection.predict_proba` docstring for parameters and behaviour.
- `score` — see `model_selection.score` docstring for parameters and behaviour.

## `nupyml.metrics` — tested in `test/test_ms_metrics_extra.py`

- `accuracy_score` — see `metrics.accuracy_score` docstring for parameters and behaviour.
- `confusion_matrix` — see `metrics.confusion_matrix` docstring for parameters and behaviour.
- `precision_score` — see `metrics.precision_score` docstring for parameters and behaviour.
- `recall_score` — see `metrics.recall_score` docstring for parameters and behaviour.
- `f1_score` — see `metrics.f1_score` docstring for parameters and behaviour.
- `log_loss` — see `metrics.log_loss` docstring for parameters and behaviour.
- `roc_curve` — True-positive rate against false-positive rate, at every threshold.
- `roc_auc_score` — see `metrics.roc_auc_score` docstring for parameters and behaviour.
- `classification_report` — see `metrics.classification_report` docstring for parameters and behaviour.
- `mean_squared_error` — see `metrics.mean_squared_error` docstring for parameters and behaviour.
- `root_mean_squared_error` — see `metrics.root_mean_squared_error` docstring for parameters and behaviour.
- `mean_absolute_error` — see `metrics.mean_absolute_error` docstring for parameters and behaviour.
- `r2_score` — Coefficient of determination: 1 - (residual SS) / (total SS).
- `silhouette_score` — How well each point sits in its cluster, with no ground truth needed.
- `adjusted_rand_score` — see `metrics.adjusted_rand_score` docstring for parameters and behaviour.
- `balanced_accuracy_score` — see `metrics.balanced_accuracy_score` docstring for parameters and behaviour.
- `matthews_corrcoef` — Correlation between predictions and truth, in [-1, +1].
- `cohen_kappa_score` — see `metrics.cohen_kappa_score` docstring for parameters and behaviour.
- `brier_score_loss` — Mean squared error of predicted probabilities. LOWER is better.
- `hinge_loss` — see `metrics.hinge_loss` docstring for parameters and behaviour.
- `precision_recall_curve` — see `metrics.precision_recall_curve` docstring for parameters and behaviour.
- `average_precision_score` — Area under the precision-recall curve. The right AUC under imbalance.
- `calibration_curve` — Are the predicted probabilities honest?
- `top_k_accuracy_score` — see `metrics.top_k_accuracy_score` docstring for parameters and behaviour.
- `median_absolute_error` — see `metrics.median_absolute_error` docstring for parameters and behaviour.
- `explained_variance_score` — see `metrics.explained_variance_score` docstring for parameters and behaviour.
- `mean_absolute_percentage_error` — see `metrics.mean_absolute_percentage_error` docstring for parameters and behaviour.
- `max_error` — see `metrics.max_error` docstring for parameters and behaviour.
- `mean_poisson_deviance` — see `metrics.mean_poisson_deviance` docstring for parameters and behaviour.
- `mean_gamma_deviance` — see `metrics.mean_gamma_deviance` docstring for parameters and behaviour.
- `mean_pinball_loss` — see `metrics.mean_pinball_loss` docstring for parameters and behaviour.
- `dcg_score` — see `metrics.dcg_score` docstring for parameters and behaviour.
- `ndcg_score` — see `metrics.ndcg_score` docstring for parameters and behaviour.
- `mutual_info_score` — see `metrics.mutual_info_score` docstring for parameters and behaviour.
- `normalized_mutual_info_score` — Shared information between two labellings, scaled to [0, 1].
- `homogeneity_score` — see `metrics.homogeneity_score` docstring for parameters and behaviour.
- `completeness_score` — see `metrics.completeness_score` docstring for parameters and behaviour.
- `v_measure_score` — see `metrics.v_measure_score` docstring for parameters and behaviour.
- `fowlkes_mallows_score` — see `metrics.fowlkes_mallows_score` docstring for parameters and behaviour.
- `calinski_harabasz_score` — see `metrics.calinski_harabasz_score` docstring for parameters and behaviour.
- `davies_bouldin_score` — see `metrics.davies_bouldin_score` docstring for parameters and behaviour.

## `nupyml.meta` — tested in `test/test_meta.py`

- `PrototypicalNetwork` — Classify a query by its nearest class PROTOTYPE (Snell et al., 2017).
- `MatchingNetwork` — Classify a query by ATTENTION over the whole support set (Vinyals, 2016).
- `Reptile` — Move the initialisation toward each task's fine-tuned weights (Nichol, 2018).
- `MAML` — First-order MAML: optimise the init for post-adaptation loss (Finn, 2017).
- `extract_meta_features` — Return a dict of dataset meta-features (simple, statistical, landmarking).

_Total public names on this page: 83._
