# Evaluation, metrics and tuning
<!-- agent-hint
covers: the model_selection, metrics and pipeline packages: how to estimate performance without leaking, and how to choose a metric
source: nupyml/model_selection/__init__.py, nupyml/metrics/__init__.py, nupyml/pipeline/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: autograd.md
-->

The one rule of evaluation is to never score a model on data that it fitted. A training error measures memory, not learning. A 1-nearest-neighbour classifier scores 100 percent on its own training set.

## Example

```python
from nupyml.datasets import load_breast_cancer
from nupyml.linear_model import LogisticRegression
from nupyml.model_selection import StratifiedKFold, cross_val_score
from nupyml.pipeline import make_pipeline
from nupyml.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5), scoring="roc_auc")
print(scores.round(3), round(scores.mean(), 3))
# [0.99  0.992 0.998 0.999 0.998] 0.995
```

## Cross-validation

A single split wastes the test rows and gives a noisy estimate. K-fold holds out each fold once. The k scores average to a better estimate and show its variance. When the folds disagree, no single number is meaningful.

The splitter is a modelling decision. The default assumes that rows are independent. When they are not, plain `KFold` leaks.

| Splitter | Use it when |
| :--- | :--- |
| `StratifiedKFold` | A class is rare. Random folds can hold none of it |
| `GroupKFold` | Rows share a group, such as a patient, user or document. The group stays on one side |
| `TimeSeriesSplit` | Order matters. The model trains on the past and tests on the future |

Scaling or selecting features before the split leaks the test statistics into training. Put the steps in a `Pipeline` and pass the pipeline to `cross_val_score`. Each step is then refitted inside each fold.

`cv` takes a number of folds, a splitter, or a list or generator of `(train, test)` index pairs. A generator can be read once. Each search and each feature selector reads `cv` once in each `fit`. A boolean mask is as good as an array of indices. `cross_val_predict`, the stacking estimators, `JackknifePlus` and `DoubleML` need test folds that hold each row exactly once.

A round of `HalvingGridSearchCV`, `HyperbandSearchCV` or `BOHBSearchCV` on a part of the rows gives a splitter a random sample of the rows. A round on all rows uses the folds of `cv`. With index pairs or `PredefinedSplit`, each train part and each test part keeps the same share of its own rows, as in scikit-learn. A round that leaves a part without a row raises `ValueError`. `best_score_` of Hyperband and BOHB comes from the rounds on all `max_resource` rows. Li et al. (2018, Algorithm 1) return the best loss of any round, but a score on a few rows is not comparable with a score on all of them.

`learning_curve` fits on the first rows of each training fold. A float in `train_sizes` is a share of the first training fold, rounded down, and an integer is a number of rows, as in scikit-learn. With `shuffle=True`, `random_state` sets the order of those rows. Without `shuffle`, `random_state` has no effect.

## Search

| Class | Behaviour |
| :--- | :--- |
| `GridSearchCV` | Tries every combination. Cost grows exponentially with the number of parameters |
| `RandomizedSearchCV` | Samples combinations. Most parameters matter little, so sampling tries more distinct values of the ones that matter |
| `HalvingGridSearchCV` | Starts every candidate on a little data, keeps the best and gives them more |
| `HyperbandSearchCV`, `BOHBSearchCV`, `TPESearchCV` | Hyperband, Hyperband with TPE proposals, and the tree-structured Parzen estimator |

Tuning on cross-validation and then reporting the same score is overfitting. With enough candidates, one wins by luck. A held-out set that nobody touches until the end gives the only honest number.

## Classes and functions

| Group | Names |
| :--- | :--- |
| Splitters | `KFold`, `StratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, `TimeSeriesSplit`, `ShuffleSplit`, `StratifiedShuffleSplit`, `LeaveOneOut`, `LeavePOut`, `RepeatedKFold`, `RepeatedStratifiedKFold`, `PredefinedSplit`, `train_test_split` |
| Scoring | `cross_val_score`, `cross_val_predict`, `learning_curve`, `validation_curve`, `permutation_importance`, `get_scorer`, `get_scorer_names`, `check_scoring` |
| Pipelines | `Pipeline`, `make_pipeline`, `FeatureUnion`, `ColumnTransformer` |

## Metrics

The metric declares what counts as a mistake. Choose it first.

- `accuracy_score` fails under imbalance. On 99 percent negatives, "always negative" scores 99 percent. Use `balanced_accuracy_score`.
- `precision_score` answers "can I trust an alarm". `recall_score` answers "how many did I miss". `f1_score` is their harmonic mean. A class that is never predicted has no precision, and a class with no sample has no recall. `zero_division` sets the score of such a class: 0 (the default), 1, or NaN to leave the class out of the mean.
- The `average` argument decides what counts: `macro` gives each class equal weight, `micro` gives each sample equal weight, and `weighted` weights by support.
- `roc_auc_score` and `average_precision_score` judge the ranking and ignore the threshold. On skewed data, `average_precision_score` is the honest choice, because ROC uses the false-positive rate, which barely moves when negatives are plentiful.
- `log_loss` and `brier_score_loss` score the probabilities. A model can have an AUC of 1.0 and still be badly calibrated. See `nupyml.calibration`.
- `mean_squared_error` squares the errors, so one large miss outweighs many small ones.

The `metrics` package holds 49 functions. They cover classification, regression, ranking, clustering (`silhouette_score`, `calinski_harabasz_score`, `davies_bouldin_score`, `adjusted_rand_score`, `normalized_mutual_info_score`, `homogeneity_score`, `completeness_score`, `v_measure_score`) and calibration (`calibration_curve`).

| Task | Functions |
| :--- | :--- |
| Detection, such as speaker verification | `det_curve`, `equal_error_rate` |
| Names and phrases in a text | `chunk_f1`, which counts a chunk only when its start, end and type match |
| Agreement of raters | `cohen_kappa_score` for two, `fleiss_kappa` for a fixed number, `krippendorff_alpha` with gaps |
| Segments of a text | `window_diff`, `pk` |
| Separated or enhanced sound | `si_sdr`, in decibels |

[Statistics and inference](../08-statistics.md#which-test-for-which-question) has the tests that separate a real difference between two models from chance.

## Capabilities across the library

- `sample_weight` is a `fit` argument in many classes. Examples: eight linear models (see [Linear models](linear-models.md)), the two decision trees, the forest, extra-trees and bagging classes, `GradientBoostingRegressor`, the `HistGradientBoosting*` classes, five naive Bayes classes, `SVC`, `NuSVC`, `SVR` and `KMeans`.
- `partial_fit` is available in several classes. Examples: `SGDClassifier`, `SGDRegressor`, four naive Bayes classes, `StandardScaler`, `MinMaxScaler`, `MiniBatchKMeans`, `IncrementalPCA` and `MondrianForest`.
- `warm_start` is available in forests, `GradientBoostingRegressor` and the `MLP*` classes.

## Numerical agreement with scikit-learn

Many estimators match scikit-learn numerically: ordinary least squares, `Ridge`, `Lasso`, `PCA`, tf-idf, `GaussianNB`, `MultinomialNB`, `CategoricalNB`, isotonic regression, the generalised linear models, cost-complexity pruning, `Nystroem` and the Gaussian-process kernels. The tests compare the other estimators on held-out accuracy. See [Contributing](../07-contributing.md).

---
[← Data preparation](data-preparation.md) · [Home](../index.md) · [Automatic differentiation →](autograd.md)
