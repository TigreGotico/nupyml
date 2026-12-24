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
# {'C': 1.0, 'fit_intercept': True, 'l1_ratio': 0.0, 'max_iter': 200, 'tol': 1e-06}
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

The linear models (`nupyml.linear_model`) and the naive Bayes models (`nupyml.naive_bayes`) accept a `scipy.sparse` matrix or array in `fit`, `partial_fit` and each prediction method. How close the results are to the results on the dense copy depends on the model. See [Agreement with the dense copy](#agreement-with-the-dense-copy).

Sparse input has two dimensions. `X[i]` of a sparse array is one-dimensional, and an estimator refuses it with a `ValueError`. For one row, use `X[[i]]`.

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
| `LogisticRegression`, `LogisticRegressionCV`, `SGDClassifier`, `SGDRegressor`, `Perceptron`, `Ridge`, `RidgeClassifier`, `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`, `LinearSVR`, `MultinomialNB`, `ComplementNB`, `BernoulliNB`, `NBSVMClassifier`, `PassiveAggressiveClassifier`, `PassiveAggressiveRegressor`, `AROWClassifier`, `SCWClassifier`, `WinnowClassifier` | Stays sparse. The fit uses only products with `X` or its stored values. Use these models for wide text features. |
| `HuberRegressor` | Becomes a dense copy. On data with features of different scales, a fit on sparse products does not agree with the dense fit. |
| The other linear models, `GaussianNB`, `CategoricalNB`, `TreeAugmentedNB`, `AODE` | Becomes a dense copy. The fit code is written for a dense array: it centres `X`, or reads its rows or columns. |

A prediction of a linear model is a product with `X`, so `X` stays sparse. `BayesianRidge`, `RANSACRegressor`, `GaussianNB`, `CategoricalNB`, `TreeAugmentedNB` and `AODE` make a dense copy to predict. `BernoulliNB` makes a dense copy when `binarize` is below 0, because each zero then becomes 1. A sparse `X` that contains NaN or infinity raises the same `ValueError` as a dense `X`. A 1-D sparse array given to one of these models raises the same `ValueError` as a 1-D dense array.

`Ridge` and `RidgeClassifier` solve the smaller of the two ridge systems, one equation for each row or one for each column. A side of at most 1000 goes to a direct solver. For sparse data, a larger side goes to conjugate gradients, which stop at a relative residual of 1e-10. When the result is not exact enough, for example because the columns differ by many powers of ten, the two classes solve the system with one equation for each column directly. That system needs memory for the square of the number of columns, so they do this up to 10,000 columns. Above that, they give a `UserWarning`. A CSR matrix with more than a third of its cells filled takes about the memory of an array, and these two classes make it one.

The splitters of `nupyml.model_selection` accept CSR input. The folds are equal to the folds of the dense copy.

An estimator that holds another estimator does not check `X`. It selects rows and gives them to the inner estimator, which checks them. So it accepts each input that the inner estimator accepts, CSR included. Refer to [Text in an estimator that holds another one](#text-in-an-estimator-that-holds-another-one).

`train_test_split`, `cross_val_score` and `cross_val_predict` accept each `scipy.sparse` format and give CSR parts. Each `permutation_importance`, in `nupyml.model_selection` and in `nupyml.explain`, takes a dense array only. It raises a `TypeError` for sparse input.

### Neighbours, linear SVM, factors and topics

These models keep a sparse `X` sparse in `fit` and in each prediction method. Their memory grows with the number of stored values, not with the number of columns. The table gives the size of the dense arrays that a model keeps.

| Model | Sparse `X` | Dense arrays |
| :--- | :--- | :--- |
| `KNeighborsClassifier`, `KNeighborsRegressor`, `NearestNeighbors` | `metric="euclidean"` or `"cosine"`, by brute force | None. A block of queries uses about 100 MB. A model that was fitted on a dense `X` makes sparse Euclidean queries dense, one block at a time. |
| `NearestCentroid` | `metric="euclidean"`, `"cosine"` or `"cityblock"`. All other metrics raise a `ValueError`. | Classes by features |
| `LinearSVC` | Both losses. Newton steps for 200 columns or fewer, dual coordinate descent for more. | Classes by features. The fit also needs columns by columns for Newton steps, and rows by classes for coordinate descent. |
| `NMF` | Both values of `init` | Rows by components, components by features |
| `LatentDirichletAllocation` of `nupyml.decomposition` | Many documents at once | Rows by topics, topics by features |

`FunctionTransformer` gives a sparse `X` to its function as a CSR matrix. The function must accept one. `np.log1p` does.

`CalibratedClassifierCV` gives a sparse `X` to its base classifier as CSR. Use it to get probabilities from `LinearSVC`. A base classifier that needs a dense `X` raises its own error.

These rules apply to special rows:

- The cosine distance of a row of zeros to each row is 1. This is the distance of two rows that share no feature. A sentence with no known word is such a row. `NearestCentroid` gives it the first class.
- For a sparse `X`, training rows at the same distance are in the order of the training data. The KD-tree of a dense Euclidean fit has no such rule, so the two fits can select different rows from a tie. Distances that are equal only in exact arithmetic can differ by rounding.
- `n_neighbors` above the number of training rows raises a `ValueError`, for dense input too.
- `LatentDirichletAllocation` gives a document with no known word the same weight for each topic.

`LinearSVC` solves a sparse `X` with more than 200 columns with another method than a dense `X`. The two agree to the duality gap that `tol` sets. With the default `tol`, coefficients differ by about 0.001. With 200 columns or fewer, the method is the same. The other models agree with the dense fit to rounding.

### Agreement with the dense copy

The naive Bayes models and the models that make a dense copy to fit agree with the dense fit to 1e-10. `tests/test_sparse_input.py` checks this on a small random matrix, and on iris, wine and breast_cancer from scikit-learn, raw and standardised.

The models that fit on sparse products iterate. A sparse product adds the terms in a different order from a dense product, and an iterative solver can make this rounding difference larger. On the small random matrix, these fits also agree to 1e-10. On real data:

- On standardised features, with the default parameters, the coefficients agree to 1e-8. `SGDClassifier` and `SGDRegressor` need a fixed `random_state`.
- On standardised features with a weak penalty (`LogisticRegression(C=1e4)`), the loss is flat near its minimum. With `max_iter=20000` on breast_cancer, the coefficients differ by 0.45 and the probabilities by 0.0006. At the default `max_iter` the solver stops early, and the difference is larger.
- On raw features, there is no useful limit. On wine, the coefficients of the default `LogisticRegression` differ by 0.2 and 3 of 178 labels change. A change of the memory order of a dense array has an effect of the same kind.

`fit` of `SGDRegressor` raises a `ValueError` when the weights grow without limit, as with the default step on raw wine and breast_cancer. `partial_fit` raises it only when a weight is not finite, so look at the size of `coef_` after a stream of raw features. With a schedule for `learning_rate`, a step has a safe upper limit.

Standardise the features before you fit an iterative model. `LogisticRegression` gives a `UserWarning` when its solver stops before convergence. `benchmarks/sparse_input_report.py` writes the measured differences to `benchmarks/results/sparse_input.json`.

`LinearChainCRF`, `StructuredPerceptron`, `MEMM` and `HashedLinearTagger` accept sparse sentences too. `HMMTagger` takes int id rows only and raises a `TypeError` for sparse sentences. Refer to [Sequence labelling](09-sequence-labelling.md).

## A linear classifier for text

Text features are wide and sparse: thousands of words, about ten in each sentence. These classifiers fit such a matrix in CSR form. All of them accept two or more classes and labels of any type.

| Class | Use it when |
| :--- | :--- |
| `RidgeClassifier` | You want a fast first model with no option to tune but `alpha` |
| `SGDClassifier(loss="hinge")` | Only the label matters, or the data comes in chunks (`partial_fit`) |
| `SGDClassifier(loss="log")` | The same, and you need `predict_proba` |
| `SGDClassifier(loss="modified_huber")` | You need `predict_proba` and a model that can say 0. The probabilities are not calibrated |
| `LogisticRegression` | You want the exact optimum and good probabilities |
| `LogisticRegression(l1_ratio=1)`, `SGDClassifier(penalty="l1")` | You want a small model: most weights are exactly 0 |
| `Perceptron` | You want the simplest baseline |

```python
from nupyml.feature_extraction import TfidfVectorizer
from nupyml.linear_model import SGDClassifier

sentences = ["turn on the light", "light off please", "play some music",
             "stop the music", "what is the time", "tell me the time"]
intents = ["light", "light", "music", "music", "time", "time"]
words = TfidfVectorizer()
model = SGDClassifier(loss="log", random_state=0).fit(words.fit_transform(sentences), intents)
print(model.predict(words.transform(["is the light on", "what time is it"])))
# ['light' 'time']
```

`learning_rate` of `SGDClassifier` is `"optimal"` by default. The step starts large and becomes smaller, and `alpha` alone sets it. In `fit`, a batch of `"optimal"` has at most an eighth of the rows, so a small set gets smaller batches than `batch_size`. `"invscaling"` and `"constant"` use `eta0`. These three make one step for each row of a batch. A number makes one step on the mean gradient of the batch, which is smaller. The default of `SGDRegressor` is the number 0.01.

With `"optimal"`, `"invscaling"` or `"constant"`, `fit` divides the step by 5 when `n_iter_no_change` epochs in sequence did not lower the best loss by `tol * max(1, best loss)`. After four divisions, the next time ends the fit. With a number, the step stays the same, and the fit stops at the first epoch that changes the loss by less than `tol * max(1, loss)`.

`partial_fit` sees each chunk once and cannot compare losses. It limits an `"optimal"` step to a size that does not jump over the minimum of the batch. The step sizes continue from the rows that the model has seen, which are in `t_`. After `fit`, `partial_fit` continues with the last, small step, so new chunks change the model only a little. For a stream, use `partial_fit` from the start.

No step is the best one for all data. The default fits the training rows closely, as scikit-learn does. `learning_rate=0.01` stops earlier, and on dense data it often predicts better. For many classes, or many columns with few informative ones, a `fit` with the default loses 0.03 to 0.09 of accuracy against it. The number 0.01 is too small for text and for iris. On other small scaled sets it is often the better one: with 32 rows of digits, the default loses 0.04 to 0.08. Compare the two on your data.

One pass of `partial_fit` also has cases where `learning_rate=0.01` is better:

- noisy labels, one row at a time: the default loses 0.02 to 0.06 of accuracy
- 20 classes in chunks of 100 rows: it loses 0.08 to 0.09
- rows sorted by class, one row at a time: it loses 0.17 to 0.24

The default is better for text, and for scaled digits in chunks of 100 rows. `python benchmarks/sgd_default_step.py` compares the two steps and scikit-learn on 8 random splits.

`penalty` is `"l2"`, `"l1"`, `"elasticnet"` or `None`. `LogisticRegression` has `l1_ratio` instead: 0 is L2, 1 is L1, and a value between them mixes the two. Its L1 fit stops when no weight violates its optimality condition by more than `tol`.

`python benchmarks/linear_text.py` compares these classifiers with scikit-learn on made-up text.

## Several target columns

These linear regressors accept `y` of shape `(n_samples, n_targets)`: `LinearRegression`, `Ridge`, `RidgeCV`, `Lasso`, `ElasticNet`, `Lars`, `LassoLars`, `OrthogonalMatchingPursuit` and `RANSACRegressor`. `coef_` then has the shape `(n_targets, n_features)`, and `predict` gives `(n_samples, n_targets)`. A `y` of one column gives the same 1-D result as a 1-D `y`. `RidgeCV` selects one `alpha` for all targets.

`MultiTaskLasso` and `MultiTaskElasticNet` select one set of features for all targets. The other linear regressors accept one target only.

## A target with one class

A training part of cross-validation can hold one class. `LogisticRegression`, `LogisticRegressionCV`, `RidgeClassifier`, the naive Bayes models and the tree and neighbour classifiers give that class for each row. So does `nupyml.ensemble.ExplainableBoostingClassifier`. `predict_proba` of `LogisticRegression` then has one column, of ones. `neg_log_loss` and `neg_brier_score` give each label that the model did not see a probability of 0. `OneVsRestClassifier` and the multilabel classifiers also give the constant class, and so does `ThresholdOptimizer` when its estimator fits one class. So does `PUClassifier`: without a labelled positive its probabilities are NaN, and with positives only they are 1.

`SGDClassifier`, `Perceptron`, `LinearSVC`, `ExpectationPropagationClassifier`, `OrdinalLogistic`, `nupyml.explain.ExplainableBoostingClassifier` and `nupyml.nn.AttentionMILClassifier` need two classes and raise a `ValueError` in `fit`. A meta-estimator or a cross-validation helper that fits one of them on one class raises this error too.

## Check your own estimator

`check_estimator` runs the contract against any estimator. It returns the names of the checks that ran and raises `AssertionError` at the first violation.

`nupyml.registry.all_estimators()` lists each public estimator class as `(name, class)`. Each public class with a `fit` method subclasses `BaseEstimator`. `tests/test_registry.py` runs `check_estimator` over that list. `tests/conformance_xfail.json` names each class that fails, the first check that it fails and the first line of the error. The test fails when a class fails another check or with another exception type than the file records, and when a listed class passes. A class that is in the file has a contract defect, or the check cannot test it.

The check makes its data from the tag `input` of the class, in `_estimator_tags`:

| `input` | `X` | `y` |
| :--- | :--- | :--- |
| `"table"` (default) | 2-D float array | class labels or a regression target |
| `"text"` | list of strings | topic of each document |
| `"tokens"` | list of word lists | topic of each document |
| `"fields"` | list of dicts, each one from a field name to a word list | topic of each document |
| `"pairs"` | list of `(source, target)` pairs of strings | none |
| `"records"` | list of dicts, each one a feature name to a number or a string | cluster of each dict |
| `"ids"` | list of int id lists | topic of each list |
| `"graph"` | square 0/1 adjacency matrix | type of each node, `"a"` or `"b"` |
| `"edges"` | int array of node pairs | none |
| `"sequence"` | list of int64 `(n_tokens, n_slots)` matrices | list of label arrays |
| `"frames"` | the sentences of `"sequence"` | list of `(intent, label array)` pairs |
| `"series"` | 1-D float array | none |
| `"unit_series"` | 1-D float array with values in [0, 1] | none |
| `"demand"` | 1-D float array with zeros between the demands | none |
| `"multiseries"` | `(n_times, n_series)` float array | none |
| `"panel"` | one series in each row | class of each series |
| `"triples"` | int array of `(head, relation, tail)` rows | none |
| `"scores"` | 1-D float array in [0, 1] | labels 0 and 1 |
| `"probabilities"` | float array of three columns, each row sums to 1 | label of each row, drawn from its probabilities |
| `"images"` | `(n_images, height, width)` float array | class of each image |
| `"bags"` | list of `(n_instances, n_features)` float arrays | class of each bag |
| `"detections"` | list of `(n_boxes, 4)` float arrays, one for each video frame | none |

`fit` gets `y` by name when it has a parameter `y` after the first. It gets `y` as the second argument when the second parameter has another name and no default. A class with `fit(X, y=None)` gets `y` and can ignore it. For `"series"`, `"multiseries"` and `"demand"` the checks call `forecast(5)` on a class with a `forecast` method. A class of these kinds with no `forecast` method gets `predict(X)`, which must give one row for each value of `X`. For `"sequence"` they join the label arrays of all sentences into one array. For `"frames"` they join the intent and the label array of each sentence into one array.

`check_init_does_not_modify_params` also gives each required array argument as a nested list, so it finds an `__init__` that converts such an argument. For each parameter with an `int` or `float` default it gives a different value. It reports an `__init__` that raises for that value or changes it. It does not try other values.

A class with no `predict`, `forecast`, `transform` or `predict_proba` method gets the parameter, clone, `repr` and `fit` checks only. No check compares its output. Examples are the clusterers with `fit_predict`, the samplers and the word embeddings.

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

`Pipeline` and `make_pipeline` chain transformers and one final estimator. `FeatureUnion` joins feature sets side by side, as a `csr_array` when one of them is sparse. `ColumnTransformer` applies different transformers to different columns. Pass the whole pipeline to `cross_val_score`. Each step is then refitted inside each fold, so the test fold never leaks into scaling or selection. See [Evaluation and tuning](tutorials/evaluation-and-tuning.md).

### Text in an estimator that holds another one

A pipeline that starts with a vectorizer takes documents as `X`: a list of strings, an array of strings or a pandas `Series`. The estimators of this table accept the same `X` when their inner estimator is such a pipeline.

```python
from nupyml.calibration import CalibratedClassifierCV
from nupyml.feature_extraction import TfidfVectorizer
from nupyml.linear_model import LogisticRegression
from nupyml.pipeline import make_pipeline

texts = ["turn on the light", "light off please", "lamp on", "dim the lamp",
         "play a song", "stop the music", "next song", "play music"]
intents = ["light"] * 4 + ["music"] * 4
pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), LogisticRegression())
model = CalibratedClassifierCV(pipe, cv=2).fit(texts, intents)
print(model.predict(["lights on", "songs"]))
# ['light' 'music']
```

| Kind | Classes and functions |
| :--- | :--- |
| Ensembles | `CalibratedClassifierCV`, `VotingClassifier`, `VotingRegressor`, `StackingClassifier`, `StackingRegressor`, `BaggingClassifier`, `BaggingRegressor` |
| Several classes or outputs | `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`, `MultiOutputClassifier`, `MultiOutputRegressor`, `BinaryRelevance`, `LabelPowerset`, `RAkEL` |
| Unlabelled rows | `SelfTrainingClassifier` |
| Searches | `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HyperbandSearchCV`, `BOHBSearchCV`, `TPESearchCV`, `GASearchCV` |
| Evaluation | `cross_val_score`, `cross_val_predict`, `learning_curve`, `validation_curve`, `train_test_split` |

`StackingClassifier` and `StackingRegressor` with `passthrough=True` join the columns of `X` to the predictions, so they refuse text. `nupyml.multiclass.ClassifierChain` also joins columns to `X`. Both accept CSR input and then make a `csr_array`. `nupyml.multilabel.ClassifierChain` is another class, and it takes only a dense table.

A `Pipeline` has `classes_`, `predict`, `predict_proba`, `decision_function` and `score` only when its last step has them, and `transform` only when each step transforms. A search has `classes_` and the methods of its estimator. A last step with the value `"passthrough"` or `None` gives the output of the step before it in `transform`.

`fit` of the bagging classes and of `CalibratedClassifierCV` takes `sample_weight`, and gives each inner estimator the weights of its rows. `CalibratedClassifierCV` also uses them for the calibration map. An inner estimator whose `fit` has no such argument, such as a `Pipeline`, raises `ValueError`.

A step with the value `"passthrough"` or `None` does nothing. The data goes to the next step unchanged.

## Classifiers for little data, online learning and refusal

`NBSVMClassifier` is a strong baseline for word counts with few examples. `PassiveAggressiveClassifier`, `AROWClassifier`, `SCWClassifier` and `WinnowClassifier` learn with `partial_fit` from CSR rows that stay sparse. `GzipClassifier` compares texts with a compressor and needs no features.

The rejectors in `nupyml.anomaly` (`ChowRejector`, `MaxSoftmaxRejector`, `MahalanobisRejector`, `DeepKNNRejector`, `TrustScoreRejector` and `SelectiveRejector`) have one shape. A higher `score_samples` means that the input is more trustworthy, and `predict` returns 1 to accept an input and -1 to refuse it. Two other names in `nupyml.anomaly` go the opposite way: for `energy_score` and for the `decision_function` of each detector, such as `MahalanobisDetector` and `KNN`, a higher number means that the input is more unknown.

```python
import numpy as np
from nupyml.anomaly import MahalanobisRejector
from nupyml.linear_model import NBSVMClassifier, PassiveAggressiveClassifier
from nupyml.text import GzipClassifier

counts = np.array([[2, 0, 0], [1, 1, 0], [0, 0, 3], [0, 1, 1]])
intents = ["light", "light", "music", "music"]
print(NBSVMClassifier().fit(counts, intents).predict([[1, 0, 0], [0, 0, 1]]))
online = PassiveAggressiveClassifier(C=1.0).partial_fit(counts, intents, classes=["light", "music"])
print(online.predict([[1, 0, 0], [0, 0, 1]]))

known = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [6.0, 5.0], [5.0, 6.0]])
rejector = MahalanobisRejector().fit(known, [0, 0, 0, 1, 1, 1])
print(rejector.predict([[0.3, 0.3], [20.0, -20.0]]))

texts = ["turn on the light", "switch off the lamp", "play some music", "play the next song"]
model = GzipClassifier(n_neighbors=1).fit(texts, intents)
print(model.predict(["turn on the lamp", "play a song"]))
# ['light' 'music']
# ['light' 'music']
# [ 1 -1]
# ['light' 'music']
```

Between naive Bayes and QDA are `RegularizedDiscriminantAnalysis`, `TreeAugmentedNB` and `AODE`. `LVQClassifier` and `GLVQClassifier` keep a few prototypes for each class. `TreeAugmentedNB` and `AODE` take categorical input: a column of whole numbers holds category codes, and a column with other numbers is cut into `n_bins` bins of equal frequency. `CondensedNearestNeighbour` and `EditedNearestNeighbours` select training samples with `fit_resample`.

## Cross-validation, search and metrics

| Task | Use |
| :--- | :--- |
| Hold out a test set | `train_test_split` |
| Score with folds | `cross_val_score`, `cross_val_predict` with `KFold`, `StratifiedKFold`, `GroupKFold` or `TimeSeriesSplit` |
| Tune parameters | `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HyperbandSearchCV`, `BOHBSearchCV`, `TPESearchCV` |
| Diagnose fit | `learning_curve`, `validation_curve`, `permutation_importance` |
| Judge predictions | `nupyml.metrics`: functions for classification, regression, ranking, clustering, detection and agreement |

`scoring` takes a string such as `"roc_auc"`. `get_scorer_names()` lists the strings.

Each search class, `evolutionary.GASearchCV` included, has one base class. After `fit`, each search has `cv_results_`, `best_params_` and `best_score_`. With `refit=True`, it also has `best_estimator_`, and `predict`, `predict_proba` and `score` use it. With `refit=False`, these three methods raise `RuntimeError`.

A search never selects a candidate with a score of `nan`. It raises `ValueError` if no candidate has a score. `GASearchCV` gives a candidate whose fit fails a score of `nan`. In the other six searches, the error of that candidate stops `fit`.

## Reference

| Capability | Where it is available |
| :--- | :--- |
| `sample_weight` in `fit` | Examples: eight linear models, the decision trees, forests, extra-trees, bagging, `GradientBoostingRegressor`, `HistGradientBoosting*`, naive Bayes, `SVC`, `NuSVC`, `SVR`, `KMeans` |
| `partial_fit` | Examples: `SGDClassifier`, `SGDRegressor`, the passive-aggressive models, `AROWClassifier`, `SCWClassifier`, `WinnowClassifier`, four naive Bayes classes, `StandardScaler`, `MinMaxScaler`, `MiniBatchKMeans`, `IncrementalPCA`, `MondrianForest` |
| `warm_start` | Forests, extra-trees, `GradientBoostingRegressor`, `MLPClassifier`, `MLPRegressor` |

Persistence: the classic estimators have no save and load methods. `nn.Module` has `save` and `load`. See [Neural networks](03-neural-networks.md).

---
[← Install and first model](01-install.md) · [Home](index.md) · [Neural networks →](03-neural-networks.md)
