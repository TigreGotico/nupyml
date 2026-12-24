# Neighbours, naive Bayes, Gaussian processes and wrappers
<!-- agent-hint
covers: the neighbors, naive_bayes, gaussian_process, outlier, semi_supervised, calibration, isotonic and multiclass packages
source: nupyml/neighbors/, nupyml/naive_bayes/, nupyml/gaussian_process/, nupyml/outlier/, nupyml/semi_supervised/, nupyml/calibration/, nupyml/multiclass/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: clustering.md
-->

These packages hold the classifiers and regressors that do not fit the linear, tree or margin families, and the wrappers that adapt them.

## Example

```python
from nupyml.datasets import load_iris
from nupyml.model_selection import train_test_split
from nupyml.naive_bayes import GaussianNB
from nupyml.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
for model in (GaussianNB(), KNeighborsClassifier(n_neighbors=5)):
    print(type(model).__name__, round(model.fit(Xtr, ytr).score(Xte, yte), 4))
# GaussianNB 0.9556
# KNeighborsClassifier 0.9556
```

## Hyperdimensional computing

`HyperdimensionalClassifier` gives each feature and each level of a value a long random vector of +1 and -1. The vector of a row is the sum of the products name times level. The model keeps one sum for each class and compares a row with each sum by cosine similarity. Training is one pass of integer additions. Use it for a very small classifier of sensor or sound features. A stronger classifier usually gives a higher accuracy.

```python
from nupyml.neighbors import HyperdimensionalClassifier

model = HyperdimensionalClassifier(n_components=10000, random_state=0).fit(Xtr, ytr)
print(model.class_vectors_.shape, round(model.score(Xte, yte), 4))
# (3, 10000) 0.9556
```

## Rows with a wrong label

Confident learning (Northcutt, Jiang and Chuang, 2021) finds rows of a labelled data set whose label is probably wrong. Use it to clean a data set before training. It needs the class probabilities of each row from a model that did not train on that row. The result is a list of rows to review, not a proof that a label is wrong.

```python
import numpy as np
from nupyml.linear_model import LogisticRegression
from nupyml.model_selection import StratifiedKFold
from nupyml.semi_supervised import find_label_issues, label_quality_margin

rng = np.random.default_rng(0)
true = np.arange(90) % 3
X = np.array([[0, 0], [8, 0], [0, 8]])[true] + rng.standard_normal((90, 2))
y = true.copy()
y[[4, 41, 77]] = (y[[4, 41, 77]] + 1) % 3

proba = np.empty((90, 3))
for train, test in StratifiedKFold(5).split(X, y):
    proba[test] = LogisticRegression().fit(X[train], y[train]).predict_proba(X[test])

print(np.flatnonzero(find_label_issues(y, proba)).tolist())
worst_first = np.argsort(label_quality_margin(y, proba))
print(worst_first[:3].tolist())
# [4]
# [4, 41, 77]
```

The default method is strict. A row counts only when the model gives another class at least the mean probability that the rows of that class get. Rows 41 and 77 do not reach that mean. `label_quality_margin` ranks all rows, so a review from the top of the list finds them.

Column `k` of `proba` belongs to the k-th label in sorted order. `find_label_issues` takes a `method` argument with the five methods of the paper. `confident_joint` and `label_noise_joint` show which pairs of labels the data set mixes up.

## Classes

| Package | Classes |
| :--- | :--- |
| `neighbors` | `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `NearestNeighbors`, `NearestCentroid`, `KernelDensity`, `KNNDensity`, `KDTree`, `LVQClassifier`, `GLVQClassifier`, `HyperdimensionalClassifier` |
| `naive_bayes` | `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB`, `CategoricalNB`, `TreeAugmentedNB`, `AODE` |
| `gaussian_process` | `GaussianProcessRegressor`, `GaussianProcessClassifier` (Laplace), `SparseGaussianProcessRegressor`, `MultiOutputGaussianProcessRegressor`, `StudentTProcess`, `DeepKernelGP` |
| Kernels | `RBF` (with ARD), `Matern`, `RationalQuadratic`, `ExpSineSquared`, `DotProduct`, `WhiteKernel`, `ConstantKernel`, `SpectralMixtureKernel`. Combine kernels with `+` and `*` |
| `outlier` | `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`, `EllipticEnvelope` (minimum covariance determinant) |
| `semi_supervised` | `LabelPropagation`, `LabelSpreading`, `SelfTrainingClassifier`, `CoTraining`, `TriTraining`, `PUClassifier`, and the functions `confident_joint`, `label_noise_joint`, `label_quality_margin`, `find_label_issues` |
| `calibration`, `isotonic` | `CalibratedClassifierCV` (sigmoid and isotonic), `TemperatureScaling`, `HistogramBinning`, `BetaCalibration`, `BBQCalibration`, `DirichletCalibration`, `conformal_risk_control`, `expected_calibration_error`, `IsotonicRegression`. [Risk control](../08-statistics.md#risk-control) chooses a threshold with a limit on the error rate |
| `multiclass` | `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`, `MultiOutputClassifier`, `MultiOutputRegressor`, `ClassifierChain` |

`KNeighborsClassifier`, `KNeighborsRegressor` and `NearestNeighbors` take `metric="cosine"`, which ignores the length of a row. A dense Euclidean fit builds a KD-tree. A sparse `X` or the cosine metric uses brute force. See [Sparse input](../02-estimators.md#sparse-input).

`GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB` and `CategoricalNB` take `sample_weight` in `fit`. `GaussianNB`, `MultinomialNB`, `BernoulliNB` and `ComplementNB` have `partial_fit`.

`TreeAugmentedNB` and `AODE` drop the assumption that the features are independent in a class. `LVQClassifier` and `GLVQClassifier` keep a few prototypes for each class in place of the training data.

`BBQCalibration` averages many histogram binnings of the score of a binary problem. `DirichletCalibration` corrects each class of a problem with three or more classes. `conformal_risk_control` selects the smallest parameter whose expected loss is under a limit.

---
[← Support vector machines and kernel approximation](svm.md) · [Home](../index.md) · [Clustering and mixtures →](clustering.md)
