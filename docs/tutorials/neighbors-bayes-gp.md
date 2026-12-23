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

## Classes

| Package | Classes |
| :--- | :--- |
| `neighbors` | `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `NearestNeighbors`, `NearestCentroid`, `KernelDensity`, `KNNDensity`, `KDTree` |
| `naive_bayes` | `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB`, `CategoricalNB` |
| `gaussian_process` | `GaussianProcessRegressor`, `GaussianProcessClassifier` (Laplace), `SparseGaussianProcessRegressor`, `MultiOutputGaussianProcessRegressor`, `StudentTProcess`, `DeepKernelGP` |
| Kernels | `RBF` (with ARD), `Matern`, `RationalQuadratic`, `ExpSineSquared`, `DotProduct`, `WhiteKernel`, `ConstantKernel`, `SpectralMixtureKernel`. Combine kernels with `+` and `*` |
| `outlier` | `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`, `EllipticEnvelope` (minimum covariance determinant) |
| `semi_supervised` | `LabelPropagation`, `LabelSpreading`, `SelfTrainingClassifier`, `CoTraining`, `TriTraining`, `PUClassifier` |
| `calibration`, `isotonic` | `CalibratedClassifierCV` (sigmoid and isotonic), `TemperatureScaling`, `HistogramBinning`, `BetaCalibration`, `expected_calibration_error`, `IsotonicRegression`. [Risk control](../08-statistics.md#risk-control) chooses a threshold with a limit on the error rate |
| `multiclass` | `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`, `MultiOutputClassifier`, `MultiOutputRegressor`, `ClassifierChain` |

All five naive Bayes classes take `sample_weight` in `fit`. `GaussianNB`, `MultinomialNB`, `BernoulliNB` and `ComplementNB` have `partial_fit`.

---
[← Support vector machines and kernel approximation](svm.md) · [Home](../index.md) · [Clustering and mixtures →](clustering.md)
