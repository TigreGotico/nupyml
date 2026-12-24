# Linear models and discriminant analysis
<!-- agent-hint
covers: the linear_model and discriminant packages: which estimator to use for which loss, penalty or noise problem
source: nupyml/linear_model/__init__.py, nupyml/discriminant/__init__.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: trees-and-ensembles.md
-->

Linear models are the foundation of the library. They show what a loss is, what a penalty does, and why an L1 penalty selects features while an L2 penalty only shrinks them.

## Example

```python
from nupyml.linear_model import Lasso, Ridge
from nupyml.datasets import make_regression

X, y = make_regression(n_samples=200, n_features=10, n_informative=3, noise=1.0, random_state=0)
ridge = Ridge(alpha=10.0).fit(X, y)
lasso = Lasso(alpha=1.0).fit(X, y)
print("ridge zero coefficients:", int((ridge.coef_ == 0).sum()))
print("lasso zero coefficients:", int((lasso.coef_ == 0).sum()))
# ridge zero coefficients: 0
# lasso zero coefficients: 7
```

## Estimators

| Group | Estimators |
| :--- | :--- |
| Least squares and penalties | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `Lars`, `LassoLars`, `OrthogonalMatchingPursuit` |
| Classification | `LogisticRegression`, `RidgeClassifier`, `Perceptron` |
| Stochastic gradient | `SGDClassifier`, `SGDRegressor` (both have `partial_fit`) |
| Online | `PassiveAggressiveClassifier`, `PassiveAggressiveRegressor`, `AROWClassifier`, `SCWClassifier`, `WinnowClassifier` (all have `partial_fit`) |
| Word counts | `NBSVMClassifier`, a linear SVM on naive Bayes features |
| Outlier resistant | `HuberRegressor`, `QuantileRegressor` (linear program), `TheilSenRegressor`, `RANSACRegressor` |
| Bayesian | `BayesianRidge`, `ARDRegression` |
| Generalised linear models | `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` (log and identity links) |
| Cross-validated paths | `RidgeCV`, `LassoCV`, `ElasticNetCV`, `LogisticRegressionCV` |
| Several targets | `MultiTaskLasso`, `MultiTaskElasticNet` |
| Support vector regression | `LinearSVR` |

On scaled dense data, compare the default step of `SGDClassifier` with `learning_rate=0.01`, which often predicts better there. Refer to [A linear classifier for text](../02-estimators.md#a-linear-classifier-for-text).

## Discriminant analysis

`discriminant` holds `LinearDiscriminantAnalysis` (a classifier and a transform), `QuadraticDiscriminantAnalysis` and `StreamingLinearDiscriminantAnalysis`. With few samples and many features, use `LinearDiscriminantAnalysis(shrinkage="auto")`, which blends the covariance with a scaled identity (Ledoit and Wolf 2004). `RegularizedDiscriminantAnalysis` lies between the two: `pooling` mixes the covariance of a class with that of all classes, and `shrinkage` pulls it towards a multiple of the identity. Use it when a class has too few samples for QDA.

`StreamingLinearDiscriminantAnalysis` learns with `partial_fit` and accepts a new class at any call. It keeps one mean for each class and one shared covariance, and no samples. Use it to add an intent or a sound on a device, with feature vectors from a fixed encoder. It gives the same classifier as `LinearDiscriminantAnalysis` fitted on all samples seen.

```python
from nupyml.discriminant import StreamingLinearDiscriminantAnalysis

slda = StreamingLinearDiscriminantAnalysis()
slda.partial_fit([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], ["off", "off", "off"])
slda.partial_fit([[5.0, 5.0], [5.0, 6.0]], ["on", "on"])
slda.partial_fit([[0.0, 6.0]], ["stop"])
print(slda.classes_)
print(slda.predict([[5.0, 5.5], [0.5, 5.5]]))
# ['off' 'on' 'stop']
# ['on' 'stop']
```

## Sample weights

`fit` takes `sample_weight` in `LinearRegression`, `Ridge`, `LogisticRegression`, `HuberRegressor`, `QuantileRegressor`, `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor`.

## Related pages

- [Classifiers for little data, online learning and refusal](../02-estimators.md#classifiers-for-little-data-online-learning-and-refusal): an example of the online classifiers and of `NBSVMClassifier`.
- [Estimators](../02-estimators.md): the contract that all of these follow.
- [Statistics and inference](../08-statistics.md): regression with standard errors and p-values.

---
[← Which algorithm for which task](which-algorithm.md) · [Home](../index.md) · [Trees and ensembles →](trees-and-ensembles.md)
