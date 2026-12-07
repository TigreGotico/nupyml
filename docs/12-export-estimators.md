# Export estimators
<!-- agent-hint
covers: the ONNX graph of a fitted estimator (linear models, trees, forests, gradient boosting, scalers, PCA, Gaussian naive Bayes, k-means, Pipeline), its outputs, errors and limits
source: nupyml/export/estimators.py, nupyml/export/trees.py, nupyml/export/onnx.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 10-export-onnx.md, 02-estimators.md
-->

`to_onnx` writes a fitted estimator as an ONNX file. The file gives the same labels and values as `predict`, `predict_proba` and `transform` of the Python object. A `Pipeline` becomes one graph.

## Example

```python
import os
import tempfile

import numpy as np
import onnxruntime
from nupyml.datasets import load_iris
from nupyml.decomposition import PCA
from nupyml.export import to_onnx
from nupyml.linear_model import LogisticRegression
from nupyml.pipeline import Pipeline
from nupyml.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
train, test = np.arange(150) % 5 != 0, np.arange(150) % 5 == 0
model = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=3)),
                  ("clf", LogisticRegression())]).fit(X[train], y[train])

path = os.path.join(tempfile.mkdtemp(), "iris.onnx")
proto = to_onnx(model, path=path)
print([o.name for o in proto.graph.output])

session = onnxruntime.InferenceSession(path)
labels, probabilities = session.run(None, {"X": X[test].astype(np.float32)})
print(bool((labels == model.predict(X[test])).all()))
print(bool(np.abs(probabilities - model.predict_proba(X[test])).max() < 1e-5))
print(round(float((labels == y[test]).mean()), 3))
# ['labels', 'probabilities']
# True
# True
# 0.967
```

The export needs the `onnx` extra: `uv pip install --prerelease=allow "nupyml[onnx]"`. An estimator needs no example input.

## The graph

The input is `X`, a float tensor of shape `[n_samples, n_features]`. The number of rows is free. The number of columns is the number that the estimator was fitted on.

| Kind of estimator | Outputs |
| :--- | :--- |
| Regressor | `predictions`, with the shape that `predict` gives |
| Classifier | `labels` (int64, the values of `classes_`). `probabilities`, when the class has `predict_proba` |
| Transformer | `transformed` |
| `KMeans` | `labels` (int64) and `distances`, the result of `transform` |
| `Pipeline` | The outputs of its last step |

`to_onnx(model, dtype=np.float64)` writes a float64 file. The default is float32. Each graph repeats the Python code of the class. When two classes have equal scores and each sum is exact, the file and Python give the same label. [Limits](#limits) gives the rule for sums that are not exact.

## Exported classes

```python
from nupyml.export.estimators import EXPORTERS

by_package = {}
for cls in EXPORTERS:
    by_package.setdefault(cls.__module__.split(".")[1], []).append(cls.__name__)
for package, names in sorted(by_package.items()):
    print(package, len(names))
# cluster 1
# decomposition 2
# ensemble 6
# linear_model 27
# naive_bayes 1
# pipeline 1
# preprocessing 5
# tree 2
```

| Package | Classes |
| :--- | :--- |
| `linear_model` | Regressors: `LinearRegression`, `Ridge`, `RidgeCV`, `Lasso`, `LassoCV`, `ElasticNet`, `ElasticNetCV`, `Lars`, `LassoLars`, `OrthogonalMatchingPursuit`, `BayesianRidge`, `ARDRegression`, `HuberRegressor`, `QuantileRegressor`, `TheilSenRegressor`, `SGDRegressor`, `LinearSVR`, `MultiTaskLasso`, `MultiTaskElasticNet`. Generalised linear models: `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`. Classifiers: `LogisticRegression`, `LogisticRegressionCV`, `SGDClassifier`, `Perceptron`, `RidgeClassifier` |
| `preprocessing` | `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `Normalizer` |
| `decomposition` | `PCA`, `TruncatedSVD` |
| `tree` | `DecisionTreeClassifier`, `DecisionTreeRegressor` |
| `ensemble` | `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `GradientBoostingClassifier`, `GradientBoostingRegressor` |
| `naive_bayes` | `GaussianNB` |
| `cluster` | `KMeans` |
| `pipeline` | `Pipeline` of the classes above |

`EXPORTERS` in `nupyml.export.estimators` maps each exported class to the function that builds its graph. `estimator_graph(model)` returns the graph before it becomes a file.

## Trees, forests and boosting

The file holds the nodes of all trees in one set of tables. Node numbers run across the trees. A table gives, for each node, the feature, the threshold, the side that takes a missing value, the left child, the right child and the leaf value. A leaf is its own left and right child, so a walk that has reached a leaf stays there.

The graph starts every row at the root of every tree. It repeats one step as many times as the deepest tree has levels. A step reads the feature of each node, takes that column of `X`, and moves to the left child when `x <= threshold`, or when `x` is `nan` and the node sends missing values left. The steps are in the graph, with no `Loop`. The graph uses operators of the default domain only, so a float64 file gives the values of Python and the file needs one opset. The `ai.onnx.ml` operators are not used.

Each class then repeats its Python code on the leaf values:

| Class | Result |
| :--- | :--- |
| Tree classifier | The leaf counts. `probabilities` are the counts divided by their sum. `labels` come from the largest count |
| Forest classifier | The mean of the probabilities of the trees. `labels` come from the largest mean |
| Forest regressor | The mean of the leaf values |
| Gradient boosting regressor | `init_` plus `learning_rate` times the sum of the leaf values |
| Gradient boosting classifier | `init_` plus `learning_rate` times the sum of the leaf values of each class. `probabilities` are the softmax of that score |

A tree classifier needs `classes_` of integers, as the other classifiers do. The number of graph nodes grows with the depth, not with the number of trees: a forest of 10 trees of depth 6 gives 79 graph nodes, and its tables hold one row for each tree node.

## Errors

| Error | Cause |
| :--- | :--- |
| `TypeError: cannot export an object of class ...` | The class has no exporter. A subclass of an exported class has none: it can change `predict` |
| `ValueError: the estimator is not fitted` | `fit` did not run |
| `ValueError: the classes are not integers ...` | `classes_` holds strings, floats or booleans |
| `ValueError: a class is above the range of int64` | `classes_` holds an unsigned integer above 2**63 - 1 |
| `ValueError: a value of the graph is outside the range of float32; export with dtype=np.float64` | A fitted value is finite, but it is `inf` as float32 |
| `ValueError: a divisor of the graph is 0 in float32; export with dtype=np.float64` | A fitted divisor, for example a `scale_`, is not 0, but it is 0 as float32 |
| `ValueError: dtype must be np.float32 or np.float64` | `dtype` is another type |
| `ValueError: the fitted values of the estimator are not finite` | A fitted array holds `nan` or `inf` |
| `ValueError: cannot whiten a component with no variance` | `PCA(whiten=True)` with a component of variance 0 |
| `TypeError: the step ... of the pipeline gives no transformed values` | A step before the last one is no transformer |
| `TypeError: an estimator takes no example_inputs ...` | `example_inputs`, `input_names`, `output_names` or `dynamic_axes` was given. They are for an `nn` module |

## Limits

- Classes must be integers. Encode string labels before `fit`, and keep the list of names beside the file.
- A float32 file holds each input and each fitted value with about 7 digits. When the label depends on digits after the seventh, the file gives wrong labels. This happens with a feature that has a large offset and a small spread, and with a `GaussianNB` column that is almost constant in the training rows. For the offset, centre the data before `fit` and before the file, or use `dtype=np.float64`. For the `GaussianNB` column, use `dtype=np.float64`.
- onnxruntime and NumPy add the terms of a score in a different order, so a score of the file can differ from the score of Python by the rounding of the sum. That difference follows the sizes of the terms, not the size of the score, and it grows with the number of features. A row whose two best scores are equal in Python, or closer than that difference, can get the other label. When each term and each partial sum is exact, for example with small integers, equal scores go to the same label.
- The file does not check its input. A row with `nan` or `inf` gets a label from the file, where `predict` raises `ValueError`. Trees and forests accept `nan` in `predict`, and the file sends it to the side that the fit chose. Gradient boosting raises on `nan` in `predict`; the file sends it left.
- A float32 file compares each input and each threshold in float32. A row within the rounding of float32 of a threshold can take the other branch, and then gets the value of another leaf. A forest of 10 trees of depth 6 on 5000 random rows gave no label that differs from Python. When the feature of the first split of the first tree is within 1e-8 of its threshold in every row, 12 percent of the labels differ. A float64 file takes the same branch as Python for every row, also for a value equal to a threshold.
- `Normalizer` keeps no fitted values. Its graph takes any number of columns. In a `Pipeline`, the file declares the width of the first step that has a fitted width.
- Kernel methods, neighbours, the encoders, `AdaBoostClassifier` and the bagging and voting ensembles have no exporter.

---
[← Export taggers](11-export-taggers.md) · [Home](index.md)
