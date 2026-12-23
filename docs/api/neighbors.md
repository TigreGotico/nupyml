# nupyml.neighbors
<!-- agent-hint
covers: public classes and functions of nupyml.neighbors, with signatures
source: nupyml/neighbors/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

8 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `KDTree` | class | `(leaf_size=16)` | K-dimensional tree for exact k-nearest-neighbour search. |
| `KNNDensity` | class | `(k=10)` | Density estimate from the distance to the k-th nearest neighbour. |
| `KNeighborsClassifier` | class | `(n_neighbors=5, weights='uniform', metric='euclidean')` | Classify by majority vote among the k nearest training points. |
| `KNeighborsRegressor` | class | `(n_neighbors=5, weights='uniform', metric='euclidean')` | Predict the mean target of the k nearest training points. |
| `KernelDensity` | class | `(bandwidth=1.0, kernel='gaussian')` | Estimate a probability density without assuming its shape. |
| `NearestCentroid` | class | `(metric='euclidean', shrink_threshold=None)` | Represent each class by ONE point -- its centroid -- and classify by nearest. |
| `NearestNeighbors` | class | `(n_neighbors=5, radius=1.0, metric='euclidean')` | Look up the training points that are nearest to a query. |
| `RadiusNeighborsClassifier` | class | `(radius=1.0, outlier_label=None, metric='euclidean')` | Classify by ALL neighbours within a fixed RADIUS, not a fixed count. |

---
[← nupyml.naive_bayes](naive_bayes.md) · [Home](../index.md) · [nupyml.nn →](nn.md)
