# nupyml.neighbors
<!-- agent-hint
covers: public classes and functions of nupyml.neighbors, with signatures
source: nupyml/neighbors/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

9 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `HyperdimensionalClassifier` | class | `(n_components=10000, n_levels=21, random_state=None)` | Sum long random vectors into one vector per class (Rahimi et al., 2016). |
| `KDTree` | class | `(leaf_size=16)` | K-dimensional tree for exact k-nearest-neighbour search. |
| `KNNDensity` | class | `(k=10)` | Density estimate from the distance to the k-th nearest neighbour. |
| `KNeighborsClassifier` | class | `(n_neighbors=5, weights='uniform')` | Classify by majority vote among the k nearest training points. |
| `KNeighborsRegressor` | class | `(n_neighbors=5, weights='uniform')` |  |
| `KernelDensity` | class | `(bandwidth=1.0, kernel='gaussian')` | Estimate a probability density without assuming its shape. |
| `NearestCentroid` | class | `(metric='euclidean', shrink_threshold=None)` | Represent each class by ONE point -- its centroid -- and classify by nearest. |
| `NearestNeighbors` | class | `(n_neighbors=5, radius=1.0)` |  |
| `RadiusNeighborsClassifier` | class | `(radius=1.0, outlier_label=None, metric='euclidean')` | Classify by ALL neighbours within a fixed RADIUS, not a fixed count. |

---
[← nupyml.naive_bayes](naive_bayes.md) · [Home](../index.md) · [nupyml.nn →](nn.md)
