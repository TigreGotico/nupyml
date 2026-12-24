# nupyml.neighbors
<!-- agent-hint
covers: public classes and functions of nupyml.neighbors, with signatures
source: nupyml/neighbors/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `GLVQClassifier` | class | `(prototypes_per_class=1, beta=2.0, max_iter=200, random_state=None)` | Generalised learning vector quantisation (Sato and Yamada, 1996). |
| `HyperdimensionalClassifier` | class | `(n_components=10000, n_levels=21, random_state=None)` | Sum long random vectors into one vector per class (Rahimi et al., 2016). |
| `KDTree` | class | `(leaf_size=16)` | K-dimensional tree for exact k-nearest-neighbour search. |
| `KNNDensity` | class | `(k=10)` | Density estimate from the distance to the k-th nearest neighbour. |
| `KNeighborsClassifier` | class | `(n_neighbors=5, weights='uniform', metric='euclidean')` | Classify by majority vote among the k nearest training points. |
| `KNeighborsRegressor` | class | `(n_neighbors=5, weights='uniform', metric='euclidean')` | Predict the mean target of the k nearest training points. |
| `KernelDensity` | class | `(bandwidth=1.0, kernel='gaussian')` | Estimate a probability density without assuming its shape. |
| `LVQClassifier` | class | `(variant='lvq1', prototypes_per_class=1, learning_rate=0.05, max_iter=30, window=0.3, epsilon=0.1, init_iter=10, shuffle=True, random_state=None)` | Kohonen's learning vector quantisation (LVQ1, LVQ2.1, LVQ3). |
| `NearestCentroid` | class | `(metric='euclidean', shrink_threshold=None)` | Represent each class by ONE point -- its centroid -- and classify by nearest. |
| `NearestNeighbors` | class | `(n_neighbors=5, radius=1.0, metric='euclidean')` | Look up the training points that are nearest to a query. |
| `RadiusNeighborsClassifier` | class | `(radius=1.0, outlier_label=None, metric='euclidean')` | Classify by ALL neighbours within a fixed RADIUS, not a fixed count. |

---
[← nupyml.naive_bayes](naive_bayes.md) · [Home](../index.md) · [nupyml.nn →](nn.md)
