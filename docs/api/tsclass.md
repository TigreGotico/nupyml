# nupyml.tsclass
<!-- agent-hint
covers: public classes and functions of nupyml.tsclass, with signatures
source: nupyml/tsclass/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

9 classes and 3 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BOSS` | class | `(window_size=None, word_length=4, alphabet_size=4, random_state=None)` | 1-NN over BOSS word histograms, using the (asymmetric) BOSS distance. |
| `KNeighborsTimeSeriesClassifier` | class | `(n_neighbors=1, metric='dtw', window=None)` | k-NN over whole series under an elastic distance (DTW by default). |
| `MiniRocket` | class | `(n_features=10000, max_dilations_per_kernel=32, random_state=None)` | Transform series of one length into PPV features of 84 fixed kernels. |
| `MiniRocketClassifier` | class | `(n_features=10000, max_dilations_per_kernel=32, alpha=None, random_state=None)` | :class:`MiniRocket` features, standardised, and a ridge classifier. |
| `Rocket` | class | `(n_kernels=1000, random_state=None)` | Transform each series into ``2 * n_kernels`` random-kernel features. |
| `RocketClassifier` | class | `(n_kernels=1000, alpha=1.0, random_state=None)` | ROCKET features + a ridge classifier -- the canonical ROCKET pipeline. |
| `ShapeletTransform` | class | `(n_shapelets=100, min_length=5, max_length=None, random_state=None)` | Turn each series into a vector of distances to sampled shapelets. |
| `ShapeletTransformClassifier` | class | `(n_shapelets=100, min_length=5, max_length=None, n_estimators=100, random_state=None)` | Shapelet-distance features + a random forest. |
| `TSFeatureExtractor` | class | `()` | Transform each series (row) into the fixed feature vector above. |
| `discord` | function | `(series, window)` | Index of the most anomalous subsequence -- the largest profile value. |
| `matrix_profile` | function | `(series, window)` | Return (profile, index): for each window, its nearest-neighbour distance |
| `motif` | function | `(series, window)` | Index pair (i, j) of the most similar subsequences -- a repeated motif. |

---
[← nupyml.tree](tree.md) · [Home](../index.md) · [nupyml.utils →](utils.md)
