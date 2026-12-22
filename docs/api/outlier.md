# nupyml.outlier
<!-- agent-hint
covers: public classes and functions of nupyml.outlier, with signatures
source: nupyml/outlier/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `EllipticEnvelope` | class | `(contamination=0.1, support_fraction=None, n_trials=10, max_iter=30, random_state=None)` | Gaussian ellipse fit with the Minimum Covariance Determinant estimator. |
| `IsolationForest` | class | `(n_estimators=100, max_samples='auto', contamination=0.1, max_features=1.0, random_state=None)` | Anomaly score from the average path length in random isolation trees. |
| `LocalOutlierFactor` | class | `(n_neighbors=20, contamination=0.1, novelty=False)` | Density ratio against the local neighborhood (Breunig et al. 2000). |
| `OneClassSVM` | class | `(nu=0.5, kernel='rbf', gamma='scale', degree=3, coef0=0.0, max_iter=1000000)` | Schölkopf one-class SVM; SMO solves the simplex-constrained dual. |
| `OutlierMixin` | class | `()` |  |

---
[← nupyml.ordinal](ordinal.md) · [Home](../index.md) · [nupyml.patterns →](patterns.md)
