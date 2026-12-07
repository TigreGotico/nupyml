# nupyml.anomaly
<!-- agent-hint
covers: public classes and functions of nupyml.anomaly, with signatures
source: nupyml/anomaly/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

14 classes and 4 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ABOD` | class | `(n_neighbors=10, contamination=0.1)` | Angle-Based Outlier Detection: outliers see their neighbours from one side. |
| `CBLOF` | class | `(n_clusters=8, alpha=0.9, contamination=0.1, random_state=None)` | Cluster-Based Local Outlier Factor: cluster, then score by cluster. |
| `COPOD` | class | `(contamination=0.1)` | Copula-based outlier detection: the tail idea, combined more carefully. |
| `DeepSVDD` | class | `(hidden=8, epochs=60, lr=0.05, contamination=0.1, random_state=None)` | Pack normal data into the SMALLEST ball in a learned space (Ruff, 2018). |
| `ECOD` | class | `(contamination=0.1)` | Empirical-CDF Outlier Detection: how deep in the tails does the point sit? |
| `ExtendedIsolationForest` | class | `(n_estimators=100, max_samples=256, contamination=0.1, random_state=None)` | Isolation forest with OBLIQUE cuts instead of axis-parallel (Hariri, 2019). |
| `FeatureBaggingDetector` | class | `(base_estimator=None, n_estimators=10, max_features=0.5, contamination=0.1, random_state=None)` | Ensemble a base detector over random FEATURE subsets (Lazarevic, 2005). |
| `HBOS` | class | `(n_bins=10, contamination=0.1)` | Histogram-Based Outlier Score: rare bins, summed across features. |
| `HalfSpaceTrees` | class | `(n_estimators=25, max_depth=8, contamination=0.1, random_state=None)` | Half-space trees: isolation by random axis-aligned splits, scored by MASS. |
| `IsolationKernel` | class | `(n_estimators=200, psi=8, random_state=None)` | A similarity that ADAPTS to the data's density (Ting et al., 2018). |
| `KNN` | class | `(n_neighbors=5, method='largest', contamination=0.1)` | k-nearest-neighbour outlier score: distance to the k-th neighbour. |
| `LODA` | class | `(n_projections=100, n_bins=10, contamination=0.1, random_state=None)` | Lightweight On-line Detector of Anomalies (Pevný, 2016). |
| `MahalanobisDetector` | class | `(contamination=0.1)` | Distance to the centre in the metric of the data's covariance. |
| `PCAReconstructionDetector` | class | `(n_components=2, contamination=0.1)` | Anomaly = how badly PCA (fit on the data) RECONSTRUCTS the point. |
| `energy_score` | function | `(logits, temperature=1.0)` | Turn a classifier's logits into an OOD score (Liu et al., 2020). |
| `threshold_gesd` | function | `(scores, alpha=0.05, max_outliers=None)` | Generalized ESD test: iteratively remove the most extreme score while a |
| `threshold_iqr` | function | `(scores, k=1.5)` | Tukey's rule: outliers are scores above Q3 + k*IQR. |
| `threshold_mad` | function | `(scores, k=3.0)` | Distance from the median in units of the median absolute deviation: \|s - median\| / MAD > k. |

---
[← nupyml.active](active.md) · [Home](../index.md) · [nupyml.autograd →](autograd.md)
