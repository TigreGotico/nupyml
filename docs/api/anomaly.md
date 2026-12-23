# nupyml.anomaly
<!-- agent-hint
covers: public classes and functions of nupyml.anomaly, with signatures
source: nupyml/anomaly/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

20 classes and 6 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ABOD` | class | `(n_neighbors=10, contamination=0.1)` | Angle-Based Outlier Detection: outliers see their neighbours from one side. |
| `CBLOF` | class | `(n_clusters=8, alpha=0.9, contamination=0.1, random_state=None)` | Cluster-Based Local Outlier Factor: cluster, then score by cluster. |
| `COPOD` | class | `(contamination=0.1)` | Copula-based outlier detection: the tail idea, combined more carefully. |
| `ChowRejector` | class | `(estimator=None, reject_cost=0.2)` | Chow's reject option: refuse when the best class is not probable enough. |
| `DeepKNNRejector` | class | `(n_neighbors=5, reject_fraction=0.05, normalize=True)` | Distance to the k-th nearest known sample in feature space. |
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
| `MahalanobisRejector` | class | `(reject_fraction=0.05, reg=1e-06)` | Distance to the nearest class mean under one shared covariance. |
| `MaxSoftmaxRejector` | class | `(estimator=None, reject_fraction=0.05)` | Maximum softmax probability as the confidence score. |
| `PCAReconstructionDetector` | class | `(n_components=2, contamination=0.1)` | Anomaly = how badly PCA (fit on the data) RECONSTRUCTS the point. |
| `SelectiveRejector` | class | `(estimator=None, risk=0.05, delta=0.001, calibration_fraction=0.5, random_state=None)` | Refuse enough input to keep the error rate under ``risk``, with a proof. |
| `TrustScoreRejector` | class | `(estimator=None, n_neighbors=10, alpha=0.0, reject_fraction=0.05)` | Trust score: is the predicted class also the nearest one? |
| `binomial_risk_bound` | function | `(errors, n, delta)` | Upper bound on an error rate after ``errors`` errors in ``n`` trials. |
| `energy_score` | function | `(logits, temperature=1.0)` | Turn a classifier's logits into an OOD score (Liu et al., 2020). |
| `selective_threshold` | function | `(confidence, correct, risk, delta=0.001)` | Confidence limit with a bound on the error rate of the accepted input. |
| `threshold_gesd` | function | `(scores, alpha=0.05, max_outliers=None)` | Generalized ESD test: iteratively remove the most extreme score while a |
| `threshold_iqr` | function | `(scores, k=1.5)` | Tukey's rule: outliers are scores above Q3 + k*IQR. |
| `threshold_mad` | function | `(scores, k=3.0)` | One-sided modified z-score: (s - median) / (1.4826 * MAD) > k. |

---
[← nupyml.active](active.md) · [Home](../index.md) · [nupyml.autograd →](autograd.md)
