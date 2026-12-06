# Anomaly, Outlier & Drift Detection

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.anomaly` — tested in `test/test_anomaly2.py`

- `HBOS` — Histogram-Based Outlier Score: rare bins, summed across features.
- `ECOD` — Empirical-CDF Outlier Detection: how deep in the tails does the point sit?
- `COPOD` — Copula-based outlier detection: the tail idea, combined more carefully.
- `KNN` — k-nearest-neighbour outlier score: distance to the k-th neighbour.
- `CBLOF` — Cluster-Based Local Outlier Factor: cluster, then score by cluster.
- `ABOD` — Angle-Based Outlier Detection: outliers see their neighbours from one side.
- `LODA` — Lightweight On-line Detector of Anomalies (Pevný, 2016).
- `FeatureBaggingDetector` — Ensemble a base detector over random FEATURE subsets (Lazarevic, 2005).
- `HalfSpaceTrees` — Half-space trees: isolation by random axis-aligned splits, scored by MASS.
- `MahalanobisDetector` — Distance to the centre in the metric of the data's covariance.
- `PCAReconstructionDetector` — Anomaly = how badly PCA (fit on the data) RECONSTRUCTS the point.
- `threshold_iqr` — Tukey's rule: outliers are scores above Q3 + k*IQR.
- `threshold_mad` — Robust z-score via the median absolute deviation: |s - median| / MAD > k.
- `threshold_gesd` — Generalized ESD test: iteratively remove the most extreme score while a
- `ExtendedIsolationForest` — Isolation forest with OBLIQUE cuts instead of axis-parallel (Hariri, 2019).
- `IsolationKernel` — A similarity that ADAPTS to the data's density (Ting et al., 2018).
- `DeepSVDD` — Pack normal data into the SMALLEST ball in a learned space (Ruff, 2018).
- `energy_score` — Turn a classifier's logits into an OOD score (Liu et al., 2020).

## `nupyml.outlier` — tested in `test/test_outlier.py`

- `OutlierMixin` — see `outlier.OutlierMixin` docstring for parameters and behaviour.
- `IsolationForest` — Anomaly score from the average path length in random isolation trees.
- `LocalOutlierFactor` — Density ratio against the local neighborhood (Breunig et al. 2000).
- `OneClassSVM` — Schölkopf one-class SVM; the dual is a simplex-constrained QP.
- `EllipticEnvelope` — Gaussian ellipse fit with the Minimum Covariance Determinant estimator.
- `fit_predict` — see `outlier.fit_predict` docstring for parameters and behaviour.
- `fit` — see `outlier.fit` docstring for parameters and behaviour.
- `score_samples` — Higher (closer to 0) is more normal; sklearn's sign convention.
- `decision_function` — see `outlier.decision_function` docstring for parameters and behaviour.
- `predict` — -1 for outliers, 1 for inliers.
- `mahalanobis` — see `outlier.mahalanobis` docstring for parameters and behaviour.
- `obj` — see `outlier.obj` docstring for parameters and behaviour.

## `nupyml.drift` — tested in `test/test_anomaly_drift.py`

- `ADWIN` — ADaptive WINdowing: keep a window, split it where the means diverge.
- `DDM` — Drift Detection Method: watch a classifier's error rate rise.
- `EDDM` — Early Drift Detection Method: watch the SPACING between errors.
- `PageHinkley` — The Page-Hinkley test: a cumulative sum that trips on a sustained shift.
- `KSWIN` — Kolmogorov-Smirnov Windowing: distribution-free drift on window shape.

_Total public names on this page: 35._
