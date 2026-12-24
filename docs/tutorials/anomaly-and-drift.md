# Anomaly detection and drift
<!-- agent-hint
covers: the anomaly, outlier and drift packages: detectors, out-of-distribution scores, rejectors and stream drift tests
source: nupyml/anomaly/, nupyml/drift/, nupyml/outlier/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: text-and-topics.md
-->

`anomaly` scores how unusual a point is. `drift` asks whether the distribution of a stream has changed. The `outlier` package holds the scikit-learn style detectors that [neighbours, naive Bayes and Gaussian processes](neighbors-bayes-gp.md) lists.

## Example

```python
import numpy as np
from nupyml.anomaly import HBOS

rng = np.random.RandomState(0)
X = np.vstack([rng.normal(size=(200, 2)), [[8.0, 8.0]]])
scores = HBOS().fit(X).decision_function(X)
print(int(scores.argmax()))
# 200
```

## Detectors

| Class | Idea |
| :--- | :--- |
| `HBOS` | Histogram of each feature |
| `ECOD`, `COPOD` | Tails of the empirical CDF |
| `KNN` | Distance to the neighbours |
| `CBLOF` | Cluster based. It finds clustered anomalies that `KNN` misses |
| `ABOD` | Angle based. It is stable in high dimensions |
| `LODA` | Ensemble of random one-dimensional projections |
| `FeatureBaggingDetector` | Subspace ensemble |
| `HalfSpaceTrees` | Mass in random splits |
| `MahalanobisDetector`, `PCAReconstructionDetector` | Distance in the covariance geometry, and reconstruction error |

For out-of-distribution detection, `anomaly` adds `ExtendedIsolationForest` (oblique cuts), `IsolationKernel` (data-dependent similarity), `DeepSVDD` (a learned smallest ball for one class) and `energy_score` (a post-hoc score from the logits of a classifier). The functions `threshold_iqr`, `threshold_mad` and `threshold_gesd` turn scores into labels.

## Rejectors

A rejector tells a classifier when to refuse. A higher `score_samples` means that the input is more trustworthy.

| Class | Score |
| :--- | :--- |
| `ChowRejector`, `MaxSoftmaxRejector` | The largest class probability |
| `SelectiveRejector` | The same, with a limit that bounds the error rate of the accepted input |
| `TrustScoreRejector` | The distance to the nearest other class over the distance to the predicted class |
| `MahalanobisRejector` | The distance to the nearest class mean |
| `DeepKNNRejector` | The distance to the k-th nearest training sample |

`selective_threshold` gives the limit of `SelectiveRejector` for confidences that you have already, and `binomial_risk_bound` gives the bound on one error rate. [Estimators](../02-estimators.md#classifiers-for-little-data-online-learning-and-refusal) has an example, and [Which algorithm for which task](which-algorithm.md#refuse-an-input) helps with the choice.

## Concept drift

| Class | Detects |
| :--- | :--- |
| `ADWIN` | A change in the mean, by adaptive windowing |
| `DDM`, `EDDM` | A change in the error rate, and in the gap between errors |
| `PageHinkley` | A mean shift, by a cumulative sum |
| `KSWIN` | A change in distribution, by a Kolmogorov-Smirnov test. It catches variance shifts |
| `FOCuS` | A mean shift of any size, up or down, by the exact likelihood ratio over all change times |

Each detector answers "has the distribution changed" for a different kind of change.

`FOCuS` needs no window and no size of change. It needs the standard deviation of the noise (`std`), and it takes the mean before the change (`mean`) when you know it. `changepoint_` is the index of the first value after the change. Choose `threshold` on data with no change. The source is Romano, Eckley, Fearnhead and Rigaill, "Fast online changepoint detection via functional pruning CUSUM statistics" (arXiv 2110.08205).

```python
import numpy as np
from nupyml.drift import FOCuS

rng = np.random.default_rng(0)
stream = rng.normal(size=600)
stream[400:] += 1.0                      # the noise floor rises

detector = FOCuS(threshold=15.0, std=1.0)
for i, value in enumerate(stream):
    if detector.update(value).drift_detected_:
        print(i, detector.changepoint_)  # the alarm, the start of the change
        break
# 428 400
```

---
[← Probabilistic graphical models and hidden Markov models](graphical-models.md) · [Home](../index.md) · [Text, topics and language models →](text-and-topics.md)
