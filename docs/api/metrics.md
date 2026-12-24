# nupyml.metrics
<!-- agent-hint
covers: public classes and functions of nupyml.metrics, with signatures
source: nupyml/metrics/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `accuracy_score` | function | `(y_true, y_pred, sample_weight=None)` |  |
| `adjusted_rand_score` | function | `(labels_true, labels_pred)` |  |
| `average_precision_score` | function | `(y_true, y_score)` | Area under the precision-recall curve. The right AUC under imbalance. |
| `balanced_accuracy_score` | function | `(y_true, y_pred)` |  |
| `brier_score_loss` | function | `(y_true, y_proba, pos_label=None)` | Mean squared error of predicted probabilities. LOWER is better. |
| `calibration_curve` | function | `(y_true, y_proba, n_bins=5, strategy='uniform')` | Are the predicted probabilities honest? |
| `calinski_harabasz_score` | function | `(X, labels)` |  |
| `chunk_f1` | function | `(y_true, y_pred)` | Precision, recall and F1 over whole chunks (names, phrases). |
| `classification_report` | function | `(y_true, y_pred, labels=None, digits=2, zero_division=0.0)` | Precision, recall, F1 and support of each class, as text. |
| `cohen_kappa_score` | function | `(y1, y2)` |  |
| `completeness_score` | function | `(labels_true, labels_pred)` |  |
| `confusion_matrix` | function | `(y_true, y_pred, labels=None, sample_weight=None)` |  |
| `davies_bouldin_score` | function | `(X, labels)` |  |
| `dcg_score` | function | `(y_true, y_score, k=None, ignore_ties=False)` | Discounted cumulative gain: relevance summed down the ranking, less at each rank. |
| `det_curve` | function | `(y_true, y_score)` | Miss rate against false-alarm rate, at every threshold. |
| `equal_error_rate` | function | `(y_true, y_score)` | The error rate at which false alarms and misses are equally frequent. |
| `explained_variance_score` | function | `(y_true, y_pred)` |  |
| `f1_score` | function | `(y_true, y_pred, average='binary', labels=None, sample_weight=None, zero_division=0.0)` | The harmonic mean of precision and recall. |
| `fleiss_kappa` | function | `(table)` | Fleiss' kappa: chance-corrected agreement of a fixed number of raters. |
| `fowlkes_mallows_score` | function | `(labels_true, labels_pred)` |  |
| `hinge_loss` | function | `(y_true, pred_decision)` |  |
| `homogeneity_score` | function | `(labels_true, labels_pred)` |  |
| `krippendorff_alpha` | function | `(ratings, level='nominal')` | Krippendorff's alpha: agreement with any number of raters and gaps. |
| `log_loss` | function | `(y_true, y_proba, labels=None, eps=1e-15, sample_weight=None)` |  |
| `matthews_corrcoef` | function | `(y_true, y_pred)` | Correlation between predictions and truth, in [-1, +1]. |
| `max_error` | function | `(y_true, y_pred)` |  |
| `mean_absolute_error` | function | `(y_true, y_pred, sample_weight=None)` |  |
| `mean_absolute_percentage_error` | function | `(y_true, y_pred)` |  |
| `mean_gamma_deviance` | function | `(y_true, y_pred)` |  |
| `mean_pinball_loss` | function | `(y_true, y_pred, alpha=0.5)` |  |
| `mean_poisson_deviance` | function | `(y_true, y_pred)` |  |
| `mean_squared_error` | function | `(y_true, y_pred, squared=True, sample_weight=None)` |  |
| `median_absolute_error` | function | `(y_true, y_pred)` |  |
| `mutual_info_score` | function | `(labels_true, labels_pred)` |  |
| `ndcg_score` | function | `(y_true, y_score, k=None, ignore_ties=False)` | DCG of each row divided by the DCG of its best order, then the mean of the rows. |
| `normalized_mutual_info_score` | function | `(labels_true, labels_pred)` | Shared information between two labellings, scaled to [0, 1]. |
| `pk` | function | `(reference, hypothesis, k=None)` | Beeferman's P_k segmentation error, from 0 (equal) to 1. |
| `precision_recall_curve` | function | `(y_true, y_score)` |  |
| `precision_score` | function | `(y_true, y_pred, average='binary', labels=None, sample_weight=None, zero_division=0.0)` | The fraction of the predictions of a class that are right. |
| `r2_score` | function | `(y_true, y_pred, sample_weight=None)` | Coefficient of determination: 1 - (residual SS) / (total SS). |
| `recall_score` | function | `(y_true, y_pred, average='binary', labels=None, sample_weight=None, zero_division=0.0)` | The fraction of the samples of a class that are found. |
| `roc_auc_score` | function | `(y_true, y_score)` |  |
| `roc_curve` | function | `(y_true, y_score)` | True-positive rate against false-positive rate, at every threshold. |
| `root_mean_squared_error` | function | `(y_true, y_pred)` |  |
| `si_sdr` | function | `(reference, estimate, zero_mean=True)` | Scale-invariant signal-to-distortion ratio in decibels. |
| `silhouette_score` | function | `(X, labels)` | How well each point sits in its cluster, with no ground truth needed. |
| `top_k_accuracy_score` | function | `(y_true, y_score, k=2, labels=None)` | The share of samples whose class is among the ``k`` classes of highest score. |
| `v_measure_score` | function | `(labels_true, labels_pred, beta=1.0)` |  |
| `window_diff` | function | `(reference, hypothesis, k=None)` | WindowDiff segmentation error, from 0 (equal) to 1. |

---
[← nupyml.metric_learning](metric_learning.md) · [Home](../index.md) · [nupyml.mixture →](mixture.md)
