"""The share of samples whose class is among the k highest scores."""
import numpy as np
from ..utils import column_or_1d


def top_k_accuracy_score(y_true, y_score, k=2, labels=None):
    """The share of samples whose class is among the ``k`` classes of highest score.

    ``y_score`` has one column for each class, in the order of ``labels`` (by
    default the sorted classes of ``y_true``). Of equal scores, the class with
    the higher column number comes first, as in scikit-learn. So a model that
    gives each class the same score is right for the samples of the last ``k``
    classes only.
    """
    y_true = column_or_1d(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    if np.isnan(y_score).any():
        raise ValueError("y_score contains NaN")
    if labels is None:
        labels = np.unique(y_true)
    labels = np.asarray(labels)
    idx = np.searchsorted(labels, y_true)
    topk = np.argsort(y_score, axis=1, kind="stable")[:, ::-1][:, :k]
    return float(np.mean([i in row for i, row in zip(idx, topk)]))


__all__ = ["top_k_accuracy_score"]
