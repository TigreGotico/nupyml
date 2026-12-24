"""Confident learning: find the rows whose label is probably wrong.

Northcutt, Jiang and Chuang (2021), "Confident Learning: Estimating
Uncertainty in Dataset Labels", Journal of Artificial Intelligence Research 70
(first version arXiv:1911.00068, 2019).

The functions take the given labels ``y`` and ``proba``, the class
probabilities that a model gives each row when it did NOT train on that row
(use cross-validation). Column ``k`` of ``proba`` is the k-th class of ``y`` in
sorted order, the order of ``predict_proba``. Use them to clean a labelled data
set before training. They assume that the chance of a wrong label depends on
the true class only, and they are no better than ``proba``.

A class counts as confident for a row when its probability reaches the mean
probability that the rows labelled with that class give it. The confident
joint counts rows by (given label, confident class).

Choices where the paper is silent or gives two forms:

* A row with two or more confident classes goes to the class with the largest
  probability of ALL classes (Algorithm 1 and the text). Equation 1 takes the
  largest among the confident classes only.
* A tie for the largest probability goes to the given label, so a model that
  cannot separate the classes flags nothing.
* A pruning count that is not a whole number is rounded half to even. Rows
  with equal scores are taken in row order.
* A probability less than 1e-6 below a threshold reaches it. The float mean
  has a rounding error that changes with the order of the rows, and a
  probability equal to the exact mean must always reach it.
"""
import numpy as np

from ..utils import check_array, column_or_1d

_METHODS = ("confident_joint", "argmax", "prune_by_class",
            "prune_by_noise_rate", "both")
_TOLERANCE = 1e-6


def _check(y, proba):
    """Return the labels as column indices and the validated probabilities."""
    y = column_or_1d(y)
    proba = check_array(proba)
    if len(y) != len(proba):
        raise ValueError(f"y has {len(y)} rows and proba has {len(proba)}")
    if len(y) == 0:
        raise ValueError("y is empty")
    if y.dtype.kind == "f" and not np.isfinite(y).all():
        raise ValueError("y contains NaN or infinity")
    classes, labels = np.unique(y, return_inverse=True)
    n_classes = proba.shape[1]
    if n_classes < 2 or len(classes) != n_classes:
        raise ValueError(
            f"proba needs one column for each of at least two classes of y; "
            f"got {n_classes} columns and {len(classes)} classes"
        )
    # The tolerance admits the rounding of float32 softmax outputs.
    if (proba.min() < 0 or proba.max() > 1
            or np.abs(proba.sum(axis=1) - 1).max() > 1e-4):
        raise ValueError("each row of proba must be probabilities that sum to 1")
    return labels, proba


def _argmax_prefer_given(labels, proba):
    given = proba[np.arange(len(labels)), labels]
    return np.where(given == proba.max(axis=1), labels, proba.argmax(axis=1))


def _count(labels, proba):
    """The confident joint (Algorithm 1) and each row's confident class, or -1."""
    n_classes = proba.shape[1]
    thresholds = np.array([proba[labels == k, k].mean() for k in range(n_classes)])
    confident = proba >= thresholds - _TOLERANCE
    n_confident = confident.sum(axis=1)
    guess = np.where(n_confident > 1, _argmax_prefer_given(labels, proba),
                     confident.argmax(axis=1))
    guess[n_confident == 0] = -1
    joint = np.zeros((n_classes, n_classes), dtype=np.int64)
    counted = guess >= 0
    np.add.at(joint, (labels[counted], guess[counted]), 1)
    return joint, guess


def _calibrate(joint, labels):
    """Scale each row of the confident joint to the number of rows of its class."""
    # No row of the joint is empty: the row of class k that gives k the most
    # always reaches the threshold of k, so it is counted.
    # The whole-number product comes first, so a result that ends in .5 is exact.
    return joint * np.bincount(labels)[:, None] / joint.sum(axis=1, keepdims=True)


def confident_joint(y, proba):
    """Count rows by given label (row) and confident class (column).

    Returns an integer matrix of shape ``(n_classes, n_classes)``. A row of
    data that reaches no threshold is not counted.
    """
    return _count(*_check(y, proba))[0]


def label_noise_joint(y, proba):
    """Estimate the joint distribution of given and true labels.

    Entry ``[i, j]`` is the estimated share of rows with given label ``i`` and
    true label ``j``. The matrix sums to 1, and row ``i`` sums to the share of
    label ``i`` in ``y``.
    """
    labels, proba = _check(y, proba)
    return _calibrate(_count(labels, proba)[0], labels) / len(labels)


def label_quality_margin(y, proba):
    """The probability of the given label minus the largest other probability.

    The value is between -1 and 1. A low value marks a suspicious row; sort by
    it to review the worst rows first.
    """
    labels, proba = _check(y, proba)
    rows = np.arange(len(labels))
    others = proba.copy()
    others[rows, labels] = -np.inf
    return proba[rows, labels] - others.max(axis=1)


def find_label_issues(y, proba, method="confident_joint"):
    """Mark the rows whose given label is probably wrong.

    Returns a boolean array with one entry for each row. ``method`` is one of
    the five methods of section 3.2 of the paper:

    * ``"confident_joint"`` (the paper's default): rows whose confident class
      is not their label.
    * ``"argmax"``: rows whose most probable class is not their label. This is
      the baseline of the paper; it suffers from class imbalance.
    * ``"prune_by_class"``: in each class, as many rows as the estimated number
      of errors, lowest probability of the label first.
    * ``"prune_by_noise_rate"``: for each pair (given ``i``, true ``j``), as
      many rows of label ``i`` as the estimate, largest ``p[j] - p[i]`` first.
    * ``"both"``: rows that the two pruning methods both mark.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    labels, proba = _check(y, proba)
    if method == "argmax":
        return _argmax_prefer_given(labels, proba) != labels
    joint, guess = _count(labels, proba)
    if method == "confident_joint":
        return (guess >= 0) & (guess != labels)

    errors = _calibrate(joint, labels)          # n times the estimated joint
    np.fill_diagonal(errors, 0.0)
    counted = joint.sum(axis=1)
    class_errors = (counted - joint.diagonal()) * np.bincount(labels) / counted
    by_class = np.zeros(len(labels), dtype=bool)
    by_noise_rate = np.zeros(len(labels), dtype=bool)
    for i in range(len(errors)):
        rows = np.flatnonzero(labels == i)
        lowest = np.argsort(proba[rows, i], kind="stable")
        by_class[rows[lowest[:int(np.rint(class_errors[i]))]]] = True
        for j in np.flatnonzero(errors[i]):
            margin = proba[rows, j] - proba[rows, i]
            largest = np.argsort(-margin, kind="stable")
            by_noise_rate[rows[largest[:int(np.rint(errors[i, j]))]]] = True
    if method == "prune_by_class":
        return by_class
    if method == "prune_by_noise_rate":
        return by_noise_rate
    return by_class & by_noise_rate
