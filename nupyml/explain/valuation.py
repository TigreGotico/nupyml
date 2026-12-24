"""Data valuation: how much each training row is worth to a model."""
import numbers

import numpy as np
from scipy.spatial.distance import cdist

from ..utils import check_X_y

# Distances held in memory at once: test rows are taken in blocks of this size.
_BLOCK_ENTRIES = 1_000_000


def knn_shapley(X_train, y_train, X_test, y_test, n_neighbors=5):
    """Exact Shapley value of each training row for a k-nearest-neighbour model.

    Jia, Dao, Wang, Hubis, Gurel, Li, Zhang, Spanos and Song (2019),
    "Efficient Task-Specific Data Valuation for Nearest Neighbor Algorithms",
    Theorem 1.

    The rows of the training set are the players of a game. A subset of rows is
    worth the number of its ``k`` nearest rows to a test point that carry the
    label of that point, divided by ``k``. The empty set is worth 0. The value
    of a row is its Shapley value in this game, averaged over the test rows. A
    low or negative value points to a row with a wrong label.

    The exact value needs one sort of the training rows for each test row, and
    no model is fitted.

    A subset of fewer than ``k`` rows is still divided by ``k``. Wang and Jia
    (2023), "A Note on 'Efficient Task-Specific Data Valuation for Nearest
    Neighbor Algorithms'", propose to divide by the size of the subset; this
    function does not. The paper gives the farthest row ``1 / N`` of its match,
    which holds only for ``N >= k`` rows; this function uses ``1 / max(k, N)``,
    the form of that note, so ``k`` can exceed the number of rows.

    The distance is Euclidean. Of two training rows at the same distance, the
    earlier one is the nearer. Scale rows to unit length for the order of the
    cosine distance.

    Parameters
    ----------
    X_train : array-like or sparse of shape (n_train, n_features)
        The rows to value. Sparse input is expanded to a dense array.
    y_train : array-like of shape (n_train,)
        Their class labels.
    X_test : array-like or sparse of shape (n_test, n_features)
        Held-out rows with trusted labels.
    y_test : array-like of shape (n_test,)
        Their class labels, of the same type as ``y_train``.
    n_neighbors : int, default 5
        ``k`` of the classifier.

    Returns
    -------
    ndarray of shape (n_train,)
        The values. Their sum is the mean, over the test rows, of the fraction
        of the ``k`` neighbours that carry the right label.
    """
    X_train, y_train = check_X_y(X_train, y_train, accept_sparse="dense")
    X_test, y_test = check_X_y(X_test, y_test, accept_sparse="dense")
    if not len(X_train) or not len(X_test):
        raise ValueError("knn_shapley needs at least one training row and one test row")
    if not isinstance(n_neighbors, numbers.Integral) or n_neighbors < 1:
        raise ValueError(f"n_neighbors must be a positive integer, got {n_neighbors!r}")

    n_train = len(X_train)
    divisor = np.maximum(n_neighbors, np.arange(1, n_train + 1))
    block = max(1, _BLOCK_ENTRIES // n_train)
    total = np.zeros(n_train)
    for start in range(0, len(X_test), block):
        stop = start + block
        order = np.argsort(cdist(X_test[start:stop], X_train, "sqeuclidean"),
                           axis=1, kind="stable")
        match = (y_train[order] == y_test[start:stop, None]).astype(float)
        # value(i) - value(i + 1), nearest first; the row past the last is 0
        step = -np.diff(match, axis=1, append=0.0) / divisor
        ranked = np.cumsum(step[:, ::-1], axis=1)[:, ::-1]
        np.add.at(total, order, ranked)
    return total / len(X_test)
