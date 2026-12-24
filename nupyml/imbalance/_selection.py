"""Instance selection: keep the training samples that nearest neighbours needs."""
import numpy as np
from scipy.spatial import cKDTree

from ..base import BaseEstimator
from ..utils import check_X_y


class CondensedNearestNeighbour(BaseEstimator):
    """Hart's condensed nearest neighbour rule (Hart, 1968).

    "The condensed nearest neighbor rule". Keep a subset from which the
    1-nearest-neighbour rule labels every training sample right. The first
    sample goes in the store; each sample that the store labels wrong is added;
    passes repeat until one adds nothing. It keeps the samples near the class
    borders, and noisy samples too, so edit noisy data first
    (``EditedNearestNeighbours``). The result depends on the order of the data
    and is not the smallest such subset. At equal distance the earlier row of the
    store wins. Equal rows with different labels cannot all be right; the store
    then keeps each one that disagrees with the first. All classes are condensed; the
    imbalanced-learn sampler of this name reduces only the large classes.

    ``fit_resample(X, y)`` returns the store; ``sample_indices_`` are its rows.
    """

    def fit(self, X, y):
        self.fit_resample(X, y)
        return self

    def fit_resample(self, X, y):
        X, y = check_X_y(X, y)
        store = np.zeros(len(y), dtype=bool)
        store[0] = True
        # nearest[i]: squared distance and label of the closest stored sample
        nearest = ((X - X[0]) ** 2).sum(axis=1)
        label = np.repeat(y[:1], len(y))
        owner = np.zeros(len(y), dtype=int)
        added = True
        while added:
            added = False
            for i in range(len(y)):
                if store[i] or label[i] == y[i]:
                    continue
                store[i] = added = True
                distance = ((X - X[i]) ** 2).sum(axis=1)
                # equal distances: the first row wins, as in a 1-NN on the store
                closer = (distance < nearest) | ((distance == nearest) & (i < owner))
                nearest[closer], label[closer], owner[closer] = distance[closer], y[i], i
        self.sample_indices_ = np.flatnonzero(store)
        return X[store], y[store]


class EditedNearestNeighbours(BaseEstimator):
    """Wilson's edited nearest neighbour rule (Wilson, 1972).

    "Asymptotic properties of nearest neighbor rules using edited data". Remove
    each sample whose ``n_neighbors`` nearest other samples, by majority vote,
    have another label. All samples are judged against the full data, then
    removed together. It smooths the class borders and removes wrong labels; a
    small class that lies inside a large one can lose all its samples. A tied
    vote goes to the first of the tied classes in sorted order.

    ``fit_resample(X, y)`` returns what is left; ``sample_indices_`` are its rows.
    """

    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.fit_resample(X, y)
        return self

    def fit_resample(self, X, y):
        X, y = check_X_y(X, y)
        k = self.n_neighbors
        if not 0 < k < len(y):
            raise ValueError(f"n_neighbors must be at least 1 and below the number of samples, "
                             f"got n_neighbors = {k} and {len(y)} samples")
        classes, y_idx = np.unique(y, return_inverse=True)
        _, found = cKDTree(X).query(X, k=k + 1)
        rows = np.arange(len(y))[:, None]
        # move the sample itself to the end, then drop the last column
        order = np.argsort(found == rows, axis=1, kind="stable")
        neighbours = np.take_along_axis(found, order, axis=1)[:, :k]
        votes = np.zeros((len(y), len(classes)))
        np.add.at(votes, (rows, y_idx[neighbours]), 1)
        keep = votes.argmax(axis=1) == y_idx
        self.sample_indices_ = np.flatnonzero(keep)
        return X[keep], y[keep]
