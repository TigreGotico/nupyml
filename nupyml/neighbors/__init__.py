"""Nearest neighbours: predict by looking up similar examples.

THE LAZIEST POSSIBLE MODEL
--------------------------
There is no training. ``fit`` stores the data; all the work happens at predict
time, when the k closest training points vote (classification) or average
(regression). The "model" IS the dataset.

That makes it non-parametric in the strict sense: the decision boundary can be
arbitrarily complicated, because it is never summarised into parameters. With
k=1 the training error is exactly zero -- every point is its own neighbour --
which tells you nothing about generalisation. k controls the smoothing: small k
is a jagged, low-bias, high-variance boundary; large k averages over a wide
neighbourhood and eventually predicts the global majority.

WHAT IT COSTS
-------------
* Prediction is O(n) per query in the worst case; a KD-tree cuts that to
  O(log n) in low dimensions, which is why ``cKDTree`` is used here.
* A KD-tree needs dense coordinates and splits on Euclidean geometry. For a
  sparse ``X`` and for the cosine distance, the search compares each query with
  each training point, from one sparse matrix product.
* The whole training set must be kept.
* Distance is meaningless unless features are scaled. A feature measured in
  metres will dominate one measured in kilometres, purely through units.

THE CURSE OF DIMENSIONALITY
---------------------------
This is the real limit, and it is worse than it sounds. As dimensions grow,
volume grows exponentially, so any fixed number of samples becomes hopelessly
sparse -- and the distances between points CONCENTRATE: the nearest and
farthest neighbours end up almost equidistant. Once that happens "nearest"
carries no information, and kNN degrades to guessing while looking like it is
working. KD-trees degrade to brute force at the same time, for the same reason.

Reducing the dimension first (``nupyml.decomposition``) is often what makes kNN
viable at all.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from ..base import (BaseEstimator, ClassifierMixin, RegressorMixin,
                    DensityMixin, check_is_fitted)
from ..preprocessing import LabelEncoder
from ..utils import _check_count, check_X_y, check_array
from ..utils._sparse import row_blocks
from ._brute import _BruteForce
from ._extreme import LARGE, SMALL, distances, extreme_rows, keep_within, largest, repair


def _build_index(X, metric):
    """A KD-tree for dense Euclidean data, brute force for all other data."""
    if metric not in ("euclidean", "cosine"):
        raise ValueError(f"Unknown metric: {metric!r}. Use 'euclidean' or 'cosine'")
    if metric == "euclidean" and not sp.issparse(X):
        return cKDTree(X)
    return _BruteForce(X, metric)


def _query_blocks(index, X):
    """``X`` in parts that ``index`` takes: a KD-tree needs dense queries."""
    if isinstance(index, cKDTree) and sp.issparse(X):
        return [X[rows].toarray() for rows in row_blocks(*X.shape)]
    return [X]


def _box_size(tree):
    """The largest absolute value of the training data; a KD-tree stores its box."""
    return max(largest(tree.mins), largest(tree.maxes))


def _k_nearest(index, X, k):
    _check_count(k, "n_neighbors")
    if k > index.n:
        raise ValueError(f"Expected n_neighbors <= n_samples_fit, but "
                         f"n_neighbors = {k}, n_samples_fit = {index.n}")
    tree = isinstance(index, cKDTree)
    found = []
    for part in _query_blocks(index, X):
        with np.errstate(over="ignore", invalid="ignore"):     # ``repair`` handles it
            dist, idx = index.query(part, k=k)
        dist, idx = dist.reshape(-1, k), idx.reshape(-1, k)
        if tree or index.metric == "euclidean":
            repair(index.data if tree else index.X, part, dist, idx)
        found.append((dist, idx))
    return tuple(np.concatenate(part) for part in zip(*found))


class _KNeighborsBase(BaseEstimator):
    metric = "euclidean"        # a saved model can lack it

    def __init__(self, n_neighbors=5, weights="uniform", metric="euclidean"):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

    def _weights_for(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            # 1 / d overflows below 1e-308; only the ratios in a row count
            tiny = dist.min(axis=1) < 1e-300
            dist = np.where(tiny[:, None], dist * 2.0 ** 100, dist) if tiny.any() else dist
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            # exact matches get all the weight
            inf = np.isinf(w)
            rows = inf.any(axis=1)
            w[rows] = inf[rows].astype(float)
            return w
        raise ValueError(f"Unknown weights: {self.weights!r}")

    def kneighbors(self, X, n_neighbors=None):
        check_is_fitted(self, "_tree")
        X = check_array(X, accept_sparse=True)
        return _k_nearest(self._tree, X, self.n_neighbors if n_neighbors is None else n_neighbors)


class KNeighborsClassifier(_KNeighborsBase, ClassifierMixin):
    """Classify by majority vote among the k nearest training points.

    ``weights="uniform"`` gives every neighbour an equal vote.
    ``weights="distance"`` weights by ``1/d``, so closer neighbours count more
    -- which also means an exact match dominates completely (its weight is
    infinite, handled explicitly), and is why distance weighting reproduces the
    training labels perfectly.

    ``metric`` is "euclidean" or "cosine". The cosine distance ignores the
    length of a row, so a short and a long text on one subject are close.
    """

    def fit(self, X, y):
        _check_count(self.n_neighbors, "n_neighbors")
        X, y = check_X_y(X, y, accept_sparse=True)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        self._y = self._le.transform(y)
        self._tree = _build_index(X, self.metric)
        return self

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        w = self._weights_for(dist)
        k = len(self.classes_)
        proba = np.zeros((len(idx), k))
        labels = self._y[idx]
        for c in range(k):
            proba[:, c] = np.where(labels == c, w, 0.0).sum(axis=1)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNeighborsRegressor(_KNeighborsBase, RegressorMixin):
    """Predict the mean target of the k nearest training points.

    ``weights`` and ``metric`` are the same as in ``KNeighborsClassifier``.
    """

    def fit(self, X, y):
        _check_count(self.n_neighbors, "n_neighbors")
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse=True)
        self._y = y
        self._tree = _build_index(X, self.metric)
        return self

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        w = self._weights_for(dist)
        return (self._y[idx] * w).sum(axis=1) / w.sum(axis=1)


class NearestNeighbors(BaseEstimator):
    """Look up the training points that are nearest to a query.

    Without a query, each training point gets its nearest OTHER points.
    ``metric`` is "euclidean" or "cosine". ``radius`` is in the units of the
    metric.
    """

    metric = "euclidean"        # a saved model can lack it

    def __init__(self, n_neighbors=5, radius=1.0, metric="euclidean"):
        self.n_neighbors = n_neighbors
        self.radius = radius
        self.metric = metric

    def fit(self, X, y=None):
        if self.n_neighbors is not None:     # the size can come with the query
            _check_count(self.n_neighbors, "n_neighbors")
        self._X = check_array(X, accept_sparse=True)
        self._tree = _build_index(self._X, self.metric)
        return self

    def kneighbors(self, X=None, n_neighbors=None):
        check_is_fitted(self, "_tree")
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        _check_count(k, "n_neighbors")
        if X is not None:
            return _k_nearest(self._tree, check_array(X, accept_sparse=True), k)
        dist, idx = _k_nearest(self._tree, self._X, k + 1)
        # with equal rows, a point is not always the first of its neighbours
        other = idx != np.arange(len(idx))[:, None]
        other[other.all(axis=1), 0] = False
        return dist[other].reshape(-1, k), idx[other].reshape(-1, k)

    def radius_neighbors(self, X=None, radius=None):
        check_is_fitted(self, "_tree")
        r = self.radius if radius is None else radius
        Xq = self._X if X is None else check_array(X, accept_sparse=True)
        if self.metric == "euclidean":
            # the KD-tree refuses values whose squares overflow; for brute force
            # they are at an infinite distance, outside a usual radius
            tree = isinstance(self._tree, cKDTree)
            if not 0 <= r < LARGE or tree and _box_size(self._tree) > LARGE:
                return self._within(Xq, r)
            if tree and largest(Xq) > LARGE:
                large = extreme_rows(Xq)
                usual = iter(self._search_radius(Xq[~large], r))
                return [self._within(Xq[[i]], r)[0] if large[i] else next(usual)
                        for i in range(len(large))]
        return self._search_radius(Xq, r)

    def _search_radius(self, Xq, r):
        # a radius of 0, or close to it: search a safe radius, then cut
        small = self.metric == "euclidean" and 0 <= r <= SMALL
        with np.errstate(over="ignore", invalid="ignore"):
            found = [np.asarray(i, dtype=int) for part in _query_blocks(self._tree, Xq)
                     for i in self._tree.query_ball_point(part, SMALL if small else r)]
        return keep_within(self._X, Xq, found, r) if small else found

    def _within(self, Xq, r):
        """The rows within ``r``, for a radius or values too large for the usual search."""
        return [np.flatnonzero(distances(self._X, Xq[[i]]) <= r) for i in range(Xq.shape[0])]


class KernelDensity(BaseEstimator, DensityMixin):
    """Estimate a probability density without assuming its shape.

    A histogram estimates a density but is blocky and depends on where the bin
    edges happen to fall. Kernel density estimation fixes both by putting a
    small smooth bump (the kernel) on top of EVERY data point and adding them
    up. The result is smooth and shift-invariant.

    ``bandwidth`` is the whole game -- far more important than which kernel is
    used. Too small and the estimate is a spike per sample (fitting noise); too
    large and every feature of the distribution is smoothed into one blob. It is
    the same bias-variance dial as k in kNN, and the same as ``bandwidth`` in
    MeanShift, which is really this density's modes.

    Being a density estimate rather than a classifier, it supports ``sample``:
    pick a training point at random, then jitter it by the kernel.
    """

    def __init__(self, bandwidth=1.0, kernel="gaussian"):
        self.bandwidth = bandwidth
        self.kernel = kernel

    def fit(self, X, y=None):
        self._X = check_array(X)
        self._tree = cKDTree(self._X)
        return self

    def score_samples(self, X):
        check_is_fitted(self, "_tree")
        X = check_array(X)
        n, d = self._X.shape
        h = self.bandwidth
        if self.kernel == "gaussian":
            # exact: log mean of gaussian kernels
            diff = X[:, None, :] - self._X[None, :, :]
            sq = (diff ** 2).sum(axis=-1) / (2 * h * h)
            log_norm = -0.5 * d * np.log(2 * np.pi * h * h)
            return logsumexp(-sq, axis=1) + log_norm - np.log(n)
        if self.kernel == "tophat":
            import math
            counts = np.array([len(i) for i in self._tree.query_ball_point(X, h)])
            log_vol = ((d / 2) * np.log(np.pi) + d * np.log(h)
                       - math.lgamma(d / 2 + 1))
            with np.errstate(divide="ignore"):
                return np.log(counts / n) - log_vol
        raise ValueError(f"Unknown kernel: {self.kernel!r}")

    def score(self, X, y=None):
        return float(self.score_samples(X).sum())

    def sample(self, n_samples=1, random_state=None):
        from ..utils import check_random_state
        check_is_fitted(self, "_tree")
        rng = check_random_state(random_state)
        idx = rng.randint(0, len(self._X), size=n_samples)
        if self.kernel != "gaussian":
            raise NotImplementedError("sampling implemented for gaussian kernel")
        return self._X[idx] + rng.normal(scale=self.bandwidth,
                                         size=(n_samples, self._X.shape[1]))


from ._centroid import NearestCentroid, RadiusNeighborsClassifier  # noqa: E402
from ._hyperdimensional import HyperdimensionalClassifier  # noqa: E402
from ._kdtree import KDTree  # noqa: E402
from ._knn_density import KNNDensity  # noqa: E402

from ._lvq import LVQClassifier, GLVQClassifier  # noqa: E402

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor", "NearestNeighbors",
           "KernelDensity", "NearestCentroid", "RadiusNeighborsClassifier",
           "KDTree", "KNNDensity",
           "LVQClassifier", "GLVQClassifier",
           "HyperdimensionalClassifier"]
