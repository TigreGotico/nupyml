"""Nearest-centroid classification and radius-based neighbours."""
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import check_X_y, check_array
from ..utils._sparse import canonical_csr, row_blocks, squared_norms, used_columns
from ._extreme import LARGE, SMALL, distances, extreme, largest, safe_rows

# The size of each centroid that a metric needs beside the products with it.
SPARSE_METRICS = {
    "euclidean": squared_norms,
    "cosine": lambda C: np.sqrt(squared_norms(C)),
    "cityblock": lambda C: np.abs(C).sum(axis=1),
}


class NearestCentroid(BaseEstimator, ClassifierMixin):
    """Represent each class by ONE point -- its centroid -- and classify by nearest.

    THE SIMPLEST DISTANCE CLASSIFIER
    --------------------------------
    Reduce each class to the mean of its members, then label a new point by which
    centroid is closest. No neighbours to store, no k to tune, one vector per
    class -- it is kNN's minimalist cousin, and it is exactly the decision rule of
    Gaussian LDA when the classes share a spherical covariance.

    WHERE IT WORKS AND WHERE IT FAILS
    ---------------------------------
    Because a class is a single point, it assumes each class is a roughly convex,
    unimodal blob. That holds surprisingly often for high-dimensional data (it is
    the "Rocchio" text classifier), and it is fast and robust when it does. It
    fails hard when a class is multi-modal or wraps around another -- two
    well-separated clusters of the same class average to a centroid sitting between
    them, in the wrong region entirely. Knowing that failure mode is the point of
    seeing it next to kNN.

    THE SHRINKAGE OPTION
    --------------------
    ``shrink_threshold`` shrinks each class centroid toward the overall centroid,
    zeroing the features where the class barely differs from the mean. This does
    feature selection FOR FREE -- noisy features that do not separate the classes
    are removed -- and is the "nearest shrunken centroid" method used for gene
    expression, where most genes are irrelevant.

    ``metric`` is any metric of ``scipy.spatial.distance.cdist``. A sparse ``X``
    works with "euclidean", "cosine" and "cityblock". For the cosine, a row of
    zeros is at distance 1 from each centroid, and so takes the first class.

    Tibshirani et al. (2002).
    """

    _sizes = None           # a saved model can lack it

    def __init__(self, metric="euclidean", shrink_threshold=None):
        self.metric = metric
        self.shrink_threshold = shrink_threshold

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse=True)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)

        if sp.issparse(X):
            self._check_sparse_metric()
            X = canonical_csr(X)
            member = sp.csr_array((np.ones(len(y)), (y_idx, np.arange(len(y)))),
                                  shape=(len(self.classes_), len(y)))
            self.centroids_ = ((member @ X).toarray()
                               / np.bincount(y_idx)[:, None])
        else:
            self.centroids_ = np.array([X[y_idx == c].mean(axis=0)
                                        for c in range(len(self.classes_))])
        if self.shrink_threshold is not None:
            self._shrink(X, y_idx)
        size = SPARSE_METRICS.get(self.metric)
        self._sizes = size(self.centroids_) if size else None
        return self

    def _check_sparse_metric(self):
        if self.metric not in SPARSE_METRICS:
            raise ValueError(f"metric={self.metric!r} needs a dense X. A sparse X "
                             f"works with {', '.join(SPARSE_METRICS)}")

    def _shrink(self, X, y_idx):
        """Shrink each centroid toward the global one, thresholding small
        deviations to zero -- nearest shrunken centroids."""
        n = X.shape[0]
        value = largest(X)
        unit = np.ldexp(1.0, -np.frexp(value)[1]) if value > LARGE else 1.0
        if unit != 1.0:         # the squares of the spread would overflow
            X = X * unit
        if sp.issparse(X):
            overall = X.sum(axis=0) / n
            # each stored value, and then the zeros of each column
            square = np.bincount(X.indices, (X.data - overall[X.indices]) ** 2,
                                 minlength=X.shape[1])
            zeros = n - np.bincount(X.indices, minlength=X.shape[1])
            std = np.sqrt((square + zeros * overall ** 2) / n)
        else:
            overall = X.mean(axis=0)
            std = X.std(axis=0)
        overall, within_std = overall / unit, std / unit + 1e-8
        for c in range(len(self.classes_)):
            nc = np.sum(y_idx == c)
            # standardised deviation of the class centroid from the global one
            dev = (self.centroids_[c] - overall) / (within_std / np.sqrt(nc))
            # soft-threshold: features where the class barely differs are zeroed
            dev = np.sign(dev) * np.maximum(np.abs(dev) - self.shrink_threshold, 0)
            self.centroids_[c] = overall + dev * within_std / np.sqrt(nc)

    def predict(self, X):
        check_is_fitted(self, "centroids_")
        X = check_array(X, accept_sparse=True)
        if sp.issparse(X):
            self._check_sparse_metric()
            X = canonical_csr(X)
        centroids = self.centroids_
        if self.metric in ("euclidean", "cosine") and (extreme(X) or extreme(centroids)):
            if self.metric == "euclidean":
                d = [distances(centroids, X[[i]]) for i in range(X.shape[0])]
                return self.classes_[np.argmin(d, axis=1)]
            X, centroids = safe_rows(X), safe_rows(centroids)
            X = X.toarray() if sp.issparse(X) else X
        elif sp.issparse(X):
            return self.classes_[self._nearest_sparse(X)]
        d = cdist(X, centroids, metric=self.metric)
        if self.metric == "cosine":
            d[np.isnan(d)] = 1.0        # a row of zeros has no direction
        return self.classes_[np.argmin(d, axis=1)]

    def _nearest_sparse(self, X):
        """The nearest centroid, from the stored values of ``X`` only.

        A term that is equal for all centroids, such as ``|x|``, drops out.
        """
        sizes = self._sizes
        if sizes is None:
            sizes = SPARSE_METRICS[self.metric](self.centroids_)
        longest = np.diff(X.indptr).max(initial=0)
        nearest = [np.empty(0, dtype=np.intp)]
        for rows in row_blocks(X.shape[0], longest * len(sizes)):
            x, centroids = used_columns(X[rows], self.centroids_)
            if self.metric == "euclidean":      # |x - c|^2 - |x|^2
                d = sizes - 2.0 * (x @ centroids)
            elif self.metric == "cosine":
                d = -(x @ centroids) / np.where(sizes > 0, sizes, 1.0)
            else:                               # each value replaces one |0 - c|
                at = centroids[x.indices]
                change = np.abs(x.data[:, None] - at) - np.abs(at)
                stored = sp.csr_array((np.ones(x.nnz), np.arange(x.nnz), x.indptr),
                                      shape=(x.shape[0], x.nnz))
                d = sizes + stored @ change
            nearest.append(np.argmin(d, axis=1))
        return np.concatenate(nearest)


class RadiusNeighborsClassifier(BaseEstimator, ClassifierMixin):
    """Classify by ALL neighbours within a fixed RADIUS, not a fixed count.

    THE DIFFERENCE FROM kNN
    -----------------------
    kNN always uses exactly ``k`` neighbours, however near or far. In a dense
    region those k are all close and trustworthy; in a sparse region they may be
    far away and irrelevant, yet kNN uses them anyway. RadiusNeighbors instead
    uses EVERY point within ``radius`` -- many votes in dense regions, few (or
    none) in sparse ones.

    That adapts the neighbourhood to the local density, which is more honest where
    density varies wildly. The price is the failure mode kNN cannot have: a query
    in an empty region may have NO neighbours within the radius, and then there is
    nothing to vote -- ``outlier_label`` decides what to do, and choosing the
    radius is genuinely harder than choosing k because it lives in the data's
    units, not its counts.
    """

    def __init__(self, radius=1.0, outlier_label=None, metric="euclidean"):
        self.radius = radius
        self.outlier_label = outlier_label
        self.metric = metric

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        self._X = X
        self._y = self._le.transform(y)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X)
        train = self._X
        if self.metric == "euclidean" and (not SMALL < self.radius < LARGE
                                           or largest(X) > LARGE or largest(train) > LARGE):
            d = np.array([distances(train, X[[i]]) for i in range(len(X))])
        else:
            if self.metric == "cosine":
                X, train = safe_rows(X), safe_rows(train)
            d = cdist(X, train, metric=self.metric)
        out = np.empty(len(X), dtype=int)
        for i in range(len(X)):
            within = np.where(d[i] <= self.radius)[0]
            if len(within) == 0:
                # the empty-neighbourhood case radius search must handle
                if self.outlier_label is None:
                    out[i] = np.bincount(self._y).argmax()   # fall back to prior
                else:
                    out[i] = self._le.transform([self.outlier_label])[0]
            else:
                out[i] = np.bincount(self._y[within]).argmax()
        return self.classes_[out]


__all__ = ["NearestCentroid", "RadiusNeighborsClassifier"]
