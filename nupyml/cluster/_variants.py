"""Clustering variants for the cases plain k-means cannot handle.

K-means assumes three things that are often false: that a cluster centre is the
MEAN of its members (fails for non-numeric data), that clusters are round blobs
of similar size, and that every point belongs fully to exactly one cluster. Each
class here relaxes one of those.
"""
import numpy as np
from scipy.spatial.distance import cdist

from ..base import BaseEstimator, ClusterMixin, check_is_fitted
from ..utils import _check_count, check_array, check_random_state


class KMedoids(BaseEstimator, ClusterMixin):
    """Like k-means, but each centre is an ACTUAL data point (a medoid).

    WHY IT MATTERS
    --------------
    K-means represents a cluster by its mean, which requires the data to live in a
    space where averaging makes sense -- and to be Euclidean. K-medoids drops
    both requirements: the centre is the member that minimises total distance to
    the others, so it works with ANY dissimilarity between two rows (``metric`` is a
    scipy name or a function, and need not be a metric) and never invents an
    impossible "average" point.

    The second payoff is ROBUSTNESS. A mean is dragged by outliers; a medoid,
    being a real central point, is not -- one wild value cannot move it. K-medoids
    is to k-means as the median is to the mean.

    THE SEARCH
    ----------
    The best set of medoids has the least total distance from each point to its
    nearest medoid. ``method="pam"`` is Partitioning Around Medoids (Kaufman &
    Rousseeuw, 1987), in two phases:

    * BUILD adds one medoid at a time, each time the point that lowers the total
      most. There is no random start.
    * SWAP tries each exchange of a medoid with another point, makes the best one,
      and stops when none lowers the total.

    ``method="alternate"`` works like k-means from random medoids: assign the points,
    then move each medoid to the most central member of its cluster. It is faster and
    stops at worse solutions, because a medoid never leaves its cluster.

    Both need all ``n * n`` distances, which is the cost of the generality. SWAP looks
    at all exchanges in one pass over them (FastPAM1: Schubert & Rousseeuw, 2021).
    ``max_iter`` limits the exchanges or the moves; only "alternate" uses
    ``random_state``.
    """

    method = "alternate"      # for a model that was saved before the parameter existed

    def __init__(self, n_clusters=8, metric="euclidean", max_iter=300,
                 random_state=None, method="pam"):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.random_state = random_state
        self.method = method

    def fit(self, X, y=None):
        X = check_array(X)
        if self.n_clusters > len(X):
            raise ValueError(f"n_clusters={self.n_clusters} is more than the "
                             f"{len(X)} samples")
        if self.method not in ("pam", "alternate"):
            raise ValueError(f"method must be 'pam' or 'alternate', not {self.method!r}")
        D = cdist(X, X, metric=self.metric)         # any metric, precomputed once
        medoids = self._swap(D, self._build(D)) if self.method == "pam" \
            else self._alternate(D)
        self.medoid_indices_ = medoids
        self.cluster_centers_ = X[medoids]
        self.labels_ = np.argmin(D[:, medoids], axis=1)
        self.inertia_ = float(D[np.arange(len(X)), medoids[self.labels_]].sum())
        return self

    def _build(self, D):
        medoids = []
        nearest = np.full(len(D), np.inf)           # distance to the nearest medoid
        for _ in range(self.n_clusters):
            total = np.minimum(D, nearest[:, None]).sum(axis=0)
            total[medoids] = np.inf
            medoids.append(np.argmin(total))
            nearest = np.minimum(nearest, D[:, medoids[-1]])
        return np.array(medoids)

    def _swap(self, D, medoids):
        points = np.arange(len(D))
        for _ in range(self.max_iter):
            d = D[:, medoids]
            label = np.argmin(d, axis=1)
            first = d[points, label]
            d[points, label] = np.inf
            second = d.min(axis=1)
            # with point h as a new medoid, each point pays at most `first`, or at
            # most `second` when the medoid that leaves is its own
            stays = np.minimum(D, first[:, None])
            extra = np.minimum(D, second[:, None]) - stays
            total = stays.sum(axis=0) + np.array(
                [extra[label == i].sum(axis=0) for i in range(len(medoids))])
            i, h = np.unravel_index(np.argmin(total), total.shape)
            if total[i, h] >= first.sum() * (1 - 1e-12):     # no gain beyond rounding
                break
            medoids[i] = h
        return medoids

    def _alternate(self, D):
        rng = check_random_state(self.random_state)
        medoids = rng.choice(len(D), self.n_clusters, replace=False)
        for _ in range(self.max_iter):
            labels = np.argmin(D[:, medoids], axis=1)
            new_medoids = medoids.copy()
            for c in range(self.n_clusters):
                members = np.where(labels == c)[0]
                if len(members) == 0:
                    continue
                # the medoid is the member with the least total distance to the
                # rest of its cluster -- a real point, not a computed centre
                costs = D[np.ix_(members, members)].sum(axis=1)
                new_medoids[c] = members[np.argmin(costs)]
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids
        return medoids

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_")
        D = cdist(check_array(X), self.cluster_centers_, metric=self.metric)
        return np.argmin(D, axis=1)


class KModes(BaseEstimator, ClusterMixin):
    """K-means for CATEGORICAL data: modes, not means, and matching, not distance.

    WHY K-MEANS CANNOT DO THIS
    --------------------------
    Categorical features -- colour, country, blood type -- have no meaningful
    average ("the mean of red and blue"?) and no meaningful Euclidean distance
    (one-hot encoding then k-means invents both, badly). K-modes replaces the two
    Euclidean assumptions with categorical ones:

    * DISSIMILARITY is the count of features that DIFFER (the Hamming distance) --
      how many attributes two points disagree on.
    * a cluster's CENTRE is its MODE -- the most frequent value of each feature
      among its members, which is a real, sensible categorical prototype.

    Everything else is k-means unchanged: assign to the nearest mode, recompute
    modes, repeat. It is the right tool the moment the data is labels rather than
    numbers.

    Huang (1998).
    """

    def __init__(self, n_clusters=8, max_iter=100, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state

    def _dissim(self, X, centers):
        # mismatch count: for each point-centre pair, how many features differ
        return np.array([[np.sum(x != c) for c in centers] for x in X])

    def fit(self, X, y=None):
        X = np.asarray(X)
        rng = check_random_state(self.random_state)
        centers = X[rng.choice(len(X), self.n_clusters, replace=False)].copy()

        for _ in range(self.max_iter):
            labels = np.argmin(self._dissim(X, centers), axis=1)
            new_centers = centers.copy()
            for c in range(self.n_clusters):
                members = X[labels == c]
                if len(members) == 0:
                    continue
                # the mode of each feature: the most common category among members
                for f in range(X.shape[1]):
                    vals, counts = np.unique(members[:, f], return_counts=True)
                    new_centers[c, f] = vals[np.argmax(counts)]
            if np.array_equal(new_centers, centers):
                break
            centers = new_centers

        self.cluster_centers_ = centers
        self.labels_ = np.argmin(self._dissim(X, centers), axis=1)
        return self

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_")
        return np.argmin(self._dissim(np.asarray(X), self.cluster_centers_), axis=1)


class FuzzyCMeans(BaseEstimator, ClusterMixin):
    """Soft clustering: each point belongs to every cluster, by degree.

    THE RELAXATION
    --------------
    K-means makes a HARD assignment -- each point is wholly in one cluster. But a
    point sitting between two clusters is genuinely ambiguous, and forcing it into
    one throws that information away. Fuzzy c-means gives each point a MEMBERSHIP
    in [0, 1] to every cluster, summing to 1 -- "70% cluster A, 30% cluster B".

    The centres become WEIGHTED means (by membership), and memberships update from
    inverse distances, alternating like k-means. A point near a centre gets high
    membership there; a point equidistant from two splits evenly. The hard
    assignment falls out as the special case where one membership goes to 1.

    THE FUZZINESS KNOB
    ------------------
    ``m > 1`` controls how soft the clustering is. As ``m -> 1`` memberships
    sharpen toward hard 0/1 (recovering k-means); larger ``m`` makes them fuzzier,
    until at large ``m`` every point belongs equally to everything. ``m = 2`` is
    the standard. This softness is exactly what makes it useful for data with no
    crisp boundaries -- gene expression, image segmentation -- where a hard label
    would be a fiction.

    Dunn (1973); Bezdek (1981).
    """

    def __init__(self, n_clusters=8, m=2.0, max_iter=150, tol=1e-4,
                 random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y=None):
        _check_count(self.max_iter, "max_iter")
        X = check_array(X)
        rng = check_random_state(self.random_state)
        n = len(X)
        # random memberships, normalised so each point's row sums to 1
        U = rng.uniform(size=(n, self.n_clusters))
        U /= U.sum(axis=1, keepdims=True)

        for _ in range(self.max_iter):
            Um = U ** self.m
            # centres are membership-weighted means -- soft version of k-means'
            centers = (Um.T @ X) / Um.sum(axis=0)[:, None]
            D = cdist(X, centers) + 1e-12
            # update memberships from inverse distances; the exponent is the
            # fuzzifier m, and it is what tunes hard-vs-soft
            power = 2.0 / (self.m - 1)
            U_new = 1.0 / np.array([[np.sum((D[i, c] / D[i, :]) ** power)
                                     for c in range(self.n_clusters)]
                                    for i in range(n)])
            if np.max(np.abs(U_new - U)) < self.tol:
                U = U_new
                break
            U = U_new

        self.cluster_centers_ = centers
        self.membership_ = U
        self.labels_ = np.argmax(U, axis=1)         # the hard label, if wanted
        return self

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_")
        D = cdist(check_array(X), self.cluster_centers_)
        return np.argmin(D, axis=1)


__all__ = ["KMedoids", "KModes", "FuzzyCMeans"]
