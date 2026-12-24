"""Ordering points to identify the clustering structure."""
import heapq
import warnings

import numpy as np
from scipy.spatial import cKDTree
from ..base import BaseEstimator, ClusterMixin, TransformerMixin, check_is_fitted
from ..utils import check_array, check_random_state


# as scikit-learn: distances that differ only by rounding are equal
_DECIMALS = np.finfo(np.float64).precision


def _distances(rows, point):
    """One formula for core and pair distances, so that equal ones are equal in bits."""
    return np.sqrt(((rows - point) ** 2).sum(axis=-1))


def _steep_area(steep, opposite, start, min_samples):
    """The last steep point of the area that starts at ``start``.

    The area ends at a step the other way, or after more than ``min_samples`` points
    in a row that are not steep.
    """
    end, flat = start, 0
    for i in range(start, len(steep)):
        if steep[i]:
            end, flat = i, 0
        elif opposite[i]:
            break
        else:
            flat += 1
            if flat > min_samples:
                break
    return end


def _xi_clusters(plot, predecessor, ordering, xi, min_samples, min_cluster_size,
                 predecessor_correction):
    """The ``(first, last)`` positions in the ordering of each cluster, small ones first.

    Figure 19 of Ankerst et al. (1999), with the two corrections of scikit-learn: a
    steep down point has ``r[i] * (1 - xi) >= r[i + 1]``, and the right end of a
    cluster moves in while its reachability is above that of the left end.
    """
    r = np.append(plot, np.inf)         # closes a cluster that runs to the end
    keep = np.float64(1.0) - xi
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = r[:-1] / r[1:]
        down, up = ratio >= 1 / keep, ratio <= keep
    downward, upward = ratio > 1, ratio < 1

    clusters, areas = [], []            # areas: steep down [start, end, max in between]
    index, between = 0, 0.0
    for i in np.flatnonzero(down | up):
        if i < index:
            continue
        between = max(between, r[index:i + 1].max())
        areas = [] if np.isinf(between) else [
            [start, end, max(mib, between)] for start, end, mib in areas
            if between <= r[start] * keep]
        if down[i]:
            end = _steep_area(down, upward, i, min_samples)
            areas.append([i, end, 0.0])
        else:
            end = _steep_area(up, downward, i, min_samples)
        index = end + 1
        between = r[index]
        if down[i]:
            continue

        found = []
        for start, down_end, mib in areas:
            first, last = start, end
            if r[last + 1] * keep < mib:
                continue
            if r[start] * keep >= r[last + 1]:          # the left side is higher
                while r[first + 1] > r[last + 1] and first < down_end:
                    first += 1
            elif r[last + 1] * keep >= r[start]:        # the right side is higher
                while r[last - 1] > r[start] and last > i:
                    last -= 1
            if predecessor_correction:
                # the last point must be reached from a point of the cluster
                while (first < last and r[first] <= r[last]
                       and predecessor[last] not in ordering[first:last]):
                    last -= 1
                if first >= last:
                    continue
            if last - first + 1 >= min_cluster_size and first <= down_end and last >= i:
                found.append((first, last))
        clusters += found[::-1]
    return clusters


class OPTICS(BaseEstimator, ClusterMixin):
    """Order the points by reachability, and cut clusters out of that plot.

    Ankerst, Breunig, Kriegel and Sander (1999). The core distance of a point is the
    distance to its ``min_samples``-th neighbour, itself counted. The ordering takes
    next the point that is nearest, by reachability, to the points that it holds, and
    among equals the one of the lowest row, as scikit-learn does.

    With ``cluster_method="xi"``, a cluster lies between a steep fall and a steep
    rise of the reachability: a step by a factor of at least ``1 / (1 - xi)``. A
    cluster has at least ``min_cluster_size`` points, and clusters can lie inside one
    another. ``labels_`` takes the smallest ones. ``predecessor_correction`` removes
    from the end of a cluster the points that no point of the cluster reached.
    ``eps`` has no effect there, and a ``UserWarning`` says so.

    With ``cluster_method="dbscan"``, the labels are those of DBSCAN at radius
    ``eps``, border points aside. With ``eps=None``, the radius is the 90th
    percentile of the finite reachabilities. ``xi``, ``min_cluster_size`` and
    ``predecessor_correction`` have no effect there; a ``UserWarning`` says so for a
    value that is not the default.

    ``min_cluster_size`` is a number of points, or a float up to 1 for a fraction of
    the rows, and defaults to ``min_samples``.

    Attributes
    ----------
    ordering_, reachability_, core_distances_, predecessor_ : arrays
    labels_ : array
        -1 for noise.
    cluster_hierarchy_ : array of shape (n_clusters, 2)
        With "xi": the first and last position in ``ordering_`` of each cluster.
    """

    min_cluster_size = None             # a saved model can lack these two
    predecessor_correction = True

    def __init__(self, min_samples=5, max_eps=np.inf, xi=0.05,
                 cluster_method="xi", eps=None, min_cluster_size=None,
                 predecessor_correction=True):
        self.min_samples = min_samples
        self.max_eps = max_eps
        self.xi = xi
        self.cluster_method = cluster_method
        self.eps = eps
        self.min_cluster_size = min_cluster_size
        self.predecessor_correction = predecessor_correction

    def _check_cut(self):
        if self.cluster_method not in ("xi", "dbscan"):
            raise ValueError(f"cluster_method must be 'xi' or 'dbscan', "
                             f"got {self.cluster_method!r}")
        if not 0 <= self.xi <= 1:
            raise ValueError(f"xi must be in [0, 1], got {self.xi}")
        size = self.min_cluster_size
        if size is not None and not (size >= 2 or isinstance(size, float) and 0 <= size <= 1):
            raise ValueError(f"min_cluster_size must be at least 2, or a fraction "
                             f"up to 1, got {size}")
        if self.eps is not None and self.eps > self.max_eps:
            raise ValueError(f"eps = {self.eps} must not be above max_eps = {self.max_eps}")

    def _warn_unused(self):
        """A parameter of the other cut has no effect; only a value not the default shows."""
        if self.cluster_method == "xi" and self.eps is not None:
            warnings.warn('eps has no effect with cluster_method="xi"; '
                          'set cluster_method="dbscan" to cut at eps',
                          UserWarning, stacklevel=3)
        if self.cluster_method == "dbscan":
            unused = [name for name, given in (
                ("xi", self.xi != 0.05),
                ("min_cluster_size", self.min_cluster_size is not None),
                ("predecessor_correction", not self.predecessor_correction)) if given]
            if unused:
                warnings.warn(f'{", ".join(unused)}: no effect with cluster_method='
                              f'"dbscan"; set cluster_method="xi"',
                              UserWarning, stacklevel=3)

    def fit(self, X, y=None):
        X = check_array(X)
        self._check_cut()
        self._warn_unused()
        n = len(X)
        tree = cKDTree(X)
        k = min(self.min_samples, n)
        core_distances = np.zeros(n)
        if k > 1:
            _, near = tree.query(X, k=k)
            core_distances = _distances(X[near], X[:, None]).max(axis=1)
        core_distances = np.around(core_distances, _DECIMALS)
        core_distances[core_distances > self.max_eps] = np.inf

        reachability = np.full(n, np.inf)
        predecessor = np.full(n, -1)
        processed = np.zeros(n, dtype=bool)
        ordering = np.empty(n, dtype=int)
        heap, unreached = [], 0         # (reachability, row), and the lowest row left
        for position in range(n):
            while heap and processed[heap[0][1]]:
                heapq.heappop(heap)
            if heap:
                i = heapq.heappop(heap)[1]
            else:                       # no row left has a finite reachability
                while processed[unreached]:
                    unreached += 1
                i = unreached
            processed[i] = True
            ordering[position] = i
            if not np.isfinite(core_distances[i]):
                continue
            if np.isinf(self.max_eps):
                near = np.flatnonzero(~processed)
            else:
                near = np.asarray(tree.query_ball_point(X[i], self.max_eps), dtype=int)
                near = near[~processed[near]]
            new = np.maximum(_distances(X[near], X[i]), core_distances[i])
            new = np.around(new, _DECIMALS)
            better = new < reachability[near]
            near, new = near[better], new[better]
            reachability[near] = new
            predecessor[near] = i
            for entry in zip(new.tolist(), near.tolist()):
                heapq.heappush(heap, entry)
        self.ordering_ = ordering
        self.reachability_ = reachability
        self.core_distances_ = core_distances
        self.predecessor_ = predecessor
        if self.cluster_method == "xi":
            self._cut_xi()
        else:
            self._cut_dbscan()
        return self

    def _cut_xi(self):
        ordering, n = self.ordering_, len(self.ordering_)
        size = self.min_cluster_size
        if size is None:
            size = self.min_samples
        elif isinstance(size, float) and size <= 1:
            size = max(2, int(size * n))
        clusters = _xi_clusters(
            self.reachability_[ordering], self.predecessor_[ordering], ordering,
            self.xi, self.min_samples, size, self.predecessor_correction)
        labels = np.full(n, -1)         # by position in the ordering
        found = 0
        for first, last in clusters:    # a cluster that holds a smaller one gets no label
            if (labels[first:last + 1] == -1).all():
                labels[first:last + 1] = found
                found += 1
        self.labels_ = np.empty(n, dtype=int)
        self.labels_[ordering] = labels
        self.cluster_hierarchy_ = np.asarray(clusters, dtype=int).reshape(-1, 2)

    def _cut_dbscan(self):
        eps = self.eps
        if eps is None:
            finite = self.reachability_[np.isfinite(self.reachability_)]
            eps = np.percentile(finite, 90) if finite.size else 1.0
        order = self.ordering_
        far = self.reachability_ > eps
        core = self.core_distances_ <= eps
        labels = np.empty(len(order), dtype=int)
        labels[order] = np.cumsum((far & core)[order]) - 1
        labels[far & ~core] = -1
        self.labels_ = labels


__all__ = ["OPTICS"]
