"""HDBSCAN: a density hierarchy, and the flat clustering that lives longest in it.

THE PROBLEM
-----------
DBSCAN needs one distance ``eps`` for the whole data set, so it cannot find a tight
group and a wide group together. A single cut through a dendrogram has the same limit.
HDBSCAN builds the clusterings of all distances at once and picks each cluster at the
distances where that cluster is stable.

THE STEPS
---------
1. **Mutual reachability.** ``max(core_i, core_j, d_ij)``, with ``core_i`` the distance
   to the ``min_samples``-th neighbour (the point counts itself). Sparse points move
   away from everything.
2. **Single linkage** on that distance, which is its minimum spanning tree in order.
3. **Condensed tree.** Walk down from the root with ``lambda = 1 / distance``. A split
   is real when two or more parts have ``min_cluster_size`` points. Otherwise the
   cluster continues in its one large part, and the small parts fall out of it.
4. **Excess of mass.** The stability of a cluster is the sum over its points of
   ``lambda_out - lambda_birth``. Choose the set of disjoint clusters with the largest
   total: from the leaves up, a cluster stays when it is at least as stable as the best
   choice below it.

The root is not a candidate, so data with no real split is all noise.

Campello, Moulavi & Sander (2013); McInnes & Healy (2017).
"""
import numpy as np
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import cdist, pdist
from ..base import BaseEstimator, ClusterMixin
from ..utils import _check_count, check_array


def _single_linkage(X, min_samples):
    """Single-linkage tree of the mutual-reachability distance.

    Core and pair distances come from the same scipy routine, so distances that are
    equal stay equal to the last bit and ties are exact.
    """
    n = len(X)
    k = min(min_samples, n)
    core = np.concatenate([np.partition(cdist(X[i:i + 512], X), k - 1, axis=1)[:, k - 1]
                           for i in range(0, n, 512)])
    reach = pdist(X)
    start = 0
    for i in range(n - 1):              # the condensed form holds the pairs (i, j > i)
        row = reach[start:start + n - 1 - i]
        np.maximum(row, core[i + 1:], out=row)
        np.maximum(row, core[i], out=row)
        start += n - 1 - i
    return sch.linkage(reach, method="single")


def _condense(Z, min_cluster_size):
    """Condensed tree: where and when each point and each cluster leaves its parent.

    Returns ``(point_cluster, point_lambda, parent, birth, size)``. Cluster 0 is the
    root, and a parent has a smaller number than its children. All merges at one
    distance are one split, so the result does not depend on the order of the rows.
    """
    n = len(Z) + 1
    children = Z[:, :2].astype(int)
    height = np.concatenate([np.full(n, -1.0), Z[:, 2]])     # -1: a point never splits
    count = np.concatenate([np.ones(n, int), Z[:, 3].astype(int)])
    leaves = sch.leaves_list(Z)                 # each node is a slice of this order
    first = np.zeros(2 * n - 1, int)

    point_cluster = np.zeros(n, int)
    point_lambda = np.zeros(n)
    parent, birth, size = [-1], [0.0], [n]
    stack = [(2 * n - 2, 0)]
    while stack:
        node, cluster = stack.pop()
        d = height[node]
        lam = 1.0 / d if d > 0 else np.inf
        parts, merges = [], [node]
        while merges:
            merge = merges.pop()
            left, right = children[merge - n]
            first[left] = first[merge]
            first[right] = first[merge] + count[left]
            for child in (left, right):
                (merges if height[child] == d else parts).append(child)
        large = [p for p in parts if count[p] >= min_cluster_size]
        for p in parts:
            if count[p] < min_cluster_size:
                points = leaves[first[p]:first[p] + count[p]]
                point_cluster[points] = cluster
                point_lambda[points] = lam
        if len(large) == 1:
            stack.append((large[0], cluster))
        else:
            for p in large:
                stack.append((p, len(parent)))
                parent.append(cluster)
                birth.append(lam)
                size.append(count[p])
    return point_cluster, point_lambda, np.array(parent), np.array(birth), np.array(size)


def _excess_of_mass(point_cluster, point_lambda, parent, birth, size):
    """For each cluster, the chosen cluster that holds it, or -1."""
    n_clusters = len(parent)
    stability = np.bincount(point_cluster, point_lambda - birth[point_cluster],
                            minlength=n_clusters)
    child = np.arange(1, n_clusters)
    np.add.at(stability, parent[child], (birth[child] - birth[parent[child]]) * size[child])

    below = np.zeros(n_clusters)        # the best total among the descendants
    stays = np.zeros(n_clusters, bool)
    for c in child[::-1]:
        stays[c] = stability[c] >= below[c] * (1 - 1e-12)      # equal up to rounding
        below[parent[c]] += max(stability[c], below[c])

    chosen = np.full(n_clusters, -1)
    for c in child:                     # the highest cluster that stays wins
        above = chosen[parent[c]]
        chosen[c] = above if above >= 0 else (c if stays[c] else -1)
    return chosen


class HDBSCAN(BaseEstimator, ClusterMixin):
    """Density clusters of different densities, chosen by their stability.

    ``min_cluster_size`` (at least 2) is the smallest group that counts as a cluster.
    ``min_samples`` sets the neighbour that gives the core distance, and defaults to
    ``min_cluster_size``.

    ``labels_`` numbers the clusters by their first row, with -1 for noise.
    ``probabilities_`` is the membership strength: the ``lambda`` at which the point
    leaves its cluster over the largest one in that cluster, and 0 for noise.
    ``linkage_matrix_`` is the single-linkage tree in the scipy format.

    Many pairs have the same mutual-reachability distance. All merges at one distance
    are one split here, so the result does not depend on the order of the rows.
    scikit-learn splits them one at a time, so its labels can differ from these.

    The fit takes ``O(n^2)`` time and memory for ``n (n - 1) / 2`` distances.
    """

    def __init__(self, min_cluster_size=5, min_samples=None):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples

    def fit(self, X, y=None):
        if self.min_samples is not None:
            _check_count(self.min_samples, "min_samples")
        X = check_array(X)
        if len(X) < 2:
            raise ValueError("HDBSCAN needs at least 2 samples")
        if self.min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2")
        Z = _single_linkage(X, self.min_cluster_size if self.min_samples is None
                            else self.min_samples)
        point_cluster, point_lambda, parent, birth, size = _condense(
            Z, self.min_cluster_size)
        cluster = _excess_of_mass(
            point_cluster, point_lambda, parent, birth, size)[point_cluster]
        member = cluster >= 0

        # the strength is relative to the end of the chosen cluster, not of the
        # clusters that it later splits into
        end = np.zeros(len(parent))
        np.maximum.at(end, point_cluster, point_lambda)
        np.maximum.at(end, parent[1:], birth[1:])
        strength = np.zeros(len(X))
        lam, end = point_lambda[member], end[cluster[member]]
        at_end = lam >= end             # also inf / inf, a cluster of equal points
        strength[member] = np.where(at_end, 1.0, lam / np.where(at_end, 1.0, end))

        _, first_row, code = np.unique(cluster[member], return_index=True,
                                       return_inverse=True)
        labels = np.full(len(X), -1)
        labels[member] = np.argsort(np.argsort(first_row))[code]
        self.labels_ = labels
        self.probabilities_ = strength
        self.linkage_matrix_ = Z
        return self


__all__ = ["HDBSCAN"]
