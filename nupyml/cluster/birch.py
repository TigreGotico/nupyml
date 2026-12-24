"""BIRCH: summarise the rows in a clustering feature tree, then cluster the summaries."""
import numpy as np
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import cdist
from ..base import BaseEstimator, ClusterMixin, TransformerMixin, check_is_fitted
from ..utils import check_array

# A node is a dict, so that ``nupyml.save`` can write the tree. The first ``size``
# rows of its arrays are its entries, at most ``limit`` of them. An entry is
# ``(n, mean, ss)``: the rows, their mean, and the sum of their squared distances to
# that mean. ``child`` is None in a leaf, else one node for each entry.


def _node(n_features, limit, leaf):
    return {"size": 0, "limit": limit, "n": np.zeros(1), "mean": np.zeros((1, n_features)),
            "ss": np.zeros(1), "child": None if leaf else []}


def _put(node, i, n, mean, ss):
    """A new entry at position ``i``; the later entries move up."""
    size = node["size"]
    for name, value in (("n", n), ("mean", mean), ("ss", ss)):
        if size == len(node[name]):     # twice the room, so a node holds what it uses
            node[name] = np.concatenate([node[name], np.empty_like(node[name])])
        node[name][i + 1:size + 1] = node[name][i:size]
        node[name][i] = value
    node["size"] = size + 1


def _summary(node):
    """The one entry that stands for all entries of ``node``."""
    size = node["size"]
    n, mean = node["n"][:size], node["mean"][:size]
    total = n.sum()
    # relative to the first mean, which keeps precision far from 0
    centre = mean[0] + n @ (mean - mean[0]) / total
    ss = node["ss"][:size].sum() + n @ ((mean - centre) ** 2).sum(axis=1)
    return total, centre, ss


def _split(node):
    """Two nodes, seeded by the two entries whose means are farthest apart."""
    size = node["size"]
    mean = node["mean"][:size]
    distance = cdist(mean, mean)
    first, second = np.unravel_index(distance.argmax(), distance.shape)
    closer = distance[first] < distance[second]
    closer[first] = True
    halves = []
    for take in (closer, ~closer):
        half = _node(mean.shape[1], node["limit"], node["child"] is None)
        half["size"] = int(take.sum())
        for name in ("n", "mean", "ss"):
            half[name] = node[name][:size][take]
        if node["child"] is not None:
            half["child"] = [child for child, t in zip(node["child"], take) if t]
        halves.append(half)
    return halves


def _insert(node, x, threshold):
    """Add the row ``x`` below ``node``. Return two nodes when ``node`` must split."""
    size = node["size"]
    if size:
        away = node["mean"][:size] - x
        distance = np.einsum("ij,ij->i", away, away)
        i = int(distance.argmin())
        n = node["n"][i]
        # the entry with x added to it
        ss = node["ss"][i] + n / (n + 1) * distance[i]
        if node["child"] is None:
            fits = ss <= threshold * threshold * (n + 1)    # the radius is sqrt(ss / n)
            halves = None
        else:
            halves = _insert(node["child"][i], x, threshold)
            fits = halves is None
        if fits:
            node["n"][i] = n + 1
            node["mean"][i] -= away[i] / (n + 1)
            node["ss"][i] = ss
            return None
    if size and node["child"] is not None:
        node["child"][i:i + 1] = halves
        node["n"][i], node["mean"][i], node["ss"][i] = _summary(halves[0])
        _put(node, i + 1, *_summary(halves[1]))
    else:
        _put(node, size, 1, x, 0.0)
    return _split(node) if node["size"] > node["limit"] else None


def _leaf_entries(node):
    """``(counts, means)`` of each leaf, from left to right."""
    if node["child"] is None:
        yield node["n"][:node["size"]], node["mean"][:node["size"]]
    else:
        for child in node["child"]:
            yield from _leaf_entries(child)


class Birch(BaseEstimator, ClusterMixin, TransformerMixin):
    """Cluster the rows through a tree of clustering features, in one pass.

    Zhang, Ramakrishnan and Livny (1996). Each row goes down the tree to the entry
    with the nearest mean. The leaf entry takes the row when the radius of the merged
    entry, the root mean squared distance of its rows to their mean, is at most
    ``threshold``. Else the row starts a new entry. A node with more than
    ``branching_factor`` entries splits: its two farthest entries seed two nodes. The
    means of the leaf entries are the sub-clusters.

    An entry holds the count, the mean and the sum of squared distances to the mean,
    after BETULA (Lang and Schubert, 2020), with one sum for all features. The paper
    of 1996 holds the linear sum and the squared sum, and their difference loses all
    precision for rows far from 0.

    The tree depends on the order of the rows. The rebuild with a larger threshold,
    the outlier step and the refinement passes of the paper are not here. Where the
    distances of a row to two entries are equal, as in integer data, scikit-learn can
    take the other entry. A small ``branching_factor`` can give a tree of hundreds of
    levels; Python can then reach its recursion limit in ``fit``, in a copy or in
    ``nupyml.save``.

    Parameters
    ----------
    threshold : float
        The largest radius of a leaf entry.
    branching_factor : int
        The largest number of entries of a node, leaf or inner. At least 2.
    n_clusters : int or None
        The sub-cluster means go into this number of groups by Ward linkage. With
        None, or with no more sub-clusters than this, each sub-cluster is a group.

    Attributes
    ----------
    root_ : dict
        The tree.
    subcluster_centers_, subcluster_counts_, subcluster_labels_ : arrays
        The leaf entries from left to right: mean, number of rows, group.
    labels_ : array
        The group of the nearest sub-cluster mean, for each row of the last call.
    """

    def __init__(self, threshold=0.5, branching_factor=50, n_clusters=3):
        self.threshold = threshold
        self.branching_factor = branching_factor
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        return self._grow(check_array(X), None)

    def partial_fit(self, X=None, y=None):
        """Add the rows of ``X`` to the tree, then group the sub-clusters again.

        With no ``X``, only group them again, for a new ``n_clusters``; ``labels_``
        stays. A tree keeps the ``branching_factor`` that it started with.
        """
        if X is None:
            check_is_fitted(self, "subcluster_centers_")
            self._group()
            return self
        X = check_array(X)
        root = getattr(self, "root_", None)
        if root is None and hasattr(self, "subcluster_centers_"):
            raise ValueError("this model was saved without its tree; call fit")
        if root is not None and X.shape[1] != root["mean"].shape[1]:
            raise ValueError(f"X has {X.shape[1]} features, but Birch was fitted with "
                             f"{root['mean'].shape[1]}")
        return self._grow(X, root)

    def _grow(self, X, root):
        if not self.threshold >= 0:
            raise ValueError(f"threshold must be at least 0, got {self.threshold}")
        if not self.branching_factor >= 2:
            raise ValueError(f"branching_factor must be at least 2, "
                             f"got {self.branching_factor}")
        if root is None:
            if len(X) == 0:
                raise ValueError("X has no rows")
            root = _node(X.shape[1], self.branching_factor, leaf=True)
        for x in X:
            halves = _insert(root, x, self.threshold)
            if halves is not None:
                root = _node(X.shape[1], root["limit"], leaf=False)
                root["child"] = list(halves)
                for i, half in enumerate(halves):
                    _put(root, i, *_summary(half))
        self.root_ = root
        counts, means = zip(*_leaf_entries(root))
        self.subcluster_counts_ = np.concatenate(counts).astype(int)
        self.subcluster_centers_ = np.concatenate(means)
        self._group()
        self.n_features_in_ = X.shape[1]
        self.labels_ = self.predict(X)
        return self

    def _group(self):
        n_subclusters = len(self.subcluster_centers_)
        if self.n_clusters is not None and n_subclusters > self.n_clusters:
            Z = sch.linkage(self.subcluster_centers_, method="ward")
            self.subcluster_labels_ = sch.fcluster(
                Z, t=self.n_clusters, criterion="maxclust") - 1
        else:
            self.subcluster_labels_ = np.arange(n_subclusters)

    def predict(self, X):
        check_is_fitted(self, "subcluster_centers_")
        X = check_array(X)
        centres = self.subcluster_centers_
        block = max(1, 2 ** 22 // len(centres))     # about 4e6 distances at a time
        nearest = np.concatenate([cdist(X[i:i + block], centres).argmin(axis=1)
                                  for i in range(0, max(len(X), 1), block)])
        return self.subcluster_labels_[nearest]

    def transform(self, X):
        check_is_fitted(self, "subcluster_centers_")
        return cdist(check_array(X), self.subcluster_centers_)


__all__ = ["Birch"]
