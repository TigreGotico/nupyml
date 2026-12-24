"""Naive Bayes with one more parent for each feature: TAN and AODE.

Both are models of categorical features. A column of whole numbers is a column
of category codes: two equal numbers are the same category, and a category
that ``fit`` did not see carries no evidence. A column with any other number is
continuous: it is cut into ``n_bins`` bins of equal frequency, as the papers
discretise continuous data before they learn. A value that fills more than
one bin, such as the zeros of a sparse column, gets a bin of its own.
"""
import numpy as np
from scipy.special import logsumexp

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_X_y, check_array


class _CategoricalModel(BaseEstimator, ClassifierMixin):
    def _fit_codes(self, X, y):
        """Codes of each column, and the classes. Returns ``(codes, y_idx)``."""
        X, y = check_X_y(X, y, accept_sparse="dense")
        if len(X) == 0:
            raise ValueError("X has no rows")
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.bin_edges_ = [None if (column == np.round(column)).all()
                           else self._cut(column) for column in X.T]
        binned = self._bin(X)
        self.categories_ = [np.unique(column) for column in binned.T]
        for j, known in enumerate(self.categories_):
            if len(known) > self.max_categories:
                raise ValueError(
                    f"column {j} has {len(known)} whole numbers as categories, above "
                    f"max_categories={self.max_categories}: this model takes "
                    "categorical input, so bin a numeric column first")
        return self._encode(binned), y_idx

    def _cut(self, column):
        """Lower limits of the bins above the first one."""
        edges = np.quantile(column, np.arange(1, self.n_bins) / self.n_bins)
        # a repeated edge is a very frequent value: close its bin just above it
        repeated = edges[1:][edges[1:] == edges[:-1]]
        return np.unique(np.r_[edges, np.nextafter(repeated, np.inf)])

    def _bin(self, X):
        """Continuous columns as bin numbers; categorical columns unchanged."""
        X = X.copy()
        for j, edges in enumerate(self.bin_edges_):
            if edges is not None:
                X[:, j] = np.searchsorted(edges, X[:, j], side="right")
        return X

    def _encode(self, X):
        """Position of each value in ``categories_``, -1 where unseen."""
        codes = np.empty(X.shape, dtype=np.int64)
        for j, known in enumerate(self.categories_):
            at = np.minimum(np.searchsorted(known, X[:, j]), len(known) - 1)
            codes[:, j] = np.where(known[at] == X[:, j], at, -1)
        return codes

    def _check_codes(self, X):
        check_is_fitted(self, "categories_")
        X = check_array(X, accept_sparse="dense")
        if X.shape[1] != len(self.categories_):
            raise ValueError(f"X has {X.shape[1]} features, the model has "
                             f"{len(self.categories_)}")
        return self._encode(self._bin(X))

    def predict_proba(self, X):
        joint = self._joint_log_likelihood(X)
        return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))

    def predict(self, X):
        joint = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(joint, axis=1)]


def _maximum_spanning_tree(weights):
    """Parent of each node in a heaviest spanning tree rooted at node 0 (Prim)."""
    d = len(weights)
    parent = np.full(d, -1)
    in_tree = np.zeros(d, dtype=bool)
    best, link = weights[0].copy(), np.zeros(d, dtype=int)
    in_tree[0] = True
    for _ in range(d - 1):
        node = np.where(in_tree, -np.inf, best).argmax()
        in_tree[node], parent[node] = True, link[node]
        closer = weights[node] > best
        best[closer], link[closer] = weights[node][closer], node
    return parent


class TreeAugmentedNB(_CategoricalModel):
    """Tree-augmented naive Bayes (Friedman, Geiger and Goldszmidt, 1997).

    "Bayesian Network Classifiers". The input is categorical: whole numbers are
    category codes, and other columns are cut into ``n_bins`` bins of equal
    frequency. Naive Bayes where each feature but one also
    depends on one other feature. The links are the spanning tree with the
    largest conditional mutual information given the class (Chow and Liu, one
    tree for all classes); feature 0 is its root. Use it when features depend on
    each other and there is enough data to count pairs.

    Each probability is smoothed as in the paper: ``smoothing`` pseudo samples
    spread as the frequency of the feature over all data. ``parents_`` holds the
    parent feature of each feature, -1 for the root.

    A column of up to ``max_categories`` (100) different whole numbers is taken
    as category codes; ``fit`` refuses a column with more. Cut a numeric column
    of whole numbers, such as an age or a price, into bins first (with
    ``preprocessing.KBinsDiscretizer``), also when it has fewer: as codes its
    values have no order.
    """

    def __init__(self, smoothing=5.0, n_bins=5, max_categories=100):
        self.smoothing = smoothing
        self.n_bins = n_bins
        self.max_categories = max_categories

    def fit(self, X, y):
        if not self.smoothing > 0:
            raise ValueError("smoothing must be above 0")
        codes, y_idx = self._fit_codes(X, y)
        n, d = codes.shape
        k = len(self.classes_)
        sizes = [len(c) for c in self.categories_]
        self.class_log_prior_ = np.log(np.bincount(y_idx) / n)

        def count(i, j):
            table = np.zeros((k, sizes[i], sizes[j]))
            np.add.at(table, (y_idx, codes[:, i], codes[:, j]), 1.0)
            return table

        information = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                joint = count(i, j)
                per_class = joint.sum(axis=(1, 2), keepdims=True)
                independent = (joint.sum(axis=2, keepdims=True)
                               * joint.sum(axis=1, keepdims=True)) / per_class
                seen = joint > 0
                information[i, j] = information[j, i] = np.sum(
                    joint[seen] / n * np.log(joint[seen] / independent[seen]))
        self.parents_ = _maximum_spanning_tree(information)

        # tables_[j][c, u, v]: log P(x_j = v | class c, parent = u); the last
        # row u is for a parent value that was not seen
        self.tables_ = []
        for j, parent in enumerate(self.parents_):
            if parent < 0:
                joint = np.zeros((k, 1, sizes[j]))
                np.add.at(joint, (y_idx, 0, codes[:, j]), 1.0)
            else:
                joint = count(parent, j)
            joint = np.concatenate([joint, np.zeros((k, 1, sizes[j]))], axis=1)
            share = np.bincount(codes[:, j], minlength=sizes[j]) / n
            total = joint.sum(axis=2, keepdims=True) + self.smoothing
            with np.errstate(invalid="ignore", divide="ignore"):
                table = (joint + self.smoothing * share) / total
            table = np.where(total > 0, table, share)
            with np.errstate(divide="ignore"):
                self.tables_.append(np.log(table))
        return self

    def _joint_log_likelihood(self, X):
        codes = self._check_codes(X)
        joint = np.tile(self.class_log_prior_, (len(codes), 1))
        for j, (parent, table) in enumerate(zip(self.parents_, self.tables_)):
            value = codes[:, j]
            if parent < 0:
                above = np.zeros_like(value)
            else:
                above = codes[:, parent]     # -1 picks the row of unseen parents
            known = value >= 0
            joint[known] += table[:, above[known], value[known]].T
        return joint


class AODE(_CategoricalModel):
    """Averaged one-dependence estimators (Webb, Boughton and Wang, 2005).

    "Not So Naive Bayes: Aggregating One-Dependence Estimators". The input is
    categorical: whole numbers are category codes, and other columns are cut
    into ``n_bins`` bins of equal frequency. One model for
    each feature, in which all other features depend on the class and on that
    feature; the joint probabilities of the models are averaged. It searches no
    structure and has no iteration. A feature is a parent only when its value in
    the sample occurs at least ``min_parent_count`` times in training (30 in the
    paper). A sample with no such parent gets the naive Bayes answer. ``alpha``
    is the pseudo count of each probability (1 is the Laplace estimate of the
    paper); a conditional probability is normalised over the values of the
    child.

    The memory is the number of classes times the square of the number of
    categories over all features; ``fit`` refuses a table above 50 million
    cells (400 MB).

    A column of up to ``max_categories`` (100) different whole numbers is taken
    as category codes; ``fit`` refuses a column with more. Cut a numeric column
    of whole numbers, such as an age or a price, into bins first (with
    ``preprocessing.KBinsDiscretizer``), also when it has fewer: as codes its
    values have no order.
    """

    def __init__(self, alpha=1.0, min_parent_count=30, n_bins=5, max_categories=100):
        self.alpha = alpha
        self.min_parent_count = min_parent_count
        self.n_bins = n_bins
        self.max_categories = max_categories

    def fit(self, X, y):
        if not self.alpha > 0:
            raise ValueError("alpha must be positive")
        codes, y_idx = self._fit_codes(X, y)
        n, d = codes.shape
        k = len(self.classes_)
        sizes = np.array([len(c) for c in self.categories_])
        self.offsets_ = np.r_[0, np.cumsum(sizes)]
        total = self.offsets_[-1]
        if k * total ** 2 > 50_000_000:
            raise ValueError(
                f"{total} categories over all columns and {k} classes need a table of "
                f"{k * total ** 2} cells: use fewer categorical values or columns")
        columns = codes + self.offsets_[:-1]
        onehot = np.zeros((n, total))
        onehot[np.arange(n)[:, None], columns] = 1.0
        # pair_counts_[c, a, b]: samples of class c with both values a and b
        self.pair_counts_ = np.array([onehot[y_idx == c].T @ onehot[y_idx == c]
                                      for c in range(k)])
        self.class_count_ = np.bincount(y_idx).astype(np.float64)
        return self

    def _joint_log_likelihood(self, X):
        codes = self._check_codes(X)
        # blocks: the work array has samples x features x features cells
        step = max(1, 2_000_000 // codes.shape[1] ** 2)
        return np.vstack([self._block(codes[i:i + step])
                          for i in range(0, max(len(codes), 1), step)])

    def _block(self, codes):
        n, d = codes.shape
        k = len(self.classes_)
        known = codes >= 0
        columns = np.where(known, codes + self.offsets_[:-1], 0)
        single = np.einsum("caa->ca", self.pair_counts_)
        usable = known & (single.sum(axis=0)[columns] >= self.min_parent_count)
        children = known[:, None, :] & ~np.eye(d, dtype=bool)
        total = self.class_count_.sum()
        prior = np.log(self.class_count_ + self.alpha) - np.log(total + self.alpha * k)
        sizes = np.diff(self.offsets_)
        joint = np.empty((n, k))
        for c in range(k):
            parent = np.log(single[c][columns] + self.alpha) - np.log(
                total + self.alpha * k * sizes)
            # log P(child b | class c, parent a)
            table = (np.log(self.pair_counts_[c][columns[:, :, None], columns[:, None, :]]
                            + self.alpha)
                     - np.log(single[c][columns][:, :, None] + self.alpha * sizes))
            one = parent + np.where(children, table, 0.0).sum(axis=2)
            naive = np.log(single[c][columns] + self.alpha) - np.log(
                self.class_count_[c] + self.alpha * sizes)
            fallback = prior[c] + np.where(known, naive, 0.0).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                average = (logsumexp(np.where(usable, one, -np.inf), axis=1)
                           - np.log(usable.sum(axis=1)))
            joint[:, c] = np.where(usable.any(axis=1), average, fallback)
        return joint
