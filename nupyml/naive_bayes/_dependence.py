"""Naive Bayes with one more parent for each feature: TAN and AODE.

Both take categorical features: each column is a set of codes, and two equal
numbers are the same category. A category that ``fit`` did not see carries no
evidence.
"""
import numpy as np
from scipy.special import logsumexp

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_X_y, check_array


class _CategoricalModel(BaseEstimator, ClassifierMixin):
    def _fit_codes(self, X, y):
        """Codes of each column, and the classes. Returns ``(codes, y_idx)``."""
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.categories_ = [np.unique(column) for column in X.T]
        return self._encode(X), y_idx

    def _encode(self, X):
        """Position of each value in ``categories_``, -1 where unseen."""
        codes = np.empty(X.shape, dtype=np.int64)
        for j, known in enumerate(self.categories_):
            at = np.minimum(np.searchsorted(known, X[:, j]), len(known) - 1)
            codes[:, j] = np.where(known[at] == X[:, j], at, -1)
        return codes

    def _check_codes(self, X):
        check_is_fitted(self, "categories_")
        X = check_array(X)
        if X.shape[1] != len(self.categories_):
            raise ValueError(f"X has {X.shape[1]} features, the model has "
                             f"{len(self.categories_)}")
        return self._encode(X)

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

    "Bayesian Network Classifiers". Naive Bayes where each feature but one also
    depends on one other feature. The links are the spanning tree with the
    largest conditional mutual information given the class (Chow and Liu, one
    tree for all classes); feature 0 is its root. Use it when features depend on
    each other and there is enough data to count pairs.

    Each probability is smoothed as in the paper: ``smoothing`` pseudo samples
    spread as the frequency of the feature over all data. ``parents_`` holds the
    parent feature of each feature, -1 for the root.
    """

    def __init__(self, smoothing=5.0):
        self.smoothing = smoothing

    def fit(self, X, y):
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

    "Not So Naive Bayes: Aggregating One-Dependence Estimators". One model for
    each feature, in which all other features depend on the class and on that
    feature; the joint probabilities of the models are averaged. It searches no
    structure and has no iteration. A feature is a parent only when its value in
    the sample occurs at least ``min_parent_count`` times in training (30 in the
    paper). A sample with no such parent gets the naive Bayes answer. ``alpha``
    is the pseudo count of each probability (1 is the Laplace estimate of the
    paper); a conditional probability is normalised over the values of the
    child.

    The memory is the number of classes times the square of the number of
    categories over all features.
    """

    def __init__(self, alpha=1.0, min_parent_count=30):
        self.alpha = alpha
        self.min_parent_count = min_parent_count

    def fit(self, X, y):
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        codes, y_idx = self._fit_codes(X, y)
        n, d = codes.shape
        k = len(self.classes_)
        sizes = np.array([len(c) for c in self.categories_])
        self.offsets_ = np.r_[0, np.cumsum(sizes)]
        total = self.offsets_[-1]
        columns = codes + self.offsets_[:-1]
        onehot = np.zeros((n, total))
        onehot[np.arange(n)[:, None], columns] = 1.0
        # pair_counts_[c, a, b]: samples of class c with both values a and b
        self.pair_counts_ = np.array([onehot[y_idx == c].T @ onehot[y_idx == c]
                                      for c in range(k)])
        self.class_count_ = np.bincount(y_idx).astype(np.float64)
        single = np.einsum("caa->ca", self.pair_counts_)
        feature_size = np.repeat(sizes, sizes)
        self.parent_log_prob_ = np.log(single + self.alpha) - np.log(
            n + self.alpha * k * feature_size)
        # child_log_prob_[c, a, b] = log P(value b | class c, value a)
        self.child_log_prob_ = np.log(self.pair_counts_ + self.alpha) - np.log(
            single[:, :, None] + self.alpha * feature_size[None, None, :])
        return self

    def _joint_log_likelihood(self, X):
        codes = self._check_codes(X)
        n, d = codes.shape
        k = len(self.classes_)
        known = codes >= 0
        columns = np.where(known, codes + self.offsets_[:-1], 0)
        frequency = np.einsum("caa->a", self.pair_counts_)
        usable = known & (frequency[columns] >= self.min_parent_count)
        children = known[:, None, :] & ~np.eye(d, dtype=bool)
        prior = np.log(self.class_count_ + self.alpha) - np.log(
            self.class_count_.sum() + self.alpha * k)
        single = np.einsum("caa->ca", self.pair_counts_)
        sizes = np.diff(self.offsets_)
        joint = np.empty((n, k))
        for c in range(k):
            table = self.child_log_prob_[c][columns[:, :, None], columns[:, None, :]]
            one = self.parent_log_prob_[c][columns] + np.where(children, table, 0.0).sum(axis=2)
            naive = np.log(single[c][columns] + self.alpha) - np.log(
                self.class_count_[c] + self.alpha * sizes)
            fallback = prior[c] + np.where(known, naive, 0.0).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                average = (logsumexp(np.where(usable, one, -np.inf), axis=1)
                           - np.log(usable.sum(axis=1)))
            joint[:, c] = np.where(usable.any(axis=1), average, fallback)
        return joint
