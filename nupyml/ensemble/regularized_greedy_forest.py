"""Grow ONE forest structure under an explicit penalty (Johnson & Zhang, 2014)."""
import numpy as np
from scipy import sparse
from ..base import BaseEstimator, RegressorMixin
from ..utils import check_array, check_random_state, check_X_y
from ..tree import DecisionTreeRegressor


class _Tree:
    """A tree that grows one split at a time. Node 0 is the root; a leaf has feature -1."""

    def __init__(self):
        self.feature, self.threshold = [-1], [0.0]
        self.left, self.right = [-1], [-1]
        self.value, self.depth = [0.0], [0]

    def split(self, node, feature, threshold, values):
        """Make ``node`` an inner node. Returns the indices of its two leaves."""
        left, right = len(self.feature), len(self.feature) + 1
        self.feature[node], self.threshold[node] = feature, threshold
        self.left[node], self.right[node] = left, right
        self.value[node] = 0.0
        self.feature += [-1, -1]
        self.threshold += [0.0, 0.0]
        self.left += [-1, -1]
        self.right += [-1, -1]
        self.value += values
        self.depth += [self.depth[node] + 1] * 2
        return left, right

    def predict(self, X):
        feature, threshold = np.array(self.feature), np.array(self.threshold)
        left, right = np.array(self.left), np.array(self.right)
        node = np.zeros(len(X), dtype=int)
        for _ in range(max(self.depth)):
            row = np.flatnonzero(feature[node] >= 0)
            at = node[row]
            goes_left = X[row, feature[at]] <= threshold[at]
            node[row] = np.where(goes_left, left[at], right[at])
        return np.array(self.value)[node]


class RegularizedGreedyForest(BaseEstimator, RegressorMixin):
    """Grow ONE forest structure under an explicit penalty (Johnson & Zhang, 2014).

    Gradient boosting fits a sequence of FIXED-size trees, and never looks back at a
    tree that is done. RGF instead treats the whole forest as one evolving structure
    with one objective, the loss plus a penalty on the weight of every leaf::

        Q = mean((y - h(x)) ** 2) / 2 + l2 * sum(leaf ** 2) / 2

    Two steps alternate until the forest has ``max_leaves`` leaves:

    * STRUCTURE. With the weights fixed, make the single change that lowers ``Q``
      most: split a leaf of the newest tree, or start a new tree. So a tree ends when
      a new one is worth more, and its size comes from the data.
    * WEIGHTS. When the number of leaves passes a multiple of ``opt_interval``, and at
      the end, fit the weights of ALL leaves again. For the squared loss this is one
      ridge regression on the leaf indicators. It replaces the small step size of boosting, and the penalty
      prevents overfitting. The paper uses 100, for forests of thousands of leaves. The
      default here is 10, because the default forest has 100 leaves.

    This is the regression version with the squared loss and the plain L2 penalty of
    the paper. ``max_tree_depth`` is an extra limit; None removes it.

    ``method="boosting"`` is gradient boosting with a budget of leaves: whole trees of
    up to ``max_tree_depth`` levels, each added once with the weight
    ``learning_rate / (1 + l2)``. Only this method uses ``learning_rate`` and
    ``random_state``.
    """

    method = "boosting"       # for a model that was saved before the parameters existed
    opt_interval = 10

    def __init__(self, max_leaves=100, learning_rate=0.5, l2=0.1, max_tree_depth=4,
                 random_state=None, opt_interval=10, method="rgf"):
        self.max_leaves = max_leaves
        self.learning_rate = learning_rate
        self.l2 = l2
        self.max_tree_depth = max_tree_depth
        self.random_state = random_state
        self.opt_interval = opt_interval
        self.method = method

    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True)
        if self.method not in ("rgf", "boosting"):
            raise ValueError(f"method must be 'rgf' or 'boosting', not {self.method!r}")
        if not self.opt_interval >= 1:
            raise ValueError(f"opt_interval must be 1 or more, not {self.opt_interval}")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinity")
        self.intercept_ = y.mean()
        self.trees_, self.weights_ = [], []
        if self.method == "rgf":
            self._grow(X, y - self.intercept_)
        else:
            self._boost(X, y)
        return self

    def _grow(self, X, y):
        penalty = self.l2 * len(y)                       # n * Q has integer counts
        depth = np.inf if self.max_tree_depth is None else self.max_tree_depth
        residual = y.copy()
        leaves = []                                      # (tree, node, its samples)
        corrected = 0
        while len(leaves) < self.max_leaves:
            changes = [leaf for leaf in leaves
                       if leaf[0] is self.trees_[-1] and leaf[0].depth[leaf[1]] < depth]
            if depth > 0 and len(leaves) + 2 <= self.max_leaves:    # a new tree has two leaves
                changes.append((_Tree(), 0, np.arange(len(y))))
            splits = [self._best_split(X[rows], residual[rows], tree.value[node], penalty)
                      for tree, node, rows in changes]
            best = max(range(len(splits)), key=lambda i: splits[i][0], default=None)
            if best is None or splits[best][0] <= 1e-12 * (y @ y):
                break
            tree, node, rows = changes[best]
            _, feature, threshold, steps = splits[best]
            old = tree.value[node]
            children = tree.split(node, feature, threshold, [old + s for s in steps])
            goes_left = X[rows, feature] <= threshold
            parts = rows[goes_left], rows[~goes_left]
            if node == 0:
                self.trees_.append(tree)
                self.weights_.append(1.0)
            leaves = [leaf for leaf in leaves if leaf[0] is not tree or leaf[1] != node]
            for child, part, step in zip(children, parts, steps):
                leaves.append((tree, child, part))
                residual[part] -= step
            if (len(leaves) // self.opt_interval > corrected // self.opt_interval
                    or len(leaves) == self.max_leaves):
                residual = self._correct(y, leaves, penalty)
                corrected = len(leaves)
        if len(leaves) > corrected:
            self._correct(y, leaves, penalty)

    @staticmethod
    def _best_split(X, residual, value, penalty):
        """``(gain in n * Q, feature, threshold, change of the two leaf weights)``."""
        n = len(residual)
        order = np.argsort(X, axis=0, kind="stable")
        x = np.take_along_axis(X, order, axis=0)
        left = np.cumsum(residual[order], axis=0)[:-1]
        n_left = np.arange(1, n)[:, None]
        # the best weight change of a leaf is g / m, and it lowers n * Q by g^2 / 2m
        g_left, m_left = left - penalty * value, n_left + penalty
        g_right, m_right = residual.sum() - left - penalty * value, n - n_left + penalty
        gain = (g_left ** 2 / m_left + g_right ** 2 / m_right - penalty * value ** 2) / 2
        gain[x[1:] == x[:-1]] = -np.inf
        if n < 2 or gain.max() == -np.inf:
            return -np.inf, None, None, None
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        threshold = (x[i, j] + x[i + 1, j]) / 2
        if threshold == x[i + 1, j]:                     # the two values are neighbours
            threshold = x[i, j]
        return gain[i, j], int(j), float(threshold), \
            (g_left[i, j] / m_left[i, 0], g_right[i, j] / m_right[i, 0])

    @staticmethod
    def _correct(y, leaves, penalty):
        """Fit the weights of all leaves together. Returns the new residuals."""
        samples = np.concatenate([rows for _, _, rows in leaves])
        ends = np.cumsum([0] + [len(rows) for _, _, rows in leaves])
        Z = sparse.csc_array((np.ones(len(samples)), samples, ends),
                             shape=(len(y), len(leaves)))
        A = (Z.T @ Z).toarray() + penalty * np.eye(len(leaves))
        # without a penalty the indicators of two trees are dependent
        weights = np.linalg.lstsq(A, Z.T @ y, rcond=None)[0]
        for (tree, node, _), w in zip(leaves, weights):
            tree.value[node] = float(w)
        return y - Z @ weights

    def _boost(self, X, y):
        rng = check_random_state(self.random_state)
        pred = np.full(len(y), self.intercept_)
        n_leaves = 0
        while n_leaves < self.max_leaves:
            residual = y - pred                          # negative gradient (sq loss)
            depth = min(self.max_tree_depth,
                        max(1, int(np.log2(self.max_leaves - n_leaves + 1))))
            tree = DecisionTreeRegressor(max_depth=depth, random_state=rng)
            tree.fit(X, residual)
            w = self.learning_rate / (1.0 + self.l2)
            pred = pred + w * tree.predict(X)
            self.trees_.append(tree); self.weights_.append(w)
            n_leaves += 2 ** depth
            if np.abs(residual).max() < 1e-6:
                break

    def predict(self, X):
        X = check_array(X)
        out = np.full(len(X), self.intercept_)
        for tree, w in zip(self.trees_, self.weights_):
            out += w * tree.predict(X)
        return out


__all__ = ["RegularizedGreedyForest"]
