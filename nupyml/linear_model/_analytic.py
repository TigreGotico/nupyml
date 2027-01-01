"""A ridge classifier head that learns new classes from the new data only."""
import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import _check_not_nan, check_X_y, check_array, check_random_state


def _label_kinds(y):
    """Which of text, bytes and numbers ``y`` holds; a list or an object array holds any."""
    return {str if isinstance(v, str) else bytes if isinstance(v, bytes) else float
            for v in np.asarray(y, dtype=object).ravel()}


class AnalyticIncrementalClassifier(BaseEstimator, ClassifierMixin):
    """Ridge classifier that adds classes without a second pass over old data.

    The class is the classifier head of analytic class-incremental learning:
    Zhuang, Weng, Wei, Xie, Toh and Lin, "ACIL: Analytic Class-Incremental
    Learning with Absolute Memorization and Privacy Protection", 2022
    (arXiv:2205.14922). Use it on fixed features, for example embeddings, when
    classes arrive in groups and the old rows are gone.

    The head is a ridge regression on one-hot targets with no intercept. The
    first call solves it in closed form and keeps ``R = (H'H + alpha*I)^-1``.
    Each later ``partial_fit`` updates ``R`` and the weights ``W`` by recursive
    least squares (equations 9 and 10 of the paper)::

        R <- R - R H' (I + H R H')^-1 H R
        W <- W + R H' (Y - H W)

    In exact arithmetic the weights equal the ridge fit on all rows seen so
    far. ``H`` is ``X``, or ``relu(X @ expansion_)`` with ``n_expanded``.

    Differences from the paper:

    - The paper trains a network by backpropagation and keeps it as a fixed
      feature extractor. This class does not: ``X`` holds the features.
    - A later call can hold rows of old classes. The paper gives each class to
      one phase only; its equation 9 is that case of the update above.
    - The feature expansion is optional.
    - A call with more rows than ``H`` has columns is split into blocks.

    Parameters
    ----------
    alpha : float, default=1.0
        Ridge penalty, above 0. A value that is very small against the squares
        of the entries of ``H`` loses precision in later updates, most when
        the first call has fewer rows than ``H`` has columns. ``partial_fit``
        reads it on the first call only.
    n_expanded : int or None, default=None
        Width of a fixed random ReLU layer in front of the head, with standard
        normal weights. ``None`` uses ``X`` as it is. ``partial_fit`` reads it
        on the first call only.
    random_state : int, RandomState or None, default=None
        Seed of the random layer.

    Attributes
    ----------
    classes_ : ndarray
        Labels seen so far, sorted.
    coef_ : ndarray of shape (n_classes, n_columns)
        Ridge weights, one row for each class. ``n_columns`` is the width of
        ``H``.
    inverse_gram_ : ndarray of shape (n_columns, n_columns)
        ``R``. Its size does not grow with the number of rows.
    expansion_ : ndarray of shape (n_features_in_, n_expanded) or None
        Weights of the random layer.
    n_features_in_ : int
        Number of columns of ``X``.
    """

    def __init__(self, alpha=1.0, n_expanded=None, random_state=None):
        self.alpha = alpha
        self.n_expanded = n_expanded
        self.random_state = random_state

    def fit(self, X, y):
        """Forget all earlier data and fit ``X``, ``y`` as the first phase."""
        _check_not_nan(self)
        return self._learn(X, y, first=True)

    def partial_fit(self, X, y):
        """Add the rows of ``X``. ``y`` can hold labels not seen before."""
        _check_not_nan(self)
        return self._learn(X, y, first=not hasattr(self, "coef_"))

    def _learn(self, X, y, first):
        # numpy would turn the number 1 into the text "1", also inside one list,
        # and compare b"a" with "a" as not equal, without a warning
        kinds = _label_kinds(y) | (set() if first else _label_kinds(self.classes_))
        X, y = check_X_y(X, y, accept_sparse="dense")
        if len(X) == 0:
            raise ValueError("X has no samples")
        if len(kinds) > 1:
            raise ValueError("y mixes text, byte or number labels")
        # NaN is not equal to itself, also in an object array
        if np.any(y != y) or y.dtype.kind == "f" and np.isinf(y).any():
            raise ValueError("y contains NaN or infinity")

        if first:
            if not 0 < self.alpha < np.inf:
                raise ValueError(f"alpha must be above 0 and finite, got {self.alpha!r}")
            expansion = None
            if self.n_expanded is not None:
                if self.n_expanded < 1:
                    raise ValueError(f"n_expanded must be at least 1, got {self.n_expanded!r}")
                rng = check_random_state(self.random_state)
                expansion = rng.standard_normal((X.shape[1], self.n_expanded))
            classes = np.unique(y)
        else:
            self._check_width(X)
            expansion = self.expansion_
            classes = np.union1d(self.classes_, y)

        H = self._hidden(X, expansion)
        Y = (y[:, None] == classes[None, :]).astype(np.float64)
        width = H.shape[1]

        if first:
            gram = H.T @ H + self.alpha * np.eye(width)
            R = np.linalg.inv(gram)
            W = np.linalg.solve(gram, H.T @ Y)
        else:
            R = self.inverse_gram_
            W = np.zeros((width, len(classes)))
            W[:, np.searchsorted(classes, self.classes_)] = self.coef_.T
            for start in range(0, len(H), width):
                block = H[start:start + width]
                HR = block @ R
                # gain' = (I + H R H')^-1 H R, which is also H times the new R
                gain_t = np.linalg.solve(np.eye(len(block)) + HR @ block.T, HR)
                R = R - HR.T @ gain_t
                R = (R + R.T) / 2
                W = W + gain_t.T @ (Y[start:start + width] - block @ W)

        self.n_features_in_ = X.shape[1]
        self.expansion_ = expansion
        self.classes_ = classes
        self.inverse_gram_ = R
        self.coef_ = W.T
        return self

    def _check_width(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")

    @staticmethod
    def _hidden(X, expansion):
        return X if expansion is None else np.maximum(X @ expansion, 0.0)

    def _scores(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, accept_sparse="dense")
        self._check_width(X)
        return self._hidden(X, self.expansion_) @ self.coef_.T

    def decision_function(self, X):
        """Ridge output for each class.

        With two classes: the second output minus the first, as a 1-D array.
        With one class: its output, as a 1-D array.
        """
        scores = self._scores(X)
        if scores.shape[1] == 2:
            return scores[:, 1] - scores[:, 0]
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict(self, X):
        """The class with the largest output; the first one in a tie."""
        scores = self._scores(X)
        return self.classes_[np.argmax(scores, axis=1)]
