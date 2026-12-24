"""Online linear learners that read one sparse row at a time.

Each sample changes only the weights of its non-zero features, so a CSR matrix
is never made dense. The bias, where there is one, is a feature of constant
value 1. More than two classes are learned one against the rest.
"""
import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from ..base import BaseEstimator, ClassifierMixin, RegressorMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import _check_not_nan, check_X_y, check_array, check_random_state


def _csr(X):
    X = sp.csr_array(X, copy=True)
    X.sum_duplicates()
    return X


def _check_epochs(max_iter):
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")


def _check_positive(name, value):
    if not value > 0:
        raise ValueError(f"{name} must be above 0, not {value!r}")


def _rows(X, order):
    ends = X.indptr.tolist()
    for i in np.asarray(order).tolist():
        stored = slice(ends[i], ends[i + 1])
        yield i, X.indices[stored], X.data[stored]


class _OnlineClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        _check_not_nan(self)
        self._check()
        _check_epochs(self.max_iter)
        X, y = check_X_y(X, y, accept_sparse=True)
        X = _csr(X)
        self._start(X.shape[1], np.unique(y))
        T = self._targets(X, y)
        rng = check_random_state(self.random_state)
        for epoch in range(self.max_iter):
            n = X.shape[0]
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            if not self._pass(X, T, order):
                break
        self.n_iter_ = epoch + 1
        return self

    def partial_fit(self, X, y, classes=None):
        """One pass over the samples in their order; ``classes`` on the first call."""
        _check_not_nan(self)
        self._check()
        X, y = check_X_y(X, y, accept_sparse=True)
        X = _csr(X)
        if not hasattr(self, "coef_"):
            if classes is None:
                raise ValueError("classes must be passed on the first call")
            self._start(X.shape[1], np.unique(classes))
        elif classes is not None and not np.array_equal(np.unique(classes), self.classes_):
            raise ValueError("classes differ from those of the first call")
        self._pass(X, self._targets(X, y), range(X.shape[0]))
        return self

    def _start(self, n_features, classes):
        if len(classes) < 2:
            raise ValueError(f"{type(self).__name__} needs at least two classes")
        self._le = LabelEncoder().fit(classes)
        self.classes_ = self._le.classes_
        n_out = 1 if len(classes) == 2 else len(classes)
        self.coef_ = np.zeros((n_out, n_features), order="F")
        self.intercept_ = np.zeros(n_out)

    def _targets(self, X, y):
        """+1 or -1 for each sample and each weight vector."""
        if X.shape[1] != self.coef_.shape[1]:
            raise ValueError(f"X has {X.shape[1]} features, the model has {self.coef_.shape[1]}")
        y_idx = self._le.transform(y)
        if len(self.classes_) == 2:
            return 2.0 * y_idx[:, None] - 1.0
        return 2.0 * np.eye(len(self.classes_))[y_idx] - 1.0

    def _pass(self, X, T, order):
        """Feed the rows to ``_update``; return whether any weight changed."""
        changed = False
        for i, idx, x in _rows(X, order):
            changed = self._update(idx, x, T[i]) or changed
        return changed

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, accept_sparse=True)
        scores = np.asarray(X @ self.coef_.T) + self.intercept_
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[np.argmax(scores, axis=1)]


def _pa_step(loss, squared_norm, C, variant):
    """The step size of PA, PA-I or PA-II for each loss."""
    if variant == "pa2":
        return loss / (squared_norm + 0.5 / C)
    if variant not in ("pa", "pa1"):
        raise ValueError(f"variant must be 'pa', 'pa1' or 'pa2', not {variant!r}")
    if squared_norm == 0:
        return np.zeros_like(loss)
    step = loss / squared_norm
    return np.minimum(C, step) if variant == "pa1" else step


class PassiveAggressiveClassifier(_OnlineClassifier):
    """Passive-aggressive online classifier (Crammer et al., 2006).

    Crammer, Dekel, Keshet, Shalev-Shwartz and Singer, "Online
    Passive-Aggressive Algorithms". A sample with a margin of 1 or more changes
    nothing. Otherwise the weights move as little as possible to give that
    margin. ``variant`` "pa1" caps the step at ``C`` and "pa2" damps it by
    ``1 / (2C)``, which both protect against wrong labels; "pa" does neither.
    It needs no learning rate.
    """

    def __init__(self, C=1.0, variant="pa1", fit_intercept=True, max_iter=10,
                 shuffle=True, random_state=None):
        self.C = C
        self.variant = variant
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def _check(self):
        _check_positive("C", self.C)

    def _pass(self, X, T, order):
        weights = self.coef_.T              # one contiguous row for each feature
        bias = self.intercept_
        squared = X.multiply(X).sum(axis=1)
        norms = (np.asarray(squared).ravel() + self.fit_intercept).tolist()
        changed = False
        for i, idx, x in _rows(X, order):
            t = T[i]
            loss = 1.0 - t * (x.dot(weights.take(idx, axis=0)) + bias)
            active = (loss > 0).nonzero()[0]
            if not len(active):
                continue
            step = t[active] * _pa_step(loss[active], norms[i], self.C, self.variant)
            weights[idx[:, None], active] += x[:, None] * step
            if self.fit_intercept:
                bias[active] += step
            changed = changed or step.any()
        return changed


class PassiveAggressiveRegressor(BaseEstimator, RegressorMixin):
    """Passive-aggressive online regression (Crammer et al., 2006).

    "Online Passive-Aggressive Algorithms". An error of at most ``epsilon``
    changes nothing. A larger error moves the weights as little as possible to
    bring the error down to ``epsilon``; ``variant`` and ``C`` limit the step
    as in ``PassiveAggressiveClassifier``.
    """

    def __init__(self, C=1.0, epsilon=0.1, variant="pa1", fit_intercept=True,
                 max_iter=10, shuffle=True, random_state=None):
        self.C = C
        self.epsilon = epsilon
        self.variant = variant
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def fit(self, X, y):
        _check_not_nan(self)
        _check_positive("C", self.C)
        _check_epochs(self.max_iter)
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse=True)
        X = _csr(X)
        self.coef_, self.intercept_ = np.zeros(X.shape[1]), 0.0
        rng = check_random_state(self.random_state)
        for epoch in range(self.max_iter):
            n = X.shape[0]
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            if not self._pass(X, y, order):
                break
        self.n_iter_ = epoch + 1
        return self

    def partial_fit(self, X, y):
        """One pass over the samples in their order."""
        _check_not_nan(self)
        _check_positive("C", self.C)
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse=True)
        X = _csr(X)
        if not hasattr(self, "coef_"):
            self.coef_, self.intercept_ = np.zeros(X.shape[1]), 0.0
        self._pass(X, y, range(X.shape[0]))
        return self

    def _pass(self, X, y, order):
        changed = False
        for i, idx, x in _rows(X, order):
            error = y[i] - self.coef_[idx] @ x - self.intercept_
            loss = max(0.0, abs(error) - self.epsilon)
            if loss == 0.0:
                continue
            step = np.sign(error) * _pa_step(loss, x @ x + self.fit_intercept,
                                             self.C, self.variant)
            self.coef_[idx] += step * x
            if self.fit_intercept:
                self.intercept_ += step
            changed = changed or step != 0
        return changed

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return check_array(X, accept_sparse=True) @ self.coef_ + self.intercept_


class _ConfidenceClassifier(_OnlineClassifier):
    """A Gaussian over the weights: mean ``coef_``, diagonal variance ``sigma_``.

    A subclass gives the two update coefficients ``alpha`` and ``beta`` from the
    margin and its variance ``v = x' Sigma x``.
    """

    def _start(self, n_features, classes):
        super()._start(n_features, classes)
        self.sigma_ = np.ones_like(self.coef_)
        self.intercept_sigma_ = np.ones_like(self.intercept_)

    def _update(self, idx, x, t):
        margin = t * (self.coef_[:, idx] @ x + self.intercept_)
        direction = self.sigma_[:, idx] * x
        bias = self.intercept_sigma_ * self.fit_intercept
        alpha, beta = self._coefficients(margin, direction @ x + bias)
        if not alpha.any() and not beta.any():
            return False
        self.coef_[:, idx] += (alpha * t)[:, None] * direction
        self.sigma_[:, idx] -= beta[:, None] * direction ** 2
        self.intercept_ += alpha * t * bias
        self.intercept_sigma_ -= beta * bias ** 2
        return True


class AROWClassifier(_ConfidenceClassifier):
    """Adaptive regularisation of weights, diagonal form (Crammer et al., 2009).

    Crammer, Kulesza and Dredze, "Adaptive Regularization of Weight Vectors".
    Each weight has a mean and a variance. A sample with a margin below 1 moves
    the weights with a high variance most, and lowers the variance of the
    features that it has. ``r`` slows both changes. Unlike confidence-weighted
    learning it does not force a wrong label to be fitted. This keeps only the
    diagonal of the covariance matrix, so the memory grows with the number of
    features, not with its square.
    """

    def __init__(self, r=1.0, fit_intercept=True, max_iter=10, shuffle=True,
                 random_state=None):
        self.r = r
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def _check(self):
        _check_positive("r", self.r)

    def _coefficients(self, margin, v):
        beta = np.where(margin < 1.0, 1.0 / (v + self.r), 0.0)
        return np.maximum(0.0, 1.0 - margin) * beta, beta


class SCWClassifier(_ConfidenceClassifier):
    """Exact soft confidence-weighted learning, diagonal form (Wang et al., 2012).

    Wang, Zhao and Hoi, "Exact Soft Confidence-Weighted Learning". It wants each
    sample to be right with probability ``eta`` under the Gaussian over the
    weights, and pays ``C`` for the violation instead of forcing it: ``variant``
    "scw1" pays for the loss and "scw2" for its square. The margin that it asks
    for grows with the uncertainty of the sample. This keeps only the diagonal
    of the covariance matrix.
    """

    def __init__(self, C=1.0, eta=0.9, variant="scw1", fit_intercept=True,
                 max_iter=10, shuffle=True, random_state=None):
        self.C = C
        self.eta = eta
        self.variant = variant
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def _check(self):
        _check_positive("C", self.C)

    def _start(self, n_features, classes):
        if not 0.5 < self.eta < 1:
            raise ValueError("eta must be between 0.5 and 1")
        if self.variant not in ("scw1", "scw2"):
            raise ValueError(f"variant must be 'scw1' or 'scw2', not {self.variant!r}")
        super()._start(n_features, classes)

    def _coefficients(self, margin, v):
        """Propositions 1 and 2 of the paper."""
        phi = norm.ppf(self.eta)
        active = (phi * np.sqrt(v) > margin) & (v > 0)
        v = np.where(active, v, 1.0)
        m = margin
        if self.variant == "scw1":
            zeta = 1.0 + phi ** 2
            root = np.sqrt(m ** 2 * phi ** 4 / 4 + v * phi ** 2 * zeta)
            alpha = np.clip((-m * (1 + phi ** 2 / 2) + root) / (v * zeta), 0.0, self.C)
        else:
            n = v + 0.5 / self.C
            gamma = phi * np.sqrt(phi ** 2 * m ** 2 * v ** 2 + 4 * n * v * (n + v * phi ** 2))
            alpha = np.maximum(0.0, (gamma - (2 * m * n + phi ** 2 * m * v))
                               / (2 * (n ** 2 + n * v * phi ** 2)))
        alpha = np.where(active, alpha, 0.0)
        avp = alpha * v * phi
        root_u = (-avp + np.sqrt(avp ** 2 + 4 * v)) / 2
        return alpha, alpha * phi / (root_u + avp)


class WinnowClassifier(_OnlineClassifier):
    """Winnow: online learning with multiplicative updates (Littlestone, 1988).

    "Learning quickly when irrelevant attributes abound: a new linear-threshold
    algorithm". All weights start at 1. A sample is positive when ``w'x`` is
    above ``threshold``. After a mistake the weights of the present features are
    multiplied by ``alpha`` (a missed positive) or divided by it (a false
    positive), the rule that the paper calls Winnow2. The number of mistakes
    grows with the logarithm of the number of irrelevant features, so use it
    when most of many features are noise. ``X`` is non-negative; the paper uses
    0 and 1, and a count acts as that many equal features in the exponent.

    ``threshold`` None means half the number of features. ``intercept_`` is
    minus the threshold.
    """

    _estimator_tags = {"requires_positive_X": True}

    def __init__(self, alpha=2.0, threshold=None, max_iter=10, shuffle=True,
                 random_state=None):
        self.alpha = alpha
        self.threshold = threshold
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def _check(self):
        if not 1 < self.alpha < np.inf:
            raise ValueError("alpha must be a finite number above 1")

    def _start(self, n_features, classes):
        super()._start(n_features, classes)
        self.coef_[:] = 1.0
        self.intercept_[:] = -(n_features / 2 if self.threshold is None else self.threshold)

    def _targets(self, X, y):
        if (X.data < 0).any():
            raise ValueError("WinnowClassifier requires non-negative features")
        return super()._targets(X, y)

    def _update(self, idx, x, t):
        positive = self.coef_[:, idx] @ x + self.intercept_ > 0
        wrong = positive != (t > 0)
        self.coef_[:, idx] *= self.alpha ** np.outer(wrong * t, x)
        return wrong.any()
