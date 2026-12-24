"""Linear models that learn one small batch at a time.

THE COST OF A STEP
------------------
A batch of 32 sentences uses some 200 of 5,000 words. A step must cost the
200 columns, not the 5,000, so nothing here touches the whole weight matrix
for each batch:

* L2 decay multiplies every weight by the same number. ``_Weights`` keeps that
  number apart, ``W = scale * V``, and the decay is one multiplication
  (Shalev-Shwartz et al., "Pegasos", 2011, section 2.4; Bottou, "Stochastic
  Gradient Descent Tricks", 2012, section 5.1).
* L1 takes the same amount off every weight. A weight pays only when its column
  occurs, and then pays all that is due since its last visit (Tsuruoka, Tsujii
  and Ananiadou, "Stochastic Gradient Descent Training for L1-regularized
  Log-linear Models with Cumulative Penalty", ACL 2009).
"""
import numpy as np
import scipy.sparse as sp

from ..base import BaseEstimator, ClassifierMixin, RegressorMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import (_check_count, _check_not_nan, _check_penalty, check_X_y, check_array,
                     check_random_state, check_two_classes, sigmoid)

_DIVERGED = ("SGDRegressor diverged: the weights grow without limit. Scale the features or "
             "lower learning_rate. If the kept weights are very large, call fit again.")
_INTERCEPT_LIMIT = 1 / 16       # of 1 / alpha, measured on dense sets and on text
_STEP_CUTS = [5.0 ** -i for i in range(5)]      # fit ends after the last one
_SCHEDULES = ("optimal", "invscaling", "constant")
_PENALTIES = ("l2", "l1", "elasticnet", None)


# Each loss gives its sum over the batch and its slope for the score z.
# T holds the targets: -1 or 1 for a classifier, numbers for the squared loss.

def _hinge(Z, T):
    margin = T * Z
    return np.maximum(1 - margin, 0).sum(), -T * (margin < 1)


def _log(Z, T):
    margin = T * Z
    return np.logaddexp(0, -margin).sum(), -T * sigmoid(-margin)


def _modified_huber(Z, T):
    margin = T * Z
    short = np.maximum(1 - margin, 0)
    far = margin < -1               # a straight line here, so an outlier pulls less
    return (np.where(far, -4 * margin, short ** 2).sum(),
            -T * np.where(far, 4.0, 2 * short))


def _squared(Z, T):
    error = Z - T
    return np.sum(error ** 2), error


_CLASSIFIER_LOSSES = {"hinge": _hinge, "log": _log, "modified_huber": _modified_huber}
# the most that a slope changes when the score moves by 1; the hinge has a kink, and
# with 1 a step from the kink ends one margin away
_CURVATURE = {_hinge: 1.0, _log: 0.25, _modified_huber: 2.0, _squared: 1.0}


def _batches(X, batch_size):
    """Yield the rows of each batch, its columns, and X on those rows and columns."""
    n = X.shape[0]
    for start in range(0, n, batch_size):
        rows = slice(start, min(start + batch_size, n))
        if not sp.issparse(X):
            Xb = X[rows]
            columns = np.flatnonzero(Xb.any(axis=0))    # the columns that CSR would store
            if len(columns) == X.shape[1]:
                yield rows, slice(None), Xb             # a view, not a copy
            else:
                yield rows, columns, Xb[:, columns]
            continue
        ptr = X.indptr[rows.start:rows.stop + 1]
        cells = slice(ptr[0], ptr[-1])
        columns, index = np.unique(X.indices[cells], return_inverse=True)
        Xb = sp.csr_array((X.data[cells], index, ptr - ptr[0]),
                          shape=(len(ptr) - 1, len(columns)))
        if 3 * Xb.nnz > Xb.shape[0] * Xb.shape[1]:
            Xb = Xb.toarray()       # faster here, and rounds like a dense X
        yield rows, columns, Xb


class _Weights:
    """``W = scale * V`` with one column for each output, and the intercepts."""

    def __init__(self, W, intercept, l1, l2):
        self.V, self.intercept = W.copy(), intercept.copy()
        self.scale = 1.0
        self.l1, self.l2 = l1, l2
        self.due = 0.0                                      # L1 charged to every weight
        self.paid = np.zeros_like(W) if l1 else None        # L1 that each weight took

    def scores(self, X, columns):
        return self.scale * (X @ self.V[columns]) + self.intercept

    def step(self, X, columns, slope, eta, intercept_rate):
        """One step of size ``eta`` for each row of the batch, all at once."""
        rows = X.shape[0]
        self.scale *= max(0.0, 1 - eta * rows * self.l2)
        if self.scale < 1e-9:       # before the division by scale loses digits
            self.V *= self.scale
            self.scale = 1.0
        self.V[columns] -= (eta / self.scale) * (X.T @ slope)
        self.intercept -= eta * intercept_rate * slope.sum(axis=0)
        if self.l1:
            self.due += eta * rows * self.l1
            self._pay(columns)

    def _pay(self, columns):
        W = self.scale * self.V[columns]
        paid = self.paid[columns]
        # paid is negative where the penalty pushed a positive weight down
        after = np.where(W > 0, np.maximum(0.0, W - (self.due + paid)),
                         np.minimum(0.0, W + (self.due - paid)))
        self.paid[columns] = paid + (after - W)
        self.V[columns] = after / self.scale

    def finish(self):
        """The weights and intercepts, after each weight paid its L1 debt."""
        if self.l1:
            self._pay(slice(None))
        return self.scale * self.V, self.intercept


class _SGD(BaseEstimator):
    """The step sizes, the penalty and the training loop of both estimators."""

    # the values for a model that an older version saved without them
    penalty = "l2"
    l1_ratio = 0.15
    eta0 = 0.01
    power_t = 0.25
    n_iter_no_change = 3
    t_ = 0
    step_cut_ = 1.0

    @property
    def _steepest_slope(self):
        """The slope of the loss at a point that is far on the wrong side."""
        return 1.0

    def _check_params(self):
        if isinstance(self.learning_rate, str) and self.learning_rate not in _SCHEDULES:
            raise ValueError(f"learning_rate must be a number or one of {_SCHEDULES}, "
                             f"got {self.learning_rate!r}")
        if self.learning_rate == "optimal" and not self.alpha > 0:
            raise ValueError("learning_rate='optimal' needs alpha > 0")
        if self.penalty not in _PENALTIES:
            raise ValueError(f"penalty must be one of {_PENALTIES}, got {self.penalty!r}")

    def _check_alpha(self):
        # alpha is not used without a penalty, unless it sets the "optimal" schedule
        _check_penalty(self.alpha, infinite=self.penalty is None
                       and self.learning_rate != "optimal")

    def _step_size(self, t, rows):
        """The step for each of ``rows`` rows when the model has seen ``t`` rows."""
        if self.learning_rate == "optimal":
            # Bottou 2012, section 5.2. The first step can move a weight by
            # alpha ** -0.25, a typical size. scikit-learn makes the same choice,
            # but reads a slope of -4 as 1, so its modified_huber starts faster.
            # A batch takes the step of its last row. Its decay then shrinks a weight
            # to zero at most, for each alpha up to 1.
            first = self.alpha ** -0.25 / self._steepest_slope
            return 1 / (self.alpha * (1 / (self.alpha * first) + t + rows - 1))
        if self.learning_rate == "invscaling":
            return self.eta0 / (t + 1) ** self.power_t
        if self.learning_rate == "constant":
            return self.eta0
        return self.learning_rate / rows        # a number: a step on the mean gradient

    def _start(self, W, intercept):
        l1_ratio = {"l2": 0.0, "l1": 1.0, "elasticnet": self.l1_ratio, None: 0.0}[self.penalty]
        alpha = 0.0 if self.penalty is None else self.alpha
        return _Weights(W, intercept, alpha * l1_ratio, alpha * (1 - l1_ratio))

    def _intercept_rate(self, X):
        """How far the intercept moves for each step of a weight.

        The intercept occurs in every row. In sparse data a weight occurs in few
        rows, and an intercept with the same step size would swing. scikit-learn
        uses 0.01 for a sparse matrix and 1 for a dense array. The share of cells
        that are not zero gives both, and the same value for a CSR copy.
        """
        if not isinstance(self.learning_rate, str):
            return 1.0
        filled = X.count_nonzero() if sp.issparse(X) else np.count_nonzero(X)
        return max(0.01, filled / (X.shape[0] * X.shape[1]))

    def _pass(self, X, T, weights, loss, t, batch_size, intercept_rate, sample_weight=None,
              cut=1.0, stream=False):
        """One pass over the rows in their order. Returns the sum of the loss."""
        total, scheduled = 0.0, isinstance(self.learning_rate, str)
        for rows, columns, Xb in _batches(X, batch_size):
            value, slope = loss(weights.scores(Xb, columns), T[rows])
            total += value
            if sample_weight is not None:
                slope = slope * sample_weight[rows, None]
            eta = self._step_size(t + rows.start, Xb.shape[0])
            if scheduled and loss is _squared or stream and self.learning_rate == "optimal":
                eta = min(eta, _largest_safe_step(Xb, intercept_rate) / _CURVATURE[loss])
            eta *= cut
            rate = intercept_rate
            if self.learning_rate == "optimal" and Xb.shape[0] > 1:
                # The penalty pulls the weights back from a large first batch, but
                # not the intercept, so a batch moves it by a limited distance.
                rate = min(rate, _INTERCEPT_LIMIT / (self.alpha * Xb.shape[0] * eta))
            weights.step(Xb, columns, slope, eta, rate)
        return total

    def _fit_weights(self, X, T, loss):
        self._check_params()
        X = one_entry_per_cell(X)
        n, d = X.shape
        rng = check_random_state(self.random_state)
        weights = self._start(np.zeros((d, T.shape[1])), np.zeros(T.shape[1]))
        intercept_rate = self._intercept_rate(X)
        scheduled = isinstance(self.learning_rate, str)
        batch_size = self.batch_size
        if self.learning_rate == "optimal" and loss is not _squared:
            # An epoch of one or two large steps jumps over the minimum each time. The
            # squared loss has a limit on the step instead.
            batch_size = min(batch_size, max(1, n // 8))
        best, previous, stale, cuts = np.inf, np.inf, 0, 0
        for epoch in range(self.max_iter):
            order = rng.permutation(n)
            value = self._pass(X[order], T[order], weights, loss, epoch * n, batch_size,
                               intercept_rate, cut=_STEP_CUTS[cuts]) / n
            if self.tol is None:
                continue
            if not scheduled:
                if abs(previous - value) < self.tol * max(1.0, previous):
                    break
                previous = value
                continue
            falls = epoch == 0 or value < best - self.tol * max(1.0, best)
            best = min(best, value)
            stale = 0 if falls else stale + 1
            if stale >= self.n_iter_no_change:
                # The loss is level because the steps jump over the minimum, or
                # because this is the minimum. A smaller step tells which.
                if cuts == len(_STEP_CUTS) - 1:
                    break
                cuts, stale = cuts + 1, 0
        # A diverging fit can end before a weight overflows. A fit that is twice as
        # bad as a prediction of zero did not converge.
        if loss is _squared and not value <= 2 * np.mean(T ** 2):
            raise ValueError(_DIVERGED)
        self.n_iter_ = epoch + 1
        self.t_ = self.n_iter_ * n
        self.step_cut_ = _STEP_CUTS[cuts]
        return weights.finish()

    def _update_weights(self, X, T, W, intercept, loss, sample_weight):
        """One pass over a chunk; a number as learning_rate makes one step of it."""
        self._check_params()
        X = one_entry_per_cell(X)
        weights = self._start(W, intercept)
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
        batch_size = self.batch_size if isinstance(self.learning_rate, str) else X.shape[0]
        self._pass(X, T, weights, loss, self.t_, batch_size, self._intercept_rate(X),
                   sample_weight, cut=self.step_cut_, stream=True)
        return weights.finish()


def one_entry_per_cell(X):
    """X, or a copy with its duplicate CSR entries added up."""
    if sp.issparse(X) and not X.has_canonical_format:
        X = X.copy()
        X.sum_duplicates()
    return X


def _largest_safe_step(X, intercept_rate=1.0):
    """A step size at which the squared loss of the batch cannot grow.

    The steps of the rows add up, so a batch of similar rows can pass the
    minimum. That needs a step above ``2 / L``, where ``L`` is the largest
    eigenvalue of ``X X' + intercept_rate``. ``L`` is at most the largest row
    sum of the absolute values.
    """
    size = abs(X)
    return 1 / (np.max(size @ np.asarray(size.sum(axis=0)).ravel()) + intercept_rate * X.shape[0])


class SGDClassifier(_SGD, ClassifierMixin):
    """Linear classification by mini-batch stochastic gradient descent.

    The models here are not new: ``loss="log"`` is logistic regression and
    ``loss="hinge"`` is a linear SVM. What changes is how they are fit.

    WHY APPROXIMATE THE GRADIENT ON PURPOSE
    ---------------------------------------
    The true gradient sums over every sample, so one step costs a full pass.
    But that sum is an average, and an average can be estimated from a sample:
    a mini-batch gives a noisy gradient for a fraction of the work. Many rough
    steps beat one exact step -- the noise mostly cancels over a sequence of
    updates, and the parameters are moving anyway.

    This is what makes the method scale to data that does not fit in memory,
    and it is what ``partial_fit`` exposes: stream a chunk, learn from it, drop
    the chunk.

    THE LOSSES
    ----------
    With the margin ``m = y*z``, positive when the side is right:

    * ``hinge``: ``max(0, 1 - m)``. Zero once a point is correct AND at least
      a margin away, so correct-and-confident points contribute no gradient at
      all -- the boundary is set by the points near it. Not differentiable at
      the kink; the sub-gradient is used. Use it when only the label matters.
    * ``log``: ``log(1 + exp(-m))``. Never exactly zero, so every point keeps
      nudging forever, but smooth and probabilistic. Use it when you need
      ``predict_proba``.
    * ``modified_huber``: ``max(0, 1 - m)^2``, and ``-4m`` below ``m = -1``
      (Zhang, Damerau and Johnson, JMLR 2, 2002). It is zero for confident
      points like the hinge, and it has probabilities too. A probability is
      exactly 0 or 1 outside the margin, so use it for speed and a clear "no",
      not for calibration.

    With more than two classes, each class is a separate problem against the
    rest. ``predict_proba`` divides the probabilities by their sum.

    THE STEP SIZE
    -------------
    Too large diverges, too small crawls. ``learning_rate`` is one of:

    * ``"optimal"``: ``1 / (alpha * (t0 + t))`` after ``t`` rows (Bottou). It
      starts large and shrinks, and ``alpha`` alone sets it. The first step is
      ``alpha ** -0.25`` divided by the steepest slope of the loss, which is 4
      for ``modified_huber`` and 1 for the others. scikit-learn takes 1 for
      ``modified_huber`` too, so its first step is 4 times larger. A batch uses
      the step of its last row, and it moves the intercept by at most
      ``1 / (16 * alpha)`` when no slope is above 1. In ``fit``, a batch has at
      most an eighth of the rows: with fewer than ``8 * batch_size`` rows, the
      batches are smaller than ``batch_size``.
    * ``"invscaling"``: ``eta0 / (t + 1)^power_t``, for a slower decrease.
    * ``"constant"``: ``eta0``, for a stream whose distribution moves.
    * a number: one step of this size on the MEAN gradient of the batch. The
      other three make a step for each row of the batch, so a batch of 32 rows
      moves 32 times as far.

    With the three named schedules, ``fit`` also divides the step by 5 each time
    the loss stops falling. A large step crosses the space fast and then jumps
    around the minimum; on noisy labels these jumps cost accuracy. The smaller
    steps settle. No single step size does both.

    On scaled dense data, compare the default with ``learning_rate=0.01``. That
    small step stops earlier, and it often predicts better. In
    ``benchmarks/sgd_default_step.py`` the default loses up to 0.08 of accuracy
    against it for few rows, for many classes, or for many columns with few
    informative ones, and up to 0.09 when such columns are not scaled. The number
    0.01 is too small for text.

    ``partial_fit`` sees each chunk once, so it has no loss to compare. There an
    "optimal" step is at most the inverse of the curvature of its batch, which
    is the size that does not jump over the minimum of the batch. After ``fit``,
    it continues with the last, small step.

    THE PENALTY
    -----------
    ``alpha`` is its strength. ``"l2"`` shrinks the weights. ``"l1"`` makes
    weights exactly zero: use it for a small model. ``"elasticnet"`` mixes the
    two with ``l1_ratio``. ``None`` has no penalty; ``alpha`` then sets only the
    "optimal" step.

    WHEN IT STOPS
    -------------
    With a named schedule: when ``n_iter_no_change`` epochs in sequence did not
    lower the best loss by ``tol * max(1, best loss)``, the step becomes 5 times
    smaller. After four such cuts, the next time ends the fit. So a loss that
    still falls never ends it, and neither does a loss that is level only
    because the steps are too large.

    With a number, the step does not change, and the fit ends at the first epoch
    whose loss differs from the one before by less than ``tol * max(1, loss)``.

    The loss of an epoch is the mean over the rows of the sum over the classes.
    With ``tol=None`` all ``max_iter`` epochs run and the step is not cut.

    When the data fits in memory and you want the exact optimum, use
    ``LogisticRegression`` or ``svm.LinearSVC``: they have no step size.
    """

    def __init__(self, loss="hinge", alpha=1e-4, max_iter=1000, tol=1e-3,
                 learning_rate="optimal", batch_size=32, random_state=None,
                 penalty="l2", l1_ratio=0.15, eta0=0.01, power_t=0.25,
                 n_iter_no_change=3):
        self.loss = loss
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.eta0 = eta0
        self.power_t = power_t
        self.n_iter_no_change = n_iter_no_change

    def _loss(self):
        if self.loss not in _CLASSIFIER_LOSSES:
            raise ValueError(f"Unknown loss: {self.loss!r}")
        return _CLASSIFIER_LOSSES[self.loss]

    @property
    def _steepest_slope(self):
        return 4.0 if self.loss == "modified_huber" else 1.0

    def _signs(self, y):
        """One column of -1 and 1 for each output."""
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        return (2.0 * y_idx - 1.0)[:, None] if k == 2 else np.eye(k)[y_idx] * 2 - 1

    def fit(self, X, y):
        _check_not_nan(self)
        self._check_alpha()
        _check_count(self.max_iter, "max_iter")
        X, y = check_X_y(X, y, accept_sparse=True)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        check_two_classes(self, self.classes_)
        W, self.intercept_ = self._fit_weights(X, self._signs(y), self._loss())
        self.coef_ = W.T
        return self

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        """Learn from one chunk and keep the existing coefficients.

        The rows are used once, in their order, in batches of ``batch_size``. The
        step size continues from the rows of the earlier calls (``t_``). When
        ``learning_rate`` is a number, the whole chunk is one batch.
        """
        _check_not_nan(self)
        self._check_alpha()
        X, y = check_X_y(X, y, accept_sparse=True)
        if not hasattr(self, "coef_"):
            if classes is None:
                raise ValueError("classes must be passed on the first call")
            check_two_classes(self, classes)
            self.classes_ = np.asarray(classes)
            self._le = LabelEncoder()
            self._le.classes_ = self.classes_
            k = len(self.classes_)
            n_out = 1 if k == 2 else k
            self.coef_ = np.zeros((n_out, X.shape[1]))
            self.intercept_ = np.zeros(n_out)
        W, self.intercept_ = self._update_weights(
            X, self._signs(y), self.coef_.T, self.intercept_, self._loss(), sample_weight)
        self.coef_ = W.T
        self.t_ += X.shape[0]
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        scores = check_array(X, accept_sparse=True) @ self.coef_.T + self.intercept_
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            # a model saved with one class has no second label to index
            return self.classes_[(scores > 0) * (len(self.classes_) - 1)]
        return self.classes_[np.argmax(scores, axis=1)]

    @property
    def predict_proba(self):
        """Class probabilities, for ``loss="log"`` and ``loss="modified_huber"``."""
        if self.loss not in ("log", "modified_huber"):
            raise AttributeError(
                f"predict_proba is not available with loss={self.loss!r}; use "
                "loss='log' or loss='modified_huber'")
        return self._predict_proba

    def _predict_proba(self, X):
        scores = self.decision_function(X)
        if len(self.classes_) == 1:         # a saved model
            return np.ones((len(scores), 1))
        # modified_huber: Zhang, Damerau and Johnson 2002, appendix B
        positive = sigmoid(scores) if self.loss == "log" else (np.clip(scores, -1, 1) + 1) / 2
        if positive.ndim == 1:
            return np.column_stack([1 - positive, positive])
        total = positive.sum(axis=1, keepdims=True)
        no_class = total == 0           # every class says 0: no class is preferred
        return np.where(no_class, 1 / positive.shape[1], positive / (total + no_class))


class SGDRegressor(_SGD, RegressorMixin):
    """Least squares by mini-batch stochastic gradient descent.

    The loss of a row is half its squared error. ``learning_rate``, ``penalty``
    and the stop rule are those of ``SGDClassifier``, and the default step is
    the number 0.01. With a schedule, a step is never larger than the size at
    which the loss of its batch could grow, and ``fit`` uses ``batch_size`` as it
    is. With a number there is no such limit, and ``fit`` raises a ``ValueError``
    when the weights diverge.

    Scale the features first. Use this class for a stream (``partial_fit``) or
    for very many rows; ``Ridge`` gives the exact optimum when the data fits in
    memory.
    """

    def __init__(self, alpha=1e-4, max_iter=1000, tol=1e-4, learning_rate=0.01,
                 batch_size=32, random_state=None, penalty="l2", l1_ratio=0.15,
                 eta0=0.01, power_t=0.25, n_iter_no_change=3):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.eta0 = eta0
        self.power_t = power_t
        self.n_iter_no_change = n_iter_no_change

    def fit(self, X, y):
        _check_not_nan(self)
        self._check_alpha()
        _check_count(self.max_iter, "max_iter")
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse=True)
        self._set_weights(*self._fit_weights(X, y[:, None], _squared))
        return self

    def _set_weights(self, W, intercept):
        """Store the weights, or raise and keep the ones from before."""
        if not (np.isfinite(W).all() and np.isfinite(intercept).all()):
            raise ValueError(_DIVERGED)
        self.coef_ = W[:, 0]
        self.intercept_ = float(intercept[0])

    def partial_fit(self, X, y, sample_weight=None):
        """Learn from one chunk, as ``SGDClassifier.partial_fit`` does."""
        _check_not_nan(self)
        self._check_alpha()
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse=True)
        coef, intercept = (self.coef_, self.intercept_) if hasattr(self, "coef_") \
            else (np.zeros(X.shape[1]), 0.0)
        self._set_weights(*self._update_weights(
            X, y[:, None], coef[:, None], np.array([intercept]), _squared, sample_weight))
        self.t_ += X.shape[0]
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return check_array(X, accept_sparse=True) @ self.coef_ + self.intercept_
