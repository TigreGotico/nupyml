"""Adaptive Prediction Sets for classification (Romano et al., 2020)."""
import numpy as np
from ..base import BaseEstimator, clone, check_is_fitted
from ..utils import check_X_y, check_array, check_random_state
from .conformal import _conformal_quantile


class APS(BaseEstimator):
    """Adaptive Prediction Sets for classification (Romano et al., 2020).

    Split-conformal classification (``ConformalClassifier``) thresholds
    ``1 - p_true`` and can produce badly-sized sets on hard examples. APS instead
    adds up the SORTED class probabilities. The score of a label is the total
    probability of the labels that are more likely than it, plus a uniform random part
    of its own probability. The set holds each label whose score is at most the
    calibrated threshold, so its size ADAPTS to difficulty -- a singleton on easy
    inputs, several labels on ambiguous ones.

    The random part makes the coverage close to the target. On easy data it also leaves
    some sets EMPTY, so the most likely label is always in the set unless
    ``allow_empty=True``. The three forms, all with a coverage of ``1 - alpha`` or more:

    * the default holds the most likely label in every set. It covers a little more than
      the target on easy data, and its coverage has no upper bound.
    * ``allow_empty=True`` is the form of the paper. Its coverage is at most
      ``1 / (n + 1)`` above the target for ``n`` calibration rows, when no two scores
      are equal.
    * ``randomized=False`` counts the full probability of each label and adds one label
      more. The sets are the largest, and the coverage is often near 1.

    With random numbers a second call can give another set for the same row: each call
    draws new ones from the generator that ``random_state`` starts. The same seed, fit
    and calls give the same sets.

    A label of probability 0 comes after all the others. When the true label has
    probability 0 in more than ``alpha`` of the rows, as with a deep tree, no smaller
    set has the coverage, and each set holds every class. ``RAPS`` adds its penalty to
    these labels too, so its sets can be smaller.

    With fewer than ``(1 - alpha) / alpha`` calibration rows (9 for ``alpha=0.1``) no
    threshold has the coverage, and each set holds every class.
    """

    # a model that was saved without the parameters, and with other rules for ties
    randomized = False
    allow_empty = False
    _first_version = True

    def __init__(self, estimator, alpha=0.1, calibration_fraction=0.3,
                 random_state=None, randomized=True, allow_empty=False):
        self.estimator = estimator
        self.alpha = alpha
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.randomized = randomized
        self.allow_empty = allow_empty

    def _penalty(self, n_classes):
        """What the score adds for the label of each rank, the most likely one first."""
        return np.zeros(n_classes)

    def _sums(self, p):
        """The full score of each rank: the probabilities so far and the penalty."""
        return np.cumsum(p, axis=1) + self._penalty(p.shape[1])

    def _ranked_scores(self, proba):
        """The columns from the most to the least likely label, and their scores."""
        order = np.argsort(-proba, axis=1, kind=None if self._first_version else "stable")
        p = np.take_along_axis(proba, order, axis=1)
        scores = self._sums(p)
        if self.randomized:
            if self._first_version:
                raise RuntimeError("This model was saved without randomized=True. "
                                   "Call 'fit' again to use it.")
            scores -= p * self._rng.uniform(size=(len(p), 1))
        if not self._first_version:
            # above each other label: the sum alone ties with the last positive one
            scores = np.where(p <= 1e-12, 2 + self._penalty(proba.shape[1]), scores)
        return order, scores

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self._rng = rng = check_random_state(self.random_state)
        n = len(y)
        n_cal = max(1, int(self.calibration_fraction * n))
        perm = rng.permutation(n)
        cal, tr = perm[:n_cal], perm[n_cal:]
        self.estimator_ = clone(self.estimator).fit(X[tr], y[tr])
        self.classes_ = self.estimator_.classes_
        c2i = {c: i for i, c in enumerate(self.classes_)}
        true = np.array([c2i[label] for label in y[cal]])
        self._first_version = False      # only now: a refused fit keeps the old rules
        order, scores = self._ranked_scores(self.estimator_.predict_proba(X[cal]))
        self.tau_ = _conformal_quantile(scores[order == true[:, None]], 1 - self.alpha)
        return self

    def predict_set(self, X):
        """A set of labels per sample."""
        check_is_fitted(self, "tau_")
        order, scores = self._ranked_scores(self.estimator_.predict_proba(check_array(X)))
        if self.randomized:
            size = (scores <= self.tau_).sum(axis=1)
            if not self.allow_empty:
                size = np.maximum(size, 1)
        else:                            # up to the first label that reaches the threshold
            size = (scores < self.tau_).sum(axis=1) + 1
            if not self._first_version:                  # labels of probability 0 tie
                size = np.maximum(size, (scores <= self.tau_).sum(axis=1))
        return [set(self.classes_[row[:k]]) for row, k in zip(order, size)]

    def predict(self, X):
        return self.estimator_.predict(check_array(X))


__all__ = ["APS"]
