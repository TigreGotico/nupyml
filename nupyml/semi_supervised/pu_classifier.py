"""Positive-Unlabeled learning by the Elkan-Noto method (2008)."""
import numpy as np
from ..base import BaseEstimator, ClassifierMixin, clone, check_is_fitted
from ..utils import check_X_y, check_array, check_random_state, _positive_proba


class PUClassifier(BaseEstimator, ClassifierMixin):
    """Positive-Unlabeled learning by the Elkan-Noto method (2008).

    THE SETTING
    -----------
    You have some POSITIVE examples and a pile of UNLABELED ones -- no confirmed
    negatives (fraud you caught vs everything else; genes known to interact vs the
    rest). Training positive-vs-unlabeled naively is biased, because the unlabeled
    set contains hidden positives.

    THE ELKAN-NOTO CORRECTION
    -------------------------
    Under the "selected completely at random" assumption, a classifier ``g`` trained
    to predict LABELED-vs-unlabeled estimates ``c * P(y=1|x)`` where ``c =
    P(labeled | positive)`` is a constant. Estimate ``c`` as the average ``g`` on
    held-out KNOWN positives, then divide it out: ``P(y=1|x) = g(x) / c``. So a
    single calibration constant turns a biased PU classifier into an unbiased
    posterior.

    ``fit(X, s)`` takes ``s`` with two values of any kind: ``pos_label`` marks a
    labelled positive, and the other value marks an unlabeled row. ``predict`` gives
    ``pos_label`` for a positive and the other value for the rest. The columns of
    ``predict_proba`` follow ``classes_``.

    ``s`` can hold one value, as in a small part of a cross-validation. ``predict`` then
    gives that value for each row. Without a labelled positive ``c`` is unknown, so the
    probabilities are NaN. With positives only they are 1, and ``classes_`` holds
    ``pos_label`` alone, or 0 and 1 when these are the labels.
    """

    _estimator_tags = {"binary_only": True}
    pos_label = 1    # for a model that was saved before its class had the parameter

    def __init__(self, estimator=None, calibration_fraction=0.3, random_state=None,
                 pos_label=1):
        self.estimator = estimator
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.pos_label = pos_label

    def fit(self, X, s):
        from ..linear_model import LogisticRegression
        X, s = check_X_y(X, s)
        found = np.unique(s).tolist()
        names = {*found, self.pos_label}
        if len(names) > 2 or len({isinstance(name, str) for name in names}) > 1:
            raise ValueError(f"s must hold pos_label={self.pos_label!r} and one other "
                             f"value, got {found}")
        self.classes_ = (np.array([0, 1]).astype(s.dtype) if names <= {0, 1}
                         else np.array(sorted(names)))
        s = (s == self.pos_label).astype(int)
        rng = check_random_state(self.random_state)
        base = self.estimator or LogisticRegression(max_iter=500)
        pos = np.where(s == 1)[0]
        n_hold = max(1, int(self.calibration_fraction * len(pos)))
        hold = rng.permutation(pos)[:n_hold]           # held-out known positives
        train_mask = np.ones(len(s), bool); train_mask[hold] = False
        self.g_ = clone(base).fit(X[train_mask], s[train_mask])
        # c = average g on held-out positives = P(labeled | positive)
        self.c_ = float(_positive_proba(self.g_, X[hold]).mean())
        self.c_ = max(self.c_, 1e-3)
        return self

    def _positive(self):
        """Position of ``pos_label`` in ``classes_``."""
        return self.classes_.tolist().index(self.pos_label)

    def predict_proba(self, X):
        check_is_fitted(self, "g_")
        p = _positive_proba(self.g_, check_array(X)) / self.c_   # divide out c
        p = np.clip(p, 0, 1)
        if len(self.classes_) == 1:
            return np.ones((len(p), 1))
        return np.column_stack([1 - p, p] if self._positive() else [p, 1 - p])

    def predict(self, X):
        k = self._positive()
        rest = len(self.classes_) - 1 - k
        return self.classes_[np.where(self.predict_proba(X)[:, k] >= 0.5, k, rest)]


__all__ = ["PUClassifier"]
