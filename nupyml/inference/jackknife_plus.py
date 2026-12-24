"""Jackknife+ and CV+ regression intervals with a coverage proof"""
import numbers

import numpy as np
from ..base import BaseEstimator, clone, check_is_fitted
from ..utils import check_X_y, check_array, check_random_state
from .conformal import _conformal_quantile


class JackknifePlus(BaseEstimator):
    """Jackknife+ and CV+ regression intervals with a coverage proof
    (Barber et al., 2021).

    Split conformal wastes data (a whole calibration set is never trained on).
    Jackknife+/CV+ uses EVERY point for both: fit K leave-fold-out models, take
    each held-out point's residual ``R_i``, and pair it with the prediction for the new
    point from the model that did not see row ``i``::

        lower = the floor(alpha (n + 1))-th smallest of    mu_{-k(i)}(x) - R_i
        upper = the ceil((1 - alpha)(n + 1))-th smallest of mu_{-k(i)}(x) + R_i

    So the interval widens where the fold models disagree. With ``alpha < 1 / (n + 1)``
    these ranks do not exist and the interval is ``(-inf, inf)``.

    For any model and any distribution the coverage is at least ``1 - 2 alpha`` with
    ``cv = n`` (the exact jackknife+), and at least ``1 - 2 alpha - sqrt(2 / n)`` with
    K equal folds (CV+). It is close to ``1 - alpha`` for a stable model. No row is lost
    to a calibration split, which helps on small datasets. ``cv`` is also a splitter or
    (train, test) index pairs whose test parts are a partition of the rows.
    """

    # the model of each residual; None for a model that was saved without it. With a
    # splitter as cv, such a model keeps its old interval, which has no proof: fit again
    residual_model_ = None

    def __init__(self, estimator, alpha=0.1, cv=5, random_state=None):
        self.estimator = estimator
        self.alpha = alpha
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        from ..model_selection import KFold, _check_cv, _partition_folds
        X, y = check_X_y(X, y, y_numeric=True)
        rng = check_random_state(self.random_state)
        if isinstance(self.cv, numbers.Integral):
            cv = KFold(n_splits=self.cv, shuffle=True,
                       random_state=rng.randint(2 ** 31 - 1))
        else:
            cv = _check_cv(self.cv)
        self.models_ = []
        self.residuals_ = []
        sizes = []
        for tr, te in _partition_folds(cv, X, y):
            m = clone(self.estimator).fit(X[tr], y[tr])
            self.models_.append(m)
            residuals = np.abs(y[te] - m.predict(X[te]))
            self.residuals_.extend(residuals)
            sizes.append(len(residuals))
        self.residuals_ = np.array(self.residuals_)
        self.residual_model_ = np.repeat(np.arange(len(sizes)), sizes)
        return self

    def predict_interval(self, X, coverage=None):
        check_is_fitted(self, "models_")
        X = check_array(X)
        alpha = self.alpha if coverage is None else 1 - coverage
        preds = np.array([m.predict(X) for m in self.models_])   # (K, n)
        model = self.residual_model_
        if model is None and not isinstance(self.cv, numbers.Integral):
            # the fold sizes are not known, so no residual can find its model
            q = np.quantile(self.residuals_, 1 - alpha)
            mean = preds.mean(axis=0)
            return mean - q, mean + q
        if model is None:                # KFold: equal folds, the larger ones first
            folds = np.array_split(self.residuals_, len(self.models_))
            model = np.repeat(np.arange(len(folds)), [len(f) for f in folds])
        residual = self.residuals_[:, None]
        lower, upper = np.empty(len(X)), np.empty(len(X))
        block = max(1, 10 ** 7 // len(model))         # rows of X for one n x block table
        for start in range(0, len(X), block):
            rows = slice(start, start + block)
            centre = preds[:, rows][model]
            lower[rows] = -_conformal_quantile(residual - centre, 1 - alpha)
            upper[rows] = _conformal_quantile(centre + residual, 1 - alpha)
        return lower, upper

    def predict(self, X):
        preds = np.array([m.predict(check_array(X)) for m in self.models_])
        return preds.mean(axis=0)


__all__ = ["JackknifePlus"]
