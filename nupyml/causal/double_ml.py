"""Double / debiased machine learning for a treatment effect"""
import numbers

import numpy as np
from ..base import BaseEstimator, clone
from ..utils import check_array


class DoubleML(BaseEstimator):
    """Double / debiased machine learning for a treatment effect
    (Chernozhukov et al., 2018).

    THE ORTHOGONALISATION
    ---------------------
    You want to control for confounders with flexible ML models, but plugging ML
    predictions straight in biases the effect (regularisation bleaks into the
    estimate). Double ML removes this: fit two nuisance models -- outcome ``E[y|X]``
    and treatment ``E[T|X]`` -- then regress the RESIDUALS of ``y`` on the
    RESIDUALS of ``T``. Partialling both sides out (Frisch-Waugh-Lovell) makes the
    estimate ORTHOGONAL to small nuisance errors, so ML-grade confounder models are
    safe to use. CROSS-FITTING (predict each fold from the others) removes the
    remaining overfitting bias.

    WHAT ``effect_`` ESTIMATES
    --------------------------
    The model is partially linear, ``y = effect * T + g(X) + noise``. When the
    effect is the same for all, ``effect_`` is the average treatment effect. When
    it differs with ``X``, ``effect_`` is the average weighted by the variance of
    ``T`` given ``X``: rows whose treatment is hard to predict count most, and for
    a binary ``T`` the weight is ``p(X) * (1 - p(X))``. For the unweighted average
    of a binary treatment use ``DoublyRobust``. ``cv`` is a
    number of folds, a splitter or (train, test) index pairs whose test parts are
    a partition of the rows.
    """

    def __init__(self, outcome_model=None, treatment_model=None, cv=2,
                 random_state=None):
        self.outcome_model = outcome_model
        self.treatment_model = treatment_model
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, T, y):
        from ..ensemble import RandomForestRegressor
        from ..model_selection import KFold, _check_cv, _partition_folds
        X = check_array(X)
        T = np.asarray(T, float)
        y = np.asarray(y, float)
        om = self.outcome_model or RandomForestRegressor(n_estimators=50,
                                                         random_state=0)
        tm = self.treatment_model or RandomForestRegressor(n_estimators=50,
                                                          random_state=0)
        y_res = np.zeros_like(y)
        t_res = np.zeros_like(T)
        if isinstance(self.cv, numbers.Integral):
            cv = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        else:
            cv = _check_cv(self.cv)
        for train, test in _partition_folds(cv, X, y):
            # cross-fitting: nuisance predictions from the OTHER fold
            y_res[test] = y[test] - clone(om).fit(X[train], y[train]).predict(X[test])
            t_res[test] = T[test] - clone(tm).fit(X[train], T[train]).predict(X[test])
        # effect = slope of residual-y on residual-T
        self.effect_ = float(np.sum(t_res * y_res) / (np.sum(t_res ** 2) + 1e-12))
        return self


__all__ = ["DoubleML"]
