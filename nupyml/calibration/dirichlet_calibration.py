"""Dirichlet calibration of multiclass probabilities."""
import numpy as np
from scipy import optimize, special

from ..base import BaseEstimator, check_is_fitted
from ..utils import check_array


class DirichletCalibration(BaseEstimator):
    """Calibrate multiclass probabilities with a linear map of their logarithms.

    Kull, Perello-Nieto, Kängsepp, Silva Filho, Song and Flach, 2019, "Beyond
    temperature scaling: obtaining well-calibrated multiclass probabilities
    with Dirichlet calibration". The calibrated probabilities are
    ``softmax(W ln(p) + c)``. Use it for a model with three or more classes
    when one temperature is too little: each class can be corrected on its own.
    Fit it on data that the model did not train on.

    ``reg_lambda`` penalises the off-diagonal entries of W and ``reg_mu``
    (default: the same value) the intercept c (the "ODIR" penalty of the
    paper), added to the mean log loss. The rows of the input are scaled to sum
    to 1 and values are clipped away from 0.

    Attributes: ``classes_``, ``coef_`` (W), ``intercept_`` (c).
    """

    _estimator_tags = {"requires_positive_X": True}

    def __init__(self, reg_lambda=1e-3, reg_mu=None, max_iter=1000):
        self.reg_lambda = reg_lambda
        self.reg_mu = reg_mu
        self.max_iter = max_iter

    def _log(self, probs):
        p = check_array(probs)
        if (p < 0).any():
            raise ValueError("probabilities must be non-negative")
        p = np.clip(p, 1e-12, None)
        return np.log(p / p.sum(axis=1, keepdims=True))

    def fit(self, probs, y):
        """``probs`` has one column for each class, in sorted label order."""
        x = self._log(probs)
        classes, index = np.unique(y, return_inverse=True)
        n, k = x.shape
        if len(index) != n:
            raise ValueError("probs and y need the same number of rows")
        if len(classes) != k:
            raise ValueError(f"{k} columns but {len(classes)} classes in y")
        target = np.eye(k)[index]
        off = ~np.eye(k, dtype=bool)
        weight_w = self.reg_lambda / max(1, k * (k - 1)) * off
        weight_c = (self.reg_lambda if self.reg_mu is None else self.reg_mu) / k

        def loss(theta):
            w, c = theta[:k * k].reshape(k, k), theta[k * k:]
            z = x @ w.T + c
            log_p = z - special.logsumexp(z, axis=1, keepdims=True)
            value = (-(target * log_p).sum() / n + (weight_w * w ** 2).sum()
                     + weight_c * (c ** 2).sum())
            error = (np.exp(log_p) - target) / n
            gradient = np.r_[(error.T @ x + 2 * weight_w * w).ravel(),
                             error.sum(axis=0) + 2 * weight_c * c]
            return value, gradient

        start = np.r_[np.eye(k).ravel(), np.zeros(k)]
        result = optimize.minimize(loss, start, jac=True, method="L-BFGS-B",
                                   options={"maxiter": self.max_iter,
                                            "ftol": 1e-12, "gtol": 1e-8})
        self.classes_ = classes
        self.coef_ = result.x[:k * k].reshape(k, k)
        self.intercept_ = result.x[k * k:]
        return self

    def transform(self, probs):
        """Calibrated probabilities, one column for each class of ``classes_``."""
        check_is_fitted(self, "coef_")
        x = self._log(probs)
        if x.shape[1] != len(self.classes_):
            raise ValueError(f"expected {len(self.classes_)} columns")
        return special.softmax(x @ self.coef_.T + self.intercept_, axis=1)


__all__ = ["DirichletCalibration"]
