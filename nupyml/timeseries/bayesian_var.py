"""Bayesian VAR with the Minnesota prior: shrink a VAR toward a random walk."""
import numpy as np

from ..base import BaseEstimator
from ..utils import check_array


def _least_squares(X, y):
    # lstsq drops a direction that is small beside the largest column, so that the units
    # of the columns would count: all columns get the length 1
    size = np.linalg.norm(X, axis=0)
    size[size == 0] = 1
    return np.linalg.lstsq(X / size, y, rcond=None)[0] / size


class BayesianVAR(BaseEstimator):
    """VAR that SHRINKS toward a random walk (Litterman's Minnesota prior, 1986).

    A VAR on many series has more coefficients than short macro samples can pin down,
    so OLS overfits and forecasts badly. The Minnesota prior encodes the belief that
    each series is roughly a RANDOM WALK: it shrinks every coefficient toward zero
    EXCEPT each variable's own first lag (shrunk toward one), with own lags shrunk less
    than cross lags and higher lags shrunk more. The prior standard deviation of the
    coefficient of lag ``l`` of series ``j`` in the equation of series ``i`` is::

        lam / l                             for its own lags, j = i
        lam * theta / l * sigma_i / sigma_j for the other series

    ``sigma_j`` is the residual standard deviation of an AR(p) of series ``j`` alone.
    The ratio puts the series on one scale, so the forecasts do not depend on their
    units. ``lam`` controls the overall tightness and ``theta`` that of the cross
    lags; the intercept is free. With the residual variances fixed at ``sigma_i ** 2``,
    the posterior mean of each equation is a least-squares fit in closed form. The
    variances need at least ``2 * p + 2`` rows.

    ``prior="ridge"`` shrinks toward the same random walk with one penalty
    ``1 / lam ** 2`` for all lags of all series. It has no ``theta``, and it is for
    series that share one unit.
    """

    _estimator_tags = {"input": "multiseries"}
    prior = "ridge"           # for a model that was saved before the parameters existed
    theta = 0.5

    def __init__(self, p=1, lam=0.1, theta=0.5, prior="minnesota"):
        self.p = p
        self.lam = lam
        self.theta = theta
        self.prior = prior

    def fit(self, Y):
        Y = check_array(Y)
        T, k = Y.shape
        if self.prior not in ("minnesota", "ridge"):
            raise ValueError(f"prior must be 'minnesota' or 'ridge', not {self.prior!r}")
        if self.prior == "minnesota" and T < 2 * self.p + 2:
            raise ValueError(f"the Minnesota prior with p={self.p} needs at least "
                             f"{2 * self.p + 2} rows to estimate the residual variances, and "
                             f"there are {T}: use fewer lags, more rows or prior='ridge'")
        rows, targ = [], []
        for t in range(self.p, T):
            rows.append(np.concatenate([[1.0], Y[t - self.p:t][::-1].ravel()]))
            targ.append(Y[t])
        X = np.array(rows); B = np.array(targ)
        # one weight for each coefficient: residual sd of the equation / prior sd
        if self.prior == "ridge":
            weight = np.full((self.p * k, k), 1 / self.lam)
        else:
            lag = np.repeat(np.arange(1, self.p + 1), k)
            sigma = np.array([self._residual_sd(X[:, np.r_[0, 1 + j:X.shape[1]:k]], B[:, j])
                              for j in range(k)])
            own = np.tile(np.eye(k, dtype=bool), (self.p, 1))
            weight = (lag * np.tile(sigma, self.p))[:, None] / self.lam \
                / np.where(own, 1.0, self.theta)
        prior_mean = np.eye(self.p * k, k)                # own first lag -> random walk
        self.coef_ = np.zeros((1 + self.p * k, k))
        for i in range(k):
            # each prior is one more row of the regression: weight * coef = weight * mean
            prior_rows = np.column_stack([np.zeros(self.p * k), np.diag(weight[:, i])])
            self.coef_[:, i] = _least_squares(
                np.vstack([X, prior_rows]),
                np.concatenate([B[:, i], weight[:, i] * prior_mean[:, i]]))
        self.k_ = k
        self._history = Y[-self.p:].copy()
        return self

    @staticmethod
    def _residual_sd(X, y):
        return np.sqrt(np.mean((y - X @ _least_squares(X, y)) ** 2))

    def forecast(self, steps=10):
        hist = list(self._history)
        out = []
        for _ in range(steps):
            x = np.concatenate([[1.0], np.array(hist[-self.p:][::-1]).ravel()])
            pred = x @ self.coef_
            out.append(pred); hist.append(pred)
        return np.array(out)


__all__ = ["BayesianVAR"]
