"""A trend that BENDS at changepoints, plus Fourier seasonality (Taylor, 2018)."""
import numpy as np
from ..base import BaseEstimator, RegressorMixin


class ProphetForecaster(BaseEstimator):
    """A trend that BENDS at changepoints, plus Fourier seasonality (Taylor, 2018).

    Business time series have a trend whose SLOPE changes (a launch, a policy) and
    smooth seasonal cycles. Prophet (Taylor and Letham, 2018) models them by a
    piecewise-LINEAR trend plus Fourier terms, and puts a sparse prior on the
    slope changes so that only a few are used (its documentation, "Trend
    Changepoints"). This class fits the same terms by ordinary least squares with
    no prior. All ``n_changepoints`` evenly spaced changepoints are kept, so
    many of them overfit, and the slope of the last segment sets the forecast.
    There are no holidays and no uncertainty intervals. The series is equally
    spaced; NaN marks a gap. ``seasonality`` is the period.
    """

    _estimator_tags = {"input": "series"}

    def __init__(self, n_changepoints=10, seasonality=0, fourier_order=3):
        self.n_changepoints = n_changepoints
        self.seasonality = seasonality
        self.fourier_order = fourier_order

    def _design(self, t):
        cols = [np.ones_like(t), t]                     # intercept + linear trend
        for cp in self.changepoints_:                   # slope changes (hinges)
            cols.append(np.clip(t - cp, 0, None))
        if self.seasonality:
            for k in range(1, self.fourier_order + 1):
                cols.append(np.sin(2 * np.pi * k * t / self.seasonality))
                cols.append(np.cos(2 * np.pi * k * t / self.seasonality))
        return np.column_stack(cols)

    def fit(self, y):
        y = np.asarray(y, float).ravel()
        self.n_ = len(y)
        t = np.arange(self.n_, dtype=float)
        self.changepoints_ = np.linspace(0, self.n_, self.n_changepoints + 2)[1:-1]
        X = self._design(t)
        seen = ~np.isnan(y)
        if not seen.any():
            raise ValueError("the series has no value that is not NaN")
        self.coef_, *_ = np.linalg.lstsq(X[seen], y[seen], rcond=None)
        return self

    def forecast(self, steps=10):
        t = np.arange(self.n_, self.n_ + steps, dtype=float)
        return self._design(t) @ self.coef_

    def predict(self, t):
        return self._design(np.asarray(t, float)) @ self.coef_


__all__ = ["ProphetForecaster"]
