"""Pick the exponential-smoothing model by information criterion (Hyndman, 2002)."""
import warnings

import numpy as np
from ..base import BaseEstimator, RegressorMixin


class AutoETS(BaseEstimator, RegressorMixin):
    """Pick the exponential-smoothing model by information criterion (Hyndman, 2002).

    Exponential smoothing is a family: the trend is absent, additive or damped,
    and the season is absent or additive. AutoETS fits these forms and keeps the
    one with the best AIC (Hyndman and Athanasopoulos, Forecasting: Principles
    and Practice, 3rd ed., chapter 8). The initial states come from the first
    season and the smoothing parameters from a coarse grid; neither is fitted by
    maximum likelihood. The AIC counts both. ``phi_`` is the damping factor: 1
    for no damping, else 0.8, 0.9, 0.95 or 0.98.
    ``season_length=1`` disables seasonality.
    """

    _estimator_tags = {"input": "series"}

    def __init__(self, season_length=1):
        self.season_length = season_length

    phi_ = 1.0                       # models saved without it are not damped

    def _fit_ets(self, y, trend, season):
        m = self.season_length
        n = len(y)
        # grid over smoothing params; additive components
        best = None
        alphas = np.linspace(0.1, 0.9, 5)
        betas = np.linspace(0.05, 0.5, 4) if trend else [0.0]
        gammas = np.linspace(0.05, 0.5, 4) if season else [0.0]
        phis = [1.0, 0.8, 0.9, 0.95, 0.98] if trend else [1.0]
        for a in alphas:
            for b in betas:
                for g in gammas:
                    for phi in phis:
                        sse, params = self._run(y, a, b, g, phi, trend, season)
                        # smoothing parameters, variance, then the initial states
                        k = 1 + trend + season + (phi < 1) + 1
                        k += 1 + trend + (m - 1) * season
                        aic = n * np.log(sse / n + 1e-12) + 2 * k
                        if best is None or aic < best[0]:
                            best = (aic, a, b, g, trend, season, params, phi)
        return best

    def _run(self, y, a, b, g, phi, trend, season):
        m = self.season_length
        level = y[0]
        tr = (y[m] - y[0]) / m if trend and len(y) > m else 0.0
        seas = [0.0] * max(m, 1)
        if season:                     # the trend line through the first season
            level = y[:m].mean() - tr * (m + 1) / 2
            seas = list(y[:m] - level - tr * np.arange(1, m + 1))
        sse = 0.0
        for t in range(len(y)):
            s = seas[t % len(seas)] if season else 0.0
            fitted = level + (phi * tr if trend else 0.0) + s
            e = y[t] - fitted
            sse += e * e
            new_level = a * (y[t] - s) + (1 - a) * (level + (phi * tr if trend else 0.0))
            if trend:
                tr = b * (new_level - level) + (1 - b) * phi * tr
            if season:
                seas[t % len(seas)] = g * (y[t] - new_level) + (1 - g) * s
            level = new_level
        if season:                     # seas[0] is the season after the last point
            start = len(y) % m
            seas = seas[start:] + seas[:start]
        return sse, (level, tr, seas)

    def fit(self, y):
        y = np.asarray(y, float).ravel()
        cands = [self._fit_ets(y, False, False)]
        if len(y) > 3:
            cands.append(self._fit_ets(y, True, False))
        if self.season_length > 1 and len(y) > 2 * self.season_length:
            cands.append(self._fit_ets(y, True, True))
            cands.append(self._fit_ets(y, False, True))
        self.best_ = min(cands, key=lambda c: c[0])
        (_, _, _, _, self.trend_, self.season_, self.state_,
         self.phi_) = self.best_
        return self

    def forecast(self, steps=10):
        level, tr, seas = self.state_
        if self.season_ and "phi_" not in vars(self):
            warnings.warn("this saved model does not hold the season of its last point, "
                          "so the season can be shifted; fit again", UserWarning, stacklevel=2)
        out = np.empty(steps)
        damped = np.cumsum(self.phi_ ** np.arange(1, steps + 1))
        for h in range(steps):
            s = seas[h % len(seas)] if self.season_ else 0.0
            out[h] = level + (damped[h] * tr if self.trend_ else 0.0) + s
        return out


__all__ = ["AutoETS"]
