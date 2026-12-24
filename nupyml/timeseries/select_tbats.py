"""Choose the parts of a TBATS model by AIC (De Livera, Hyndman & Snyder, 2011)."""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import f as f_distribution
from .tbats import TBATS


def select_tbats(y, periods=(12,), arma=True):
    """Fit TBATS models with other parts, and return the one with the lowest AIC.

    All combinations are too many, so the search takes one part at a time. Steps 1 and
    3 are from section 3.3 of De Livera, Hyndman & Snyder (2011). Step 2 is not in the
    paper; the ``forecast`` package of the authors makes the same comparison:

    1. WAVES. A linear regression on the first seasons, without their trend, gives a
       start: waves are added until an F-test finds two in a row not significant (p >=
       0.001). The paper stops at the first one, but a square season has no wave 2.
       Then models with a damped trend and the transform are fitted, one season at a
       time and with one more wave each time, until the AIC stops falling.
    2. TREND and TRANSFORM. With these waves: no trend, a linear or a damped one, each
       with and without the Box-Cox transform. The same models without a season also
       take part, so a series with no season gets ``periods=()``.
    3. ARMA ERRORS. A stepwise search finds ``(p, q)`` for the residuals of the best
       model. The model is fitted again with them, and kept if its AIC is lower.

    The result is a fitted ``TBATS``. Its parameters show the choice, and they fit the
    same model on another series. Most positive series take 12 to 20 fits. A series
    with a value of 0 or less has no transform, so it takes about half as many.
    ``arma=False`` leaves out the third step.

    The AIC counts each parameter and each first state. The paper counts one less when
    a parameter is on its limit, for example a damping of 1; this function does not. A
    model with as many parameters and first states as values fits any series, so it
    never wins.
    """
    y = np.asarray(y, float).ravel()
    if len(y) < 4 or not np.all(np.isfinite(y)):
        raise ValueError("select_tbats needs 4 or more values, all finite")
    transforms = (1, None) if np.all(y > 0) else (1,)

    models = {}

    def fitted(**parts):
        key = tuple(sorted(parts.items()))
        if key not in models:
            models[key] = TBATS(**parts).fit(y)
        return models[key]

    def aic(model):
        # state_ has the first states and the ARMA states; the variance is one more
        size = len(model.params_) + len(model.state_) - sum(model.arma_order) + 1
        return model.aic_ if size < len(y) else np.inf

    waves = _significant_waves(np.log(y) if len(transforms) == 2 else y, periods)
    full = dict(periods=tuple(periods), trend="damped", box_cox_lambda=transforms[-1])
    best = fitted(n_harmonics=tuple(waves), **full)
    for i, period in enumerate(periods):
        while waves[i] < period // 2:
            waves[i] += 1
            model = fitted(n_harmonics=tuple(waves), **full)
            if aic(model) >= aic(best):
                waves[i] -= 1
                break
            best = model

    seasons = [dict(periods=tuple(periods), n_harmonics=tuple(waves)),
               dict(periods=(), n_harmonics=())]
    best = min((fitted(trend=trend, box_cox_lambda=lam, **season) for season in seasons
                for trend in (None, "linear", "damped") for lam in transforms),
               key=aic)
    if arma:
        order = arma_order(best.resid_)
        if order != (0, 0):
            model = fitted(**best.get_params() | dict(arma_order=order))
            best = min(best, model, key=aic)
    return best


def _significant_waves(z, periods):
    """The number of waves of each season that an F-test finds, at least 1."""
    # the first seasons, less the average over one long period around each value
    longest = int(round(max(periods, default=1)))
    z = z[:max(4 * longest, 40)]
    t = np.arange(len(z))
    if len(z) > 2 * longest:
        # over an even period, the two ends count half
        window = np.ones(longest) if longest % 2 else np.r_[0.5, np.ones(longest - 1), 0.5]
        inside = slice(len(window) // 2, len(z) - len(window) // 2)
        z, t = z[inside] - np.convolve(z, window / longest, mode="valid"), t[inside]
    else:
        z = z - np.polyval(np.polyfit(t, z, 1), t)

    def fit(columns):
        coef, _, rank, _ = np.linalg.lstsq(columns, z, rcond=1e-9)
        return np.sum((z - columns @ coef) ** 2), rank

    columns = np.ones((len(z), 1))
    error, rank = fit(columns)
    waves = []
    for period in periods:
        count, last = 0, (columns, error, rank)
        for j in range(1, int(period // 2) + 1):
            angle = 2 * np.pi * j * t / period
            wider = np.column_stack([columns, np.cos(angle), np.sin(angle)])
            new_error, new_rank = fit(wider)
            added, left = new_rank - rank, len(z) - new_rank
            if left < 1:
                break
            ratio = (error - new_error) / max(added, 1) / max(new_error / left, 1e-300)
            columns, error, rank = wider, new_error, new_rank
            if added and f_distribution.sf(ratio, added, left) < 0.001:
                count, last = j, (columns, error, rank)
            elif j > count + 1:                          # one wave may be absent, not two
                break
        columns, error, rank = last
        waves.append(max(count, 1))
    return waves


def arma_order(e, largest=5):
    """``(p, q)`` of a stationary ARMA model of ``e`` with the mean 0.

    The stepwise search of Hyndman & Khandakar (2008): start from four small models,
    then change ``p``, ``q`` or both by 1 while the corrected AIC falls.
    """
    e = np.asarray(e, float)
    scores = {}

    def score(order):
        if order not in scores:
            scores[order] = _arma_aicc(e, *order)
        return scores[order]

    best = min([(2, 2), (0, 0), (1, 0), (0, 1)], key=score)
    while True:
        p, q = best
        near = [(p + i, q + j) for i in (0, -1, 1) for j in (0, -1, 1)
                if 0 <= p + i <= largest and 0 <= q + j <= largest]
        best = min(near, key=score)                      # (p, q) is first, and wins a tie
        if best == (p, q):
            return best


def _arma_aicc(e, p, q):
    n, k = len(e), p + q + 1                             # the variance is a parameter too

    def loss(params):
        ar, ma = np.r_[1, -params[:p]], np.r_[1, params[p:]]
        if any(len(poly) > 1 and abs(np.roots(poly)).max() >= 0.99 for poly in (ar, ma)):
            return np.inf
        return n * np.log(max(np.sum(lfilter(ar, ma, e) ** 2) / n, 1e-300))

    value = loss(np.zeros(0)) if k == 1 else minimize(
        loss, np.zeros(p + q), method="Nelder-Mead", options=dict(
            initial_simplex=np.vstack([np.zeros(p + q), 0.2 * np.eye(p + q)]),
            maxiter=400 * k, xatol=1e-4, fatol=1e-4)).fun
    return value + 2 * k * n / (n - k - 1) if n > k + 1 else np.inf


__all__ = ["select_tbats"]
