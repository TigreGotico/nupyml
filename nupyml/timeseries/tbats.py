"""Complex and MULTIPLE seasonality in one state space model (De Livera, 2011)."""
import itertools

import numpy as np
from scipy.optimize import minimize
from ..base import BaseEstimator


class TBATS(BaseEstimator):
    """Complex and MULTIPLE seasonality in one state space model (De Livera, 2011).

    Holt-Winters needs one integer seasonal period. Real series can have several,
    possibly non-integer, cycles at once (daily + weekly, or a 365.25-day year). The
    name lists the parts of the model (De Livera, Hyndman & Snyder, 2011):

    * T, trigonometric seasons. A season is a sum of ``n_harmonics`` waves, two states
      each, instead of one state for each step of the period.
    * B, a Box-Cox transform, for a variance that grows with the level.
    * A, ARMA errors of the order ``arma_order``, for what the rest leaves correlated.
    * T, a trend: ``"linear"``, ``"damped"`` (it fades out) or None.
    * S, the seasons, one for each of ``periods``.

    One error ``e`` drives all states. With ``d`` the ARMA process of ``e``::

        y(t)     = level + phi * slope + seasons + d(t)
        level    = level + phi * slope + alpha * d(t)
        slope    = phi * slope + beta * d(t)
        wave j   = rotate(wave j, 2 pi j / period) + (gamma1, gamma2) * d(t)

    So the level, the slope and the shape of each season ADAPT, at speeds that the
    data choose: ``alpha``, ``beta``, ``gamma`` and the other parameters maximise the
    likelihood, by a local search from one start, or from two with ARMA errors. The model is linear in the states before the first
    value, so for each trial of the parameters a least-squares fit gives these states.

    ``box_cox_lambda=None`` estimates the transform, between 0 (log) and 1 (none). A
    series with a value of 0 or less is not transformed. ``aic_`` compares models of
    one series, for example with other values of ``n_harmonics`` or ``arma_order``. The
    class fits the parts that you name. ``select_tbats`` chooses them by AIC.

    ``method="regression"`` is the static form: least squares on one straight line and
    fixed waves. It is fast, and right when nothing adapts. ``box_cox_lambda=None`` is
    the log there, the trend is always linear, and there are no ARMA errors.
    """

    _estimator_tags = {"input": "series"}
    method = "regression"     # for a model that was saved before the parameters existed
    trend = "linear"
    arma_order = (0, 0)

    def __init__(self, periods=(12,), n_harmonics=3, box_cox_lambda=None, trend="linear",
                 arma_order=(0, 0), method="innovations"):
        self.periods = periods
        self.n_harmonics = n_harmonics
        self.box_cox_lambda = box_cox_lambda
        self.trend = trend
        self.arma_order = arma_order
        self.method = method

    def fit(self, y):
        y = np.asarray(y, float).ravel()
        if self.method not in ("innovations", "regression"):
            raise ValueError(f"method must be 'innovations' or 'regression', not {self.method!r}")
        if self.trend not in ("linear", "damped", None):
            raise ValueError(f"trend must be 'linear', 'damped' or None, not {self.trend!r}")
        self.n_ = len(y)
        self._positive = np.all(y > 0)
        if self.method == "regression":
            self.lambda_ = self.box_cox_lambda or 0.0
            z = _boxcox(y, self.lambda_) if self._positive else y
            t = np.arange(self.n_, dtype=float)
            self.coef_, *_ = np.linalg.lstsq(self._design(t), z, rcond=None)
        else:
            self._maximise(y)
        return self

    def forecast(self, steps=10):
        """The next ``steps`` values (the medians, when a transform is used)."""
        if self.method == "regression":
            z = self._design(np.arange(self.n_, self.n_ + steps, dtype=float)) @ self.coef_
            lam = self.box_cox_lambda or 0.0
        else:
            w, F, _ = self._system(self.params_)
            x, z, lam = self.state_, np.empty(steps), self.lambda_
            for h in range(steps):
                z[h] = w @ x
                x = F @ x
        return _inv_boxcox(z, lam) if self._positive else z

    # -- the innovations model -------------------------------------------------

    def _harmonics(self):
        """``(period, number of waves)`` for each season. A faster wave is an alias."""
        counts = np.broadcast_to(self.n_harmonics, len(self.periods))
        return [(p, min(int(k), int(p // 2))) for p, k in zip(self.periods, counts)]

    def _start(self):
        """Parameter names, start values and the size of the first search steps."""
        p, q = self.arma_order
        rows = [("alpha", 0.1, 0.1)]
        if self.trend:
            rows.append(("beta", 0.01, 0.02))
        if self.trend == "damped":
            rows.append(("phi", 0.98, -0.05))
        for i in range(len(self.periods)):
            rows += [(f"gamma1_{i}", 0.0, 0.01), (f"gamma2_{i}", 0.0, 0.01)]
        rows += [(f"ar_{i}", 0.0, 0.1) for i in range(p)]
        rows += [(f"ma_{i}", 0.0, 0.1) for i in range(q)]
        if self._positive and self.box_cox_lambda is None:
            rows.append(("lambda", 0.5, 0.3))
        return zip(*rows)

    def _system(self, params):
        """``w, F, g`` of the model ``y = w x + e``, then ``x = F x + g e``.

        ``x`` holds the level, the slope, two states for each wave, the last ``p``
        values of ``d`` and the last ``q`` values of ``e``.
        """
        p, q = self.arma_order
        get = params.get
        blocks, w, gain = [np.ones((1, 1))], [1.0], [get("alpha")]
        if self.trend:
            phi = get("phi", 1.0)
            blocks, w = [np.array([[1.0, phi], [0.0, phi]])], [1.0, phi]
            gain.append(get("beta"))
        for i, (period, count) in enumerate(self._harmonics()):
            for angle in 2 * np.pi * np.arange(1, count + 1) / period:
                c, s = np.cos(angle), np.sin(angle)
                blocks.append(np.array([[c, s], [-s, c]]))
                w += [1.0, 0.0]
                gain += [get(f"gamma1_{i}"), get(f"gamma2_{i}")]
        m = len(w)
        arma = [get(f"ar_{i}") for i in range(p)] + [get(f"ma_{i}") for i in range(q)]
        F = np.zeros((m + p + q,) * 2)
        at = 0
        for block in blocks:
            F[at:at + len(block), at:at + len(block)] = block
            at += len(block)
        g = np.concatenate([gain, np.zeros(p + q)])
        F[:m, m:] = np.outer(gain, arma)
        if p:
            F[m, m:], g[m] = arma, 1.0
        if q:
            g[m + p] = 1.0
        for i in [*range(m + 1, m + p), *range(m + p + 1, m + p + q)]:
            F[i, i - 1] = 1.0                            # the older values move on
        return np.array(w + arma), F, g

    def _errors(self, z, w, F, g):
        """``(errors, first state, last state)`` with the best first state."""
        m = len(w) - sum(self.arma_order)                # the ARMA states start at 0
        # column 0 follows z from the state 0; column j the state e_j with no data
        X = np.eye(len(w), 1 + m, 1)
        states = np.empty((len(z), *X.shape))
        step, pushes = F - np.outer(g, w), np.outer(z, g)
        for t, push in enumerate(pushes):
            states[t] = X
            X = step @ X
            X[:, 0] += push
        E = -(w @ states)
        E[:, 0] += z
        first = np.linalg.lstsq(E[:, 1:], -E[:, 0], rcond=None)[0]
        combine = np.concatenate([[1.0], first])
        return E @ combine, first, X @ combine

    def _maximise(self, y):
        names, start, steps = self._start()
        log_y = np.log(y).sum() if self._positive else 0.0
        p, q = self.arma_order

        def transformed(params):
            if not self._positive:
                return y, 1.0
            lam = params.get("lambda", self.box_cox_lambda)
            return _boxcox(y, lam), lam

        def loss(values):
            params = dict(zip(names, values))
            if not (0 <= params.get("lambda", 1) <= 1 and 0.8 <= params.get("phi", 1) <= 1):
                return np.inf
            w, F, g = self._system(params)
            ar = F[len(w) - p - q:len(w) - q, len(w) - p - q:len(w) - q]
            # an old error must fade out; round-off moves the roots at exactly 1
            if (abs(np.linalg.eigvals(F - np.outer(g, w))).max() > 1 + 1e-3
                    or p and abs(np.linalg.eigvals(ar)).max() >= 1):
                return np.inf
            z, lam = transformed(params)
            e, _, _ = self._errors(z, w, F, g)
            return len(z) * np.log(max(e @ e, 1e-20 * (z @ z), 1e-300)) - 2 * (lam - 1) * log_y

        def search(points):
            """Nelder-Mead from the best of ``points``."""
            value, x = min((loss(point), point) for point in points)
            before, x = np.inf, np.array(x)
            while before - value > 0.1:                  # one run can stop too early
                before = value
                best = minimize(loss, x, method="Nelder-Mead", options=dict(
                    initial_simplex=np.vstack([x, x + np.diag(steps)]), adaptive=True,
                    maxiter=200 * len(x), xatol=1e-4, fatol=1e-3))
                x, value = best.x, best.fun
            return value, x

        # start with a slow or a fast level, whichever the data like more
        points = [[alpha, *start[1:]] for alpha in (0.1, 0.5, 0.9)]
        value, x = search(points)
        first_terms = [i for i, name in enumerate(names) if name in ("ar_0", "ma_0")]
        if first_terms:                                  # ARMA errors have several optima
            signs = itertools.product((-0.5, 0, 0.5), repeat=len(first_terms))
            far = [dict(zip(first_terms, values)) for values in signs if any(values)]
            points = [[change.get(i, v) for i, v in enumerate(point)]
                      for point in points for change in far]
            value, x = min(search(points), (value, x), key=lambda found: found[0])
        self.params_ = dict(zip(names, map(float, x)))
        z, self.lambda_ = transformed(self.params_)
        self.resid_, first, self.state_ = self._errors(z, *self._system(self.params_))
        self.sigma2_ = np.mean(self.resid_ ** 2)
        self.aic_ = value + 2 * (len(x) + len(first))

    # -- the static form -------------------------------------------------------

    def _design(self, t):
        cols = [np.ones_like(t), t]
        for p, count in zip(self.periods, np.broadcast_to(self.n_harmonics, len(self.periods))):
            for k in range(1, count + 1):
                cols.append(np.sin(2 * np.pi * k * t / p))
                cols.append(np.cos(2 * np.pi * k * t / p))
        return np.column_stack(cols)


def _boxcox(y, lam):
    return np.log(y) if lam == 0 else np.expm1(lam * np.log(y)) / lam


def _inv_boxcox(z, lam):
    if lam == 0:
        return np.exp(z)
    x = lam * z + 1
    if lam < 0:
        return np.maximum(x, 0) ** (1 / lam)             # no y gives a negative x
    return np.sign(x) * np.abs(x) ** (1 / lam)


__all__ = ["TBATS"]
