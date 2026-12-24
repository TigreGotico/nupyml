"""Tests and confidence intervals that stay valid when the data arrives one value at a time."""
import numbers

import numpy as np

from ..base import BaseEstimator
from ..utils import check_array


def _stream(values):
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if values.ndim != 1:
        raise ValueError(f"expected a number or a 1d array, got shape {values.shape}")
    if not values.size:
        raise ValueError("expected at least one value, got an empty array")
    return check_array(values, ensure_2d=False)


class _Stream(BaseEstimator):
    """Fitted state, all of it in names that end in ``_``, exists from the first ``update``."""

    def reset(self):
        """Forget all values."""
        for name in [name for name in vars(self) if name.endswith("_")]:
            delattr(self, name)
        return self


class SPRT(_Stream):
    """Wald's sequential probability ratio test between two simple hypotheses.

    ``update`` adds the log-likelihood ratios ``log p1(x) - log p0(x)`` of new
    observations to a running sum, and stops at the first observation where
    the sum is ``>= log((1 - beta) / alpha)`` (accept H1) or
    ``<= log(beta / (1 - alpha))`` (accept H0). Use it when each observation
    costs time and the two hypotheses are known, for example to accept a wake
    word after as few frames as the evidence permits. For one 0/1 value ``x``
    with success probability ``p0`` or ``p1`` the ratio is
    ``x * log(p1 / p0) + (1 - x) * log((1 - p1) / (1 - p0))``.

    ``alpha`` is the wanted rate of accepting H1 when H0 is true, ``beta`` the
    rate of accepting H0 when H1 is true. The two limits are Wald's
    approximations: the real rates are at most ``alpha / (1 - beta)`` and
    ``beta / (1 - alpha)``, and their sum is at most ``alpha + beta``. These
    bounds need the ratios to be true likelihood ratios; scores of a model
    that is not calibrated give no such bound. A ratio must be finite: minus
    infinity (an observation that H1 gives the probability 0) and plus
    infinity raise ``ValueError``.

    After ``update``: ``llr_`` is the sum, ``n_`` the number of observations
    used, ``decision_`` is 1 (H1), 0 (H0) or None (continue). A decision is
    final: later values change nothing until ``reset``.

    Wald (1945), "Sequential tests of statistical hypotheses".
    """

    _estimator_tags = {"input": "series"}

    def __init__(self, alpha=0.05, beta=0.05):
        self.alpha = alpha
        self.beta = beta

    def fit(self, llr):
        """``reset``, then ``update`` with ``llr``."""
        return self.reset().update(llr)

    def update(self, llr):
        """Add one log-likelihood ratio, or a 1d array of them in time order."""
        if not (self.alpha > 0 and self.beta > 0 and self.alpha + self.beta < 1):
            raise ValueError("alpha and beta must be positive with alpha + beta < 1")
        llr = _stream(llr)
        if not hasattr(self, "n_"):
            self.llr_, self.n_, self.decision_ = 0.0, 0, None
        if self.decision_ is not None:
            return self
        # The sum can overflow only after the first crossing, where it is not used.
        with np.errstate(over="ignore"):
            total = np.cumsum(np.concatenate(([self.llr_], llr)))[1:]
        accept_h1 = total >= np.log((1 - self.beta) / self.alpha)
        stop = np.flatnonzero(accept_h1 | (total <= np.log(self.beta / (1 - self.alpha))))
        last = stop[0] if stop.size else len(llr) - 1
        if stop.size:
            self.decision_ = int(accept_h1[last])
        self.llr_ = float(total[last])
        self.n_ += int(last) + 1
        return self


class BettingConfidenceSequence(_Stream):
    """Confidence interval for the mean of values in [0, 1], valid at every time.

    An ordinary confidence interval holds for one sample size chosen in
    advance. Here the probability that the true mean is ever outside the
    interval, at any number of observations, is at most ``alpha``. So you can
    look after each value and stop when you want, for example to read an A/B
    test while it runs (for paired rewards ``a`` and ``b`` in [0, 1], feed
    ``(a - b + 1) / 2``; the mean 0.5 is "no difference"). The values need one
    common mean given the past; rescale other bounded values to [0, 1] first.

    For each candidate mean ``m`` two gamblers bet on the sign of ``x - m``.
    ``m`` leaves the interval when the wealth of one of them, times 1/2,
    reaches ``1 / alpha``. This is the hedged capital confidence sequence
    (Theorem 3) with the predictable plug-in bets of equation 26, truncated at
    ``c / m`` and ``c / (1 - m)``, and with the running intersection. The
    candidates are ``grid + 1`` equally spaced points, and each end of the
    interval is moved outward to a rejected point, so the grid can only widen
    it, by less than ``1 / grid`` at each end.

    After ``update``: ``lower_`` and ``upper_`` are the interval, ``mean_``
    the sample mean and ``n_`` the number of values. ``lower_ > upper_`` means
    that no mean fits, which points to a mean that changed.

    Waudby-Smith and Ramdas (2023), "Estimating means of bounded random
    variables by betting", arXiv:2010.09686; theorem and equation numbers are
    those of the latest arXiv version.
    """

    _estimator_tags = {"input": "unit_series"}

    def __init__(self, alpha=0.05, c=0.5, grid=1000):
        self.alpha = alpha
        self.c = c
        self.grid = grid

    def fit(self, x):
        """``reset``, then ``update`` with ``x``."""
        return self.reset().update(x)

    def update(self, x):
        """Add one value in [0, 1], or a 1d array of them in time order."""
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < self.c < 1:
            raise ValueError("c must be in (0, 1)")
        if not isinstance(self.grid, numbers.Integral) or self.grid < 1:
            raise ValueError("grid must be an integer of at least 1")
        x = _stream(x)
        if x.min() < 0 or x.max() > 1:
            raise ValueError("values must be in [0, 1]")
        if not hasattr(self, "n_"):
            self.n_, self.sum_, self.sq_dev_ = 0, 0.0, 0.0
            self.lower_, self.upper_ = 0.0, 1.0
            self.log_up_ = np.zeros(self.grid + 1)
            self.log_down_ = np.zeros(self.grid + 1)
        if len(self.log_up_) != self.grid + 1:
            raise ValueError("grid changed after the first update; call reset first")

        # The bet on observation t uses only the values before t.
        t = self.n_ + np.arange(1, len(x) + 1)
        sums = self.sum_ + np.cumsum(x)
        sq_dev = self.sq_dev_ + np.cumsum((x - (0.5 + sums) / (t + 1)) ** 2)
        var_before = (0.25 + np.concatenate(([self.sq_dev_], sq_dev[:-1]))) / t
        bet = np.sqrt(2 * np.log(2 / self.alpha) / (var_before * t * np.log1p(t)))

        m = np.linspace(0, 1, self.grid + 1)
        with np.errstate(divide="ignore"):
            cap_up, cap_down = self.c / m, self.c / (1 - m)
        limit = np.log(2 / self.alpha)
        rows = max(1, 2**20 // len(m))      # bounds the memory of one block
        for start in range(0, len(x), rows):
            gain = x[start:start + rows, None] - m
            b = bet[start:start + rows, None]
            up = self.log_up_ + np.cumsum(np.log1p(np.minimum(b, cap_up) * gain), axis=0)
            down = self.log_down_ + np.cumsum(np.log1p(-np.minimum(b, cap_down) * gain), axis=0)
            self.log_up_, self.log_down_ = up[-1].copy(), down[-1].copy()
            # up falls and down rises with m, so one rejected point rejects all beyond it
            low = m[(up >= limit).any(axis=0)]
            high = m[(down >= limit).any(axis=0)]
            if low.size:
                self.lower_ = max(self.lower_, float(low[-1]))
            if high.size:
                self.upper_ = min(self.upper_, float(high[0]))

        self.n_ += len(x)
        self.sum_ = float(sums[-1])
        self.sq_dev_ = float(sq_dev[-1])
        self.mean_ = self.sum_ / self.n_
        return self
