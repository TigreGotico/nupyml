"""FOCuS: an exact online test for one change of the mean, of any size."""
import numpy as np

from ..base import BaseEstimator


class FOCuS(BaseEstimator):
    """Functional Online CuSUM: CUSUM for every size of change at once.

    Page's CUSUM needs the size of the change in advance, and a moving window
    needs a length. FOCuS needs neither: after each value it has the largest
    Gaussian log-likelihood ratio over all times of one change in the mean and
    all sizes of that change, up or down. Use it on a stream of independent
    values with a stable noise level when you do not know how large the change
    will be. It does not test for a change of variance.

    With ``z`` the values divided by ``std``, ``S_t`` their sum up to ``t`` and
    ``n`` the number seen, the statistic for a change after ``t`` values is

    * known ``mean`` (subtracted from the values first):
      ``(S_n - S_t) ** 2 / (2 (n - t))``, for ``0 <= t < n``;
    * unknown ``mean``:
      ``t (n - t) / (2 n) * (mean before - mean after) ** 2``, for ``0 < t < n``.

    Both are the logarithm of the likelihood ratio. The paper calls twice this
    value the likelihood-ratio statistic, so a threshold for that statistic is
    twice the ``threshold`` here. Only a time ``t`` whose point ``(t, S_t)`` is
    a vertex of the convex hull of these points can give the largest value, so
    only those vertices are kept: on average a number that grows with
    ``log n``. The result is exact. A steady trend in the data keeps many more,
    so each step then costs more.

    Differences from the paper: the two hulls (changes up and down) are both
    searched at each step, and after an alarm the test starts again from the
    next value. With an unknown ``mean`` it then learns the new level. With a
    known ``mean`` a stream that stays changed raises more alarms.

    Parameters
    ----------
    threshold : float
        Alarm when the statistic reaches this value. It sets the trade between
        false alarms and delay; choose it on data with no change.
    mean : float or None
        The mean before the change. ``None`` means unknown.
    std : float
        The standard deviation of the noise, in the units of the stream.

    Feed a stream with ``update``, one value at a time, or give a whole series
    to ``fit``, which calls ``reset`` and then ``update`` for each value. The
    attributes exist after the first of these calls.

    Attributes
    ----------
    drift_detected_ : bool
        True when the last value raised an alarm.
    statistic_ : float
        The statistic after the last value.
    changepoint_ : int or None
        The index, counted from the last ``reset``, of the first value after the
        most probable change. ``None`` while the statistic is zero.
    n_seen_ : int
        The number of values since the last ``reset``.
    alarms_ : list of int
        The index of each value that raised an alarm.
    changepoints_ : list of int
        ``changepoint_`` at each of these alarms.

    Romano, Eckley, Fearnhead and Rigaill (2023), "Fast online changepoint
    detection via functional pruning CUSUM statistics", JMLR 24; arXiv
    2110.08205.
    """

    _estimator_tags = {"input": "series"}

    def __init__(self, threshold=10.0, mean=None, std=1.0):
        self.threshold = threshold
        self.mean = mean
        self.std = std

    def reset(self):
        self.n_seen_ = 0
        self.statistic_ = 0.0
        self.changepoint_ = None
        self.drift_detected_ = False
        self.alarms_ = []
        self.changepoints_ = []
        self._restart()
        return self

    def fit(self, X, y=None):
        x = np.asarray(X, float)
        if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
            raise ValueError("X must be a non-empty 1-D series of finite numbers")
        self.reset()
        for value in x:
            self.update(value)
        return self

    def _restart(self):
        self._n = 0
        self._sum = 0.0
        self._origin = 0.0
        # vertices (t, S_t): lower hull for a rise, upper hull for a fall
        self._lower = [(0, 0.0)]
        self._upper = [(0, 0.0)]

    def update(self, value):
        if not self.threshold > 0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if not (self.std > 0 and np.isfinite(self.std)):
            raise ValueError(f"std must be positive and finite, got {self.std}")
        if self.mean is not None and not np.isfinite(self.mean):
            raise ValueError(f"mean must be finite or None, got {self.mean}")
        if np.ndim(value) != 0 or not np.isfinite(value):
            raise ValueError(f"value must be one finite number, got {value!r}")
        if not hasattr(self, "n_seen_"):
            self.reset()

        known = self.mean is not None
        if self._n == 0:
            # An unknown mean cancels out, so measure from the first value: the
            # sums stay small and keep their precision on a large offset.
            self._origin = float(self.mean if known else value)
        self._n += 1
        self.n_seen_ += 1
        self._sum += (float(value) - self._origin) / float(self.std)
        n, total = self._n, self._sum

        best, best_t = 0.0, None
        for hull, sign in ((self._lower, 1), (self._upper, -1)):
            _add_vertex(hull, n, total, sign, known)
            for t, s in hull[:-1]:
                # a product overflows to inf, which is an alarm; ``**`` raises
                if known:
                    gap = total - s
                    stat = gap * gap / (2 * (n - t))
                elif t == 0:
                    continue
                else:
                    gap = s - t * total / n
                    stat = gap * gap * n / (2 * t * (n - t))
                if stat > best:
                    best, best_t = stat, t

        start = self.n_seen_ - n
        self.statistic_ = best
        self.changepoint_ = None if best_t is None else start + best_t
        self.drift_detected_ = bool(best >= self.threshold)
        if self.drift_detected_:
            self.alarms_.append(self.n_seen_ - 1)
            self.changepoints_.append(self.changepoint_)
            self._restart()
        return self


def _add_vertex(hull, t, s, sign, known):
    """Add ``(t, s)`` to a lower (``sign`` 1) or upper (``sign`` -1) hull.

    With a known mean, zero after the shift, a rise also needs a positive slope:
    the first vertex goes when the new sum is not above it.
    """
    while hull:
        tb, sb = hull[-1]
        if len(hull) > 1:
            ta, sa = hull[-2]
            keep = sign * (sb - sa) * (t - ta) < sign * (s - sa) * (tb - ta)
        else:
            keep = not known or sign * (s - sb) > 0
        if keep:
            break
        hull.pop()
    hull.append((t, s))
