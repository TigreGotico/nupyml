"""SPRING: subsequence dynamic time warping over a stream."""
import numpy as np

from ..base import BaseEstimator, check_is_fitted


def _frames(x):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("expected (n_frames,) or (n_frames, n_features)")
    if np.isnan(x).any():
        raise ValueError("input contains NaN")
    return x


class SPRING(BaseEstimator):
    """Find the parts of a stream that match a template under dynamic time
    warping (Sakurai, Faloutsos and Yamamuro, 2007, "Stream monitoring under
    the time warping distance").

    Use it to spot a spoken word, a gesture or a shape in a signal as it
    arrives. It keeps one column of the warping table, so each new frame costs
    O(template length) and no past frame is stored. A match may start at any
    frame. The distance is the sum of the local costs along the path and is not
    divided by its length.

    ``threshold`` is the largest distance of a reported match; set it. With the
    default, infinite one, noise is reported as matches, and ``best_`` is the
    useful result. Reported matches do not overlap. Of a group, only the best
    is reported, as soon as no later frame can give a better one. A group is
    all the matches that a chain of overlapping ones connects, so a good match
    that does not touch the reported one can be left out. As in the paper, a
    report cuts the paths that overlap it, so a later distance can be a little
    above the true distance of its range. ``metric`` is the local cost,
    ``"sqeuclidean"`` (as in the paper) or ``"cityblock"``.

    A match is ``(distance, start, end)`` and covers ``stream[start:end]``.
    ``best_`` is the best match of the stream so far, at any threshold.

    ``fit`` stores the template and starts a new stream. ``update`` takes the
    next frames, ``finish`` closes the stream, and ``find`` does a whole signal
    at once without a change to the stream.
    """

    def __init__(self, threshold=np.inf, metric="sqeuclidean"):
        self.threshold = threshold
        self.metric = metric

    def fit(self, X, y=None):
        """``X`` is the template, ``(n_frames,)`` or ``(n_frames, n_features)``."""
        if self.metric not in ("sqeuclidean", "cityblock"):
            raise ValueError(f"unknown metric {self.metric!r}")
        if np.isnan(self.threshold):
            raise ValueError("threshold must be a number, got NaN")
        template = _frames(X)
        if len(template) == 0:
            raise ValueError("the template is empty")
        self.template_ = template.copy()
        self._reset()
        return self

    def _reset(self):
        m = len(self.template_)
        self.distance_ = np.full(m, np.inf)    # d(t, i) of the paper
        self.start_ = np.zeros(m, dtype=int)   # s(t, i)
        self.n_frames_ = 0
        self.best_ = None
        self.candidate_ = None

    def update(self, X):
        """Take the next frames. Return the matches that are now certain."""
        check_is_fitted(self, "template_")
        X = _frames(X)
        if X.shape[1] != self.template_.shape[1]:
            raise ValueError(f"X has {X.shape[1]} features, "
                             f"not {self.template_.shape[1]}")
        found = []
        for frame in X:
            diff = np.abs(frame - self.template_)
            cost = (diff ** 2 if self.metric == "sqeuclidean" else diff).sum(axis=1)
            self._step(cost, found)
        return found

    def _step(self, cost, found):
        t = self.n_frames_
        old_d, old_s = self.distance_.tolist(), self.start_.tolist()
        d, s = [0.0] * len(old_d), [0] * len(old_s)
        # row 0 costs nothing, so a path can start at this frame
        below, below_start = 0.0, t
        for i, c in enumerate(cost.tolist()):
            best, start = below, below_start
            if old_d[i] < best:
                best, start = old_d[i], old_s[i]
            diagonal = old_d[i - 1] if i else 0.0
            if diagonal < best:
                best, start = diagonal, old_s[i - 1] if i else t
            below, below_start = c + best, start
            d[i], s[i] = below, start
        d, s = np.array(d), np.array(s)

        if self.candidate_ is not None:
            distance, _, end = self.candidate_
            # no open path that overlaps the candidate can still beat it
            if np.all((d >= distance) | (s >= end)):
                found.append(self.candidate_)
                self.candidate_ = None
                d[s < end] = np.inf
        if np.isfinite(d[-1]):
            match = (float(d[-1]), int(s[-1]), t + 1)
            if self.best_ is None or d[-1] < self.best_[0]:
                self.best_ = match
            if d[-1] <= self.threshold and (self.candidate_ is None
                                            or d[-1] < self.candidate_[0]):
                self.candidate_ = match
        self.distance_, self.start_ = d, s
        self.n_frames_ = t + 1

    def finish(self):
        """Report the match that is still open and start a new stream."""
        check_is_fitted(self, "template_")
        found = [] if self.candidate_ is None else [self.candidate_]
        self._reset()
        return found

    def find(self, X):
        """All matches in a whole signal, apart from the stream of ``update``."""
        check_is_fitted(self, "template_")
        run = SPRING(self.threshold, self.metric).fit(self.template_)
        return run.update(X) + run.finish()


__all__ = ["SPRING"]
