"""Change of sampling rate by a rational factor."""
from math import gcd

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..base import BaseEstimator
from .filters import _signal

_CHUNK = 1 << 22          # numbers in each matrix product, to bound the memory


def _design(up, down, taps):
    """The reduced factors and the filter at the rate ``up * fs``."""
    if up < 1 or down < 1 or up != int(up) or down != int(down):
        raise ValueError("up and down are positive integers")
    up, down = int(up), int(down)
    common = gcd(up, down)
    up, down = up // common, down // common
    if taps is None:
        widest = max(up, down)
        if widest == 1:
            return up, down, np.ones(1)
        half = 10 * widest
        taps = np.sinc(np.arange(-half, half + 1) / widest) * np.kaiser(2 * half + 1, 5.0)
        taps = taps / taps.sum()
    taps = _signal(taps)
    if taps.ndim != 1 or len(taps) % 2 == 0:
        raise ValueError("taps is a 1-D filter of odd length")
    return up, down, taps * up


def _phases(taps, up):
    """One row for each phase, the taps reversed to meet samples in time order."""
    length = -(-len(taps) // up)
    padded = np.zeros(length * up)
    padded[:len(taps)] = taps
    return padded.reshape(length, up).T[:, ::-1]


def _interpolate(phases, x, first, at):
    """Outputs at the times ``at``, counted in samples of the rate ``up * fs``,
    with the filter delay included. ``x`` starts at input sample ``first``."""
    up, length = phases.shape
    newest = at // up - first
    # zeros for the samples before the start and after the end of the signal
    before = max(length - 1 - int(newest.min(initial=0)), 0)
    after = max(int(newest.max(initial=0)) - len(x) + 1, 0)
    padded = np.r_[np.zeros(before), x, np.zeros(after)]
    windows = sliding_window_view(padded, length)
    out = np.empty(len(at))
    rows = max(_CHUNK // length, 1)
    for start in range(0, len(at), rows):
        part = slice(start, start + rows)
        out[part] = np.einsum("ij,ij->i", windows[newest[part] + before - length + 1],
                              phases[at[part] % up])
    return out


def resample_poly(x, up, down, taps=None):
    """Change the rate of a 1-D signal by ``up / down`` with a polyphase filter
    (Bellanger, Bonnerot and Coudreuse, 1976, "Digital filtering by polyphase
    network: application to sample-rate alteration and filter banks").

    Use it to bring 48 kHz (``1, 3``) or 44.1 kHz (``160, 441``) audio to
    16 kHz. Conceptually it inserts ``up - 1`` zeros between samples, filters
    out what would alias and keeps each ``down``-th sample; the polyphase form
    computes only the samples that stay. The delay of the filter is removed, the
    signal counts as zero outside its ends, and the result has
    ``ceil(len(x) * up / down)`` samples.

    ``taps`` is a filter of odd length at the rate ``up * fs``, with gain 1 at
    0 Hz. The default is a windowed sinc with the cutoff at the lower Nyquist
    frequency, ``20 * max(up, down) + 1`` taps and a Kaiser window of beta 5,
    the default of ``scipy.signal.resample_poly``.
    """
    x = _signal(x)
    if x.ndim != 1:
        raise ValueError("x is one signal, a 1-D array")
    up, down, taps = _design(up, down, taps)
    at = np.arange(-(-len(x) * up // down)) * down + (len(taps) - 1) // 2
    return _interpolate(_phases(taps, up), x, 0, at)


class Resampler(BaseEstimator):
    """``resample_poly`` for a stream.

    Use it for audio that arrives in blocks. ``process`` returns the outputs
    whose input has arrived, so the stream runs late by half the filter length;
    ``flush`` ends the signal and returns the rest. All outputs, joined, equal
    ``resample_poly`` of the joined input, for any block sizes. ``fit`` learns
    nothing; it starts a new signal.
    """

    def __init__(self, up=1, down=3, taps=None):
        self.up = up
        self.down = down
        self.taps = taps

    def fit(self, X=None, y=None):
        self.up_, self.down_, taps = _design(self.up, self.down, self.taps)
        self.phases_ = _phases(taps, self.up_)
        self.delay_ = (len(taps) - 1) // 2
        self.history_ = np.zeros(0)
        self.n_in_ = 0
        self.n_out_ = 0
        return self

    def _emit(self, stop):
        """Outputs from ``n_out_`` to ``stop``; then drop the input they used."""
        at = np.arange(self.n_out_, max(stop, self.n_out_)) * self.down_ + self.delay_
        out = _interpolate(self.phases_, self.history_,
                           self.n_in_ - len(self.history_), at)
        self.n_out_ += len(at)
        oldest = (self.n_out_ * self.down_ + self.delay_) // self.up_ \
            - self.phases_.shape[1] + 1
        drop = max(oldest - (self.n_in_ - len(self.history_)), 0)
        self.history_ = self.history_[drop:].copy()
        return out

    def process(self, x):
        """Take the next input samples and return the outputs that are ready."""
        if not hasattr(self, "history_"):
            self.fit()
        x = _signal(x)
        if x.ndim != 1:
            raise ValueError("x is one signal, a 1-D array")
        self.history_ = np.r_[self.history_, x]
        self.n_in_ += len(x)
        # output m needs the input sample (m * down + delay) // up
        return self._emit((self.n_in_ * self.up_ - 1 - self.delay_) // self.down_ + 1)

    def flush(self):
        """End the signal: return the last outputs and start a new signal."""
        if not hasattr(self, "history_"):
            self.fit()
        out = self._emit(-(-self.n_in_ * self.up_ // self.down_))
        self.fit()
        return out


__all__ = ["resample_poly", "Resampler"]
