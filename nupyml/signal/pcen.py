"""Per-channel energy normalisation of filterbank energies."""
import numpy as np
from scipy.signal import lfilter

from ..base import BaseEstimator, TransformerMixin, check_is_fitted
from ..utils import check_array


class PCEN(BaseEstimator, TransformerMixin):
    """Automatic gain control and root compression for each filterbank channel
    (Wang, Getreuer, Hughes, Lyon and Saurous, 2017, "Trainable frontend for
    robust and far-field keyword spotting").

    ``(E / (eps + M)**alpha + delta)**r - delta**r``, where the smoother is
    ``M[t] = (1 - s) M[t-1] + s E[t]``. Use it in place of the log of a mel
    spectrogram when the loudness or the distance of the speaker changes.

    ``X`` is ``(n_frames, n_channels)`` of energies that are not negative.
    This is the form with fixed scalar parameters; the trained form of the
    paper is not here. The paper gives no first value of ``M``; it is ``E[0]``.

    ``transform`` treats ``X`` as a whole signal. ``partial_transform`` takes
    the next frames of a stream and keeps the smoother in ``smooth_``.
    """

    _estimator_tags = {"requires_positive_X": True}

    def __init__(self, s=0.025, alpha=0.98, delta=2.0, r=0.5, eps=1e-6):
        self.s = s
        self.alpha = alpha
        self.delta = delta
        self.r = r
        self.eps = eps

    def fit(self, X, y=None):
        """Record the number of channels and clear the stream. Nothing is learned."""
        self.n_features_in_ = self._check(X).shape[1]
        self.smooth_ = None
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        return self._run(self._check(X), None)[0]

    def partial_transform(self, X):
        """Normalise the next ``(n_frames, n_channels)`` of a stream."""
        X = self._check(X)
        if not hasattr(self, "n_features_in_"):
            self.fit(X)
        out, self.smooth_ = self._run(X, self.smooth_)
        return out

    def _check(self, X):
        X = check_array(X)
        if len(X) == 0:
            raise ValueError("at least one frame is necessary")
        if (X < 0).any():
            raise ValueError("PCEN takes energies, which are not negative")
        return X

    def _run(self, E, last):
        if E.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {E.shape[1]} channels, not {self.n_features_in_}")
        if last is None:
            last = E[0]
        M, _ = lfilter([self.s], [1.0, self.s - 1.0], E, axis=0,
                       zi=(1.0 - self.s) * last[None, :])
        out = (E / (self.eps + M) ** self.alpha + self.delta) ** self.r - self.delta ** self.r
        return out, M[-1]


__all__ = ["PCEN"]
