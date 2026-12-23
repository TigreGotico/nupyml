"""Voice activity detection from a statistical model of the spectrum."""
import numpy as np
from scipy.special import i0e, i1e

from ..base import BaseEstimator, check_is_fitted
from ..utils import check_array


class StatisticalVAD(BaseEstimator):
    """Speech detector from the likelihood ratio of two Gaussian models, with a
    hidden Markov hang-over (Sohn, Kim and Sung, 1999, "A statistical model-based
    voice activity detection"). The equations here are those of the same
    authors' 1998 paper, "Design of a statistical model based voice activity
    detector" (KSCSP '98).

    Use it to find the start and end of speech in noise with no training data:
    it needs only some frames of the noise. Its input is a power spectrogram,
    ``(n_frames, n_bins)``, for example from ``spectrogram``.

    Each DFT coefficient is a complex Gaussian, with variance ``noise_power_``
    in noise and ``noise_power_ (1 + xi)`` in speech. ``xi``, the a priori SNR,
    comes from the decision-directed estimate of Ephraim and Malah (1984) with
    the weight ``alpha``. The frame ratio is the geometric mean over the bins.
    A two-state Markov chain (``a01``: silence to speech, ``a10``: speech to
    silence) then smooths the frames, so that weak ends of words are not cut.

    ``decision_function`` is the log of the posterior odds over the prior odds,
    and ``predict`` is True where it is above ``threshold``. In noise alone the
    score is near 0, a little above it, and the chain brings it down to there
    over some frames after speech. So a lower ``threshold`` gives a longer
    hang-over and more false alarms. The paper tunes it; the default 0.2 was
    set on stationary white noise.

    Choices of this class: ``xi`` has the floor ``xi_min``, and the noise
    variance follows the frames with a soft decision, after Sohn and Sung (1998,
    "A voice activity detector employing soft decision based noise spectrum
    adaptation"), with the smoothing ``noise_smoothing`` (1 keeps it fixed).

    Limits. Give ``fit`` at least 10 frames of the real background (20 is
    better): with 3 frames 5 to 10 % of white noise is reported as speech, and
    with digital silence (zeros) all later noise is. The noise estimate learns
    only from frames that look like noise, so after a sudden rise of the noise
    it reports false speech: 1 to 2 s after a 6 dB step, 11 to 16 s after 10 dB,
    and at 15 dB or more it did not recover within 55 s. Where the background can
    jump, give ``noise_power`` from a noise tracker, for example minimum
    statistics (Martin, 2001, "Noise power spectral density estimation based on
    optimal smoothing and minimum statistics"), to ``predict`` or
    ``partial_decision_function``.

    ``fit`` takes frames of noise only. ``predict`` and ``decision_function``
    start a new signal; ``partial_decision_function`` continues a stream.
    """

    _estimator_tags = {"requires_positive_X": True}

    def __init__(self, threshold=0.2, a01=0.2, a10=0.1, alpha=0.98,
                 xi_min=10 ** -2.5, noise_smoothing=0.98):
        self.threshold = threshold
        self.a01 = a01
        self.a10 = a10
        self.alpha = alpha
        self.xi_min = xi_min
        self.noise_smoothing = noise_smoothing

    def fit(self, X, y=None):
        """Learn the noise variance of each bin from ``(n_frames, n_bins)``
        power spectra of noise, and start a new stream."""
        X = self._check(X)
        self.noise_power_ = np.maximum(X.mean(axis=0), 1e-12)
        self.n_features_in_ = X.shape[1]
        self.state_ = self._start()
        return self

    def _start(self):
        # noise variance, last clean power over the noise, log odds
        return (self.noise_power_, np.zeros_like(self.noise_power_),
                float(np.log(self.a01 / self.a10)))

    def _check(self, X):
        X = check_array(X)
        if len(X) == 0:
            raise ValueError("at least one frame is necessary")
        if (X < 0).any():
            raise ValueError("X is a power spectrum, which is not negative")
        return X

    def decision_function(self, X, noise_power=None):
        """Scores of a signal. ``noise_power``, ``(n_bins,)`` or one row for
        each frame, is a noise variance from outside, for example from a noise
        tracker; it replaces the estimate of this class for these frames. It
        must be positive."""
        check_is_fitted(self, "noise_power_")
        return self._run(self._check(X), self._start(), noise_power)[0]

    def partial_decision_function(self, X, noise_power=None):
        """Scores of the next frames of the stream. After frames with a
        ``noise_power``, the estimate of this class goes on from its last row."""
        check_is_fitted(self, "noise_power_")
        scores, self.state_ = self._run(self._check(X), self.state_, noise_power)
        return scores

    def predict(self, X, noise_power=None):
        return self.decision_function(X, noise_power) > self.threshold

    def _run(self, X, state, given=None):
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} bins, not {self.n_features_in_}")
        noise, clean, odds = state
        if given is not None:
            given = np.asarray(given, float)
            if given.shape not in (X.shape[1:], X.shape):
                raise ValueError(f"noise_power has shape {given.shape}, "
                                 f"not {X.shape[1:]} or {X.shape}")
            if not np.all((given > 0) & np.isfinite(given)):
                raise ValueError("noise_power must be positive and finite")
            given = np.broadcast_to(np.maximum(given, 1e-12), X.shape)
        prior = np.log(self.a01 / self.a10)
        scores = np.empty(len(X))
        for t, power in enumerate(X):
            if given is not None:
                noise = given[t]
            gamma = power / noise                       # a posteriori SNR
            xi = self.alpha * clean + (1 - self.alpha) * np.maximum(gamma - 1, 0)
            xi = np.maximum(xi, self.xi_min)
            v = gamma * xi / (1 + xi)
            ratio = np.mean(v - np.log1p(xi))           # log of the geometric mean
            # odds(t) = (a01 + a11 odds) / (a00 + a10 odds) * ratio
            previous = np.exp(min(odds, 700.0))
            odds = (np.log(self.a01 + (1 - self.a10) * previous)
                    - np.log(1 - self.a01 + self.a10 * previous) + ratio)
            scores[t] = odds - prior
            # MMSE amplitude estimate, squared and over the noise variance
            gain = (np.sqrt(np.pi * v) / 2 / np.maximum(gamma, 1e-12)
                    * ((1 + v) * i0e(v / 2) + v * i1e(v / 2)))
            clean = gain ** 2 * gamma
            # probability that this frame is noise alone, at equal priors
            absent = 1 / (1 + np.exp(np.clip(scores[t], -700, 700)))
            expected = absent * power + (1 - absent) * noise
            if given is None:
                noise = np.maximum(self.noise_smoothing * noise
                                   + (1 - self.noise_smoothing) * expected, 1e-12)
        return scores, (noise, clean, float(odds))


__all__ = ["StatisticalVAD"]
