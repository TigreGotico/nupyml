"""Acoustic echo cancellation: learn the path from loudspeaker to microphone."""
import numpy as np

from ..base import BaseEstimator
from .filters import _signal


def _pair(far, mic):
    far, mic = _signal(far), _signal(mic)
    if far.ndim != 1 or far.shape != mic.shape:
        raise ValueError("far and mic are 1-D arrays of one length")
    return far, mic


class NLMSEchoCanceller(BaseEstimator):
    """Echo canceller by the normalised least-mean-squares filter (Nagumo and
    Noda, 1967, "A learning method for system identification").

    Use it for a short echo path, or as the simple baseline: the cost of each
    sample grows with ``n_taps``, and it converges slowly on speech.
    ``MultidelayEchoCanceller`` and ``KalmanEchoCanceller`` are for the long
    paths of a room.

    ``process(far, mic)`` takes the next samples of the loudspeaker signal and of
    the microphone, and returns the microphone signal less the estimated echo.
    The step is ``mu`` (stable for 0 to 2) over the energy of the last
    ``n_taps`` far-end samples; ``delta`` is a far-end power added to it, so
    that silence gives no large step.

    ``double_talk`` turns on the Geigel rule (Duttweiler, 1978, "A
    twelve-channel digital echo canceler"): learning stops for ``hangover``
    samples when ``|mic|`` reaches ``double_talk`` times the largest of the last
    ``n_taps`` values of ``|far|``. Set it above the gain of the echo path; 0.5
    assumes an echo at least 6 dB below the loudspeaker signal. It is off by
    default, because a loud loudspeaker breaks that assumption.

    ``impulse_response_`` is the learned path. ``fit`` learns nothing; it starts
    a new signal.
    """

    def __init__(self, n_taps=512, mu=0.5, delta=1e-6, double_talk=None,
                 hangover=480):
        self.n_taps = n_taps
        self.mu = mu
        self.delta = delta
        self.double_talk = double_talk
        self.hangover = hangover

    def fit(self, X=None, y=None):
        if self.n_taps < 1:
            raise ValueError("n_taps is at least 1")
        self.impulse_response_ = np.zeros(self.n_taps)
        self.history_ = np.zeros(self.n_taps - 1)
        self.hold_ = 0
        return self

    def process(self, far, mic):
        """Cancel the echo in the next samples of the stream."""
        if not hasattr(self, "history_"):
            self.fit()
        far, mic = _pair(far, mic)
        taps, floor = self.n_taps, self.delta * self.n_taps
        full = np.r_[self.history_, far]
        newest_first = full[::-1].copy()
        h = self.impulse_response_.copy()
        out = np.empty(len(mic))
        hold = self.hold_
        for n in range(len(mic)):
            start = len(mic) - 1 - n
            window = newest_first[start:start + taps]
            out[n] = mic[n] - h @ window
            if self.double_talk is not None:
                if abs(mic[n]) >= self.double_talk * np.abs(window).max() > 0:
                    hold = self.hangover + 1
                if hold:
                    hold -= 1
                    continue
            h += self.mu * out[n] / (floor + window @ window + 1e-30) * window
        self.impulse_response_, self.hold_ = h, hold
        self.history_ = full[len(full) - taps + 1:].copy()
        return out


class _BlockCanceller(BaseEstimator):
    """Overlap-save filtering with the path cut into partitions of one block.

    A subclass gives ``_update(error_spectrum)``, which moves ``weights_``.
    """

    def fit(self, X=None, y=None):
        if self.block_size < 1 or self.n_partitions < 1:
            raise ValueError("block_size and n_partitions are at least 1")
        shape = (self.n_partitions, self.block_size + 1)
        self.weights_ = np.zeros(shape, complex)
        self.spectra_ = np.zeros(shape, complex)
        self.previous_ = np.zeros(self.block_size)
        self.far_ = np.zeros(0)
        self.mic_ = np.zeros(0)
        return self

    def process(self, far, mic):
        """Take the next samples and return the error for each block that is now
        complete. With ``block_size`` samples a call, the output has the length
        of the input; other samples wait for the next call."""
        if not hasattr(self, "weights_"):
            self.fit()
        far, mic = _pair(far, mic)
        far, mic = np.r_[self.far_, far], np.r_[self.mic_, mic]
        size = self.block_size
        done = len(far) // size * size
        out = np.empty(done)
        for start in range(0, done, size):
            part = slice(start, start + size)
            out[part] = self._block(far[part], mic[part])
        self.far_, self.mic_ = far[done:], mic[done:]
        return out

    def _block(self, far, mic):
        size = self.block_size
        spectrum = np.fft.rfft(np.r_[self.previous_, far])
        self.spectra_ = np.vstack([spectrum, self.spectra_[:-1]])
        self.previous_ = far.copy()
        echo = np.fft.irfft((self.spectra_ * self.weights_).sum(axis=0), 2 * size)[size:]
        error = mic - echo
        self._update(np.fft.rfft(np.r_[np.zeros(size), error]), far, mic)
        return error

    def _constrain(self, change):
        """Keep each partition a filter of ``block_size`` taps (no wrap-around)."""
        taps = np.fft.irfft(change, 2 * self.block_size, axis=1)
        taps[:, self.block_size:] = 0
        return np.fft.rfft(taps, axis=1)

    @property
    def impulse_response_(self):
        """The learned path, ``n_partitions * block_size`` taps."""
        taps = np.fft.irfft(self.weights_, 2 * self.block_size, axis=1)
        return taps[:, :self.block_size].ravel()


class MultidelayEchoCanceller(_BlockCanceller):
    """Echo canceller by the multidelay block frequency-domain adaptive filter
    (Soo and Pang, 1990, "Multidelay block frequency domain adaptive filter").

    Use it for a long echo path at a low delay and a low cost. The path, of
    ``n_partitions * block_size`` taps, is cut into partitions of one block; each
    block is filtered by overlap-save, and each frequency bin takes a normalised
    LMS step of size ``mu``. The delay is one block.

    The step of a bin is divided by the far-end energy in that bin over all
    partitions: the larger of its recursive average (weight ``smoothing``) and
    its present value, so that an onset gives no large step. ``delta`` is a
    far-end power added to it. ``double_talk`` and ``hangover`` (in blocks) are
    the Geigel rule of ``NLMSEchoCanceller``, applied to whole blocks.

    ``process(far, mic)`` takes any number of samples; call it with
    ``block_size`` samples to get one block back each time. ``fit`` learns
    nothing; it starts a new signal.
    """

    def __init__(self, block_size=256, n_partitions=8, mu=0.5, smoothing=0.9,
                 delta=1e-6, double_talk=None, hangover=2):
        self.block_size = block_size
        self.n_partitions = n_partitions
        self.mu = mu
        self.smoothing = smoothing
        self.delta = delta
        self.double_talk = double_talk
        self.hangover = hangover

    def fit(self, X=None, y=None):
        super().fit()
        self.power_ = np.zeros(self.block_size + 1)
        self.hold_ = 0
        return self

    def _update(self, error, far, mic):
        now = (np.abs(self.spectra_) ** 2).sum(axis=0)
        self.power_ = self.smoothing * self.power_ + (1 - self.smoothing) * now
        if self.double_talk is not None:
            # the far-end samples that the partitions span
            loudest = np.abs(np.fft.irfft(self.spectra_, axis=1)).max()
            if np.abs(mic).max() >= self.double_talk * loudest > 0:
                self.hold_ = self.hangover + 1
            if self.hold_:
                self.hold_ -= 1
                return
        floor = 2 * self.block_size * self.n_partitions * self.delta + 1e-30
        step = self.mu * error / (np.maximum(self.power_, now) + floor)
        self.weights_ = self.weights_ + self._constrain(np.conj(self.spectra_) * step)


class KalmanEchoCanceller(_BlockCanceller):
    """Echo canceller by the frequency-domain adaptive Kalman filter (Enzner and
    Vary, 2006, "Frequency-domain adaptive Kalman filter for acoustic echo
    control in hands-free telephones"), in the partitioned form (Kuech, Mabande
    and Enzner, 2014, "State-space architecture of the partitioned-block-based
    acoustic echo controller").

    Use it when the user can talk over the loudspeaker: it sets its own step for
    each bin from the uncertainty of the path and the power of what it cannot
    explain, so it takes no step size and no double-talk detector, and it does
    not diverge when the user talks, though the path estimate gets worse. The path
    follows ``h(t+1) = transition * h(t) + noise``; a ``transition`` nearer 1
    means a room that changes less. Where the far end is silent or the user talks,
    the model lets the learned path fade by ``transition`` in each block: with the
    defaults at 16 kHz, half of it is gone after 5.5 s of silence. ``0.9999`` keeps
    it for minutes, but then a sudden change of the path takes far longer to learn.

    Diagonal approximation, as in the paper: each bin of each partition has one
    variance. ``smoothing`` averages the error power, the observation noise.
    ``initial_uncertainty`` is the variance of each bin of the unknown path, so
    near the squared gain that the path can have. The equations follow the
    summary of Seidel, Enzner, Mowlaee and Fingscheidt (2024, "Neural Kalman
    filters for acoustic echo cancellation"), with their process noise model.

    ``process`` and ``fit`` are as in ``MultidelayEchoCanceller``.
    """

    def __init__(self, block_size=256, n_partitions=8, transition=0.998,
                 smoothing=0.5, initial_uncertainty=1.0):
        self.block_size = block_size
        self.n_partitions = n_partitions
        self.transition = transition
        self.smoothing = smoothing
        self.initial_uncertainty = initial_uncertainty

    def fit(self, X=None, y=None):
        super().fit()
        self.uncertainty_ = np.full(self.weights_.shape, float(self.initial_uncertainty))
        self.noise_power_ = np.zeros(self.block_size + 1)
        return self

    def _update(self, error, far, mic):
        half = 0.5                                   # frame shift over FFT length
        X, P, A = self.spectra_, self.uncertainty_, self.transition
        self.noise_power_ = (self.smoothing * self.noise_power_
                             + (1 - self.smoothing) * np.abs(error) ** 2)
        total = half * (np.abs(X) ** 2 * P).sum(axis=0) + self.noise_power_
        gain = half * P * np.conj(X) / (total + 1e-30)
        weights = self.weights_ + self._constrain(gain * error)
        process = (1 - A ** 2) * (P + np.abs(self.weights_) ** 2)
        self.uncertainty_ = A ** 2 * P * (1 - half * np.real(X * gain)) + process
        self.weights_ = A * weights


__all__ = ["NLMSEchoCanceller", "MultidelayEchoCanceller", "KalmanEchoCanceller"]
