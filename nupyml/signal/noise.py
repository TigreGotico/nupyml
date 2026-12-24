"""Noise tracking and suppression on short-time spectra.

Both work frame by frame on ``(n_frames, n_bins)``, for example from ``stft``,
and keep a state, so that a stream can be cut at any frame.
"""
import numpy as np
from scipy.special import exp1, expit

from ..base import BaseEstimator, clone
from ..utils import check_array

# No estimate is below this, so that a division by it, or StatisticalVAD, which
# takes only a positive noise power, works after digital silence.
_FLOOR = 1e-12


def _power(X):
    X = check_array(X)
    if (X < 0).any():
        raise ValueError("X is a power spectrum, which is not negative")
    return X


def _bins(estimator, X):
    if not hasattr(estimator, "n_features_in_"):
        estimator.n_features_in_ = X.shape[1]
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(f"X has {X.shape[1]} bins, not {estimator.n_features_in_}")


class UnbiasedMMSENoiseTracker(BaseEstimator):
    """Noise power in each frequency bin from the unbiased MMSE estimator
    (Gerkmann and Hendriks, 2012, "Unbiased MMSE-based noise power estimation
    with low complexity and low tracking delay").

    Use it to follow noise that changes while someone speaks, at a low cost and
    with a short delay. Each frame gets a probability that speech is present,
    under a fixed a priori SNR of ``prior_snr_db`` and equal priors. The frame
    enters the noise estimate in proportion to the rest, and ``smoothing``
    averages over time. When the probability stays near 1 (its average, with
    weight ``presence_smoothing``, above ``presence_max``), it is capped, so
    that a jump in the noise cannot stop the updates.

    On stationary noise alone it reads about 1 dB low: a large value of the
    noise looks like speech and is kept out of the average. So do not use it as
    the ``noise_power`` of ``StatisticalVAD``, which then takes about half of
    steady noise for speech at its default threshold.

    Choice of this class: the first estimate is the running mean of the first
    ``init_frames`` frames, which should hold noise only.

    ``process(power)`` takes the next frames of a power spectrogram and returns
    the noise power of each, the frame itself included, never below 1e-12.
    ``fit`` learns nothing; it starts a new signal.
    """

    def __init__(self, prior_snr_db=15.0, smoothing=0.8, presence_smoothing=0.9,
                 presence_max=0.99, init_frames=5):
        self.prior_snr_db = prior_snr_db
        self.smoothing = smoothing
        self.presence_smoothing = presence_smoothing
        self.presence_max = presence_max
        self.init_frames = init_frames

    def fit(self, X=None, y=None):
        if not self.init_frames >= 1:
            raise ValueError("init_frames is at least 1")
        self.n_frames_ = 0
        for name in ("n_features_in_", "noise_power_", "presence_"):
            vars(self).pop(name, None)
        return self

    def process(self, power):
        """Noise power for the next frames of the stream."""
        if not hasattr(self, "n_frames_"):
            self.fit()
        power = _power(power)
        _bins(self, power)
        xi = 10 ** (self.prior_snr_db / 10)
        out = np.empty_like(power)
        for t, frame in enumerate(power):
            if self.n_frames_ == 0:
                self.noise_power_ = frame.copy()
                self.presence_ = np.zeros_like(frame)
            elif self.n_frames_ < self.init_frames:
                self.noise_power_ = (self.noise_power_
                                     + (frame - self.noise_power_) / (self.n_frames_ + 1))
            else:
                noise = self.noise_power_
                ratio = frame / np.maximum(noise, 1e-30)
                # P(speech | y) = 1 / (1 + (1 + xi) exp(-ratio xi / (1 + xi)))
                present = expit(ratio * xi / (1 + xi) - np.log1p(xi))
                self.presence_ = (self.presence_smoothing * self.presence_
                                  + (1 - self.presence_smoothing) * present)
                stuck = self.presence_ > self.presence_max
                present = np.where(stuck, np.minimum(present, self.presence_max), present)
                expected = (1 - present) * frame + present * noise
                self.noise_power_ = (self.smoothing * noise
                                     + (1 - self.smoothing) * expected)
            self.noise_power_ = np.maximum(self.noise_power_, _FLOOR)
            self.n_frames_ += 1
            out[t] = self.noise_power_
        return out


def _smooth_bins(values, window):
    """Weighted mean over ``2 w + 1`` neighbouring bins with a Hann window."""
    half = (len(window) - 1) // 2
    return np.convolve(np.pad(values, half, mode="edge"), window, mode="valid")


def _hann(half):
    window = np.hanning(2 * half + 3)[1:-1]
    return window / window.sum()


class MCRANoiseTracker(BaseEstimator):
    """Noise power by minima controlled recursive averaging (Cohen and Berdugo,
    2002, "Noise estimation by minima controlled recursive averaging for robust
    speech enhancement").

    Use it for noise that changes, when the level under speech matters: a bin is
    taken as speech when its smoothed power is ``delta`` times its minimum over
    the last ``window`` to ``2 * window`` frames, and the noise average stops
    there. The defaults are those of the paper for frames 8 ms apart at 16 kHz
    (``window`` 125 frames is 1 s).

    ``alpha_s`` smooths the power in time (after a 3-bin Hann window in
    frequency), ``alpha_p`` the speech presence probability, and ``alpha_d`` is
    the smoothing of the noise where speech is absent.

    ``process(power)`` takes the next frames of a power spectrogram and returns
    for each the estimate after that frame (``lambda(l + 1)`` of the paper), in
    the shape of the input. That is what ``StatisticalVAD`` takes as
    ``noise_power``; raise its ``threshold`` to about 1 then. No estimate is
    below 1e-12. After digital silence the noise is found again within two
    windows. The minimum starts from the first frame alone, so in the first two
    windows some bins can read far too low, and ``StatisticalVAD`` can then report
    noise as speech.
    ``fit`` learns nothing; it starts a new signal.
    """

    def __init__(self, alpha_d=0.95, alpha_s=0.8, alpha_p=0.2, delta=5.0, window=125):
        self.alpha_d = alpha_d
        self.alpha_s = alpha_s
        self.alpha_p = alpha_p
        self.delta = delta
        self.window = window

    def fit(self, X=None, y=None):
        if not self.window >= 1:
            raise ValueError("window is at least 1")
        self.n_frames_ = 0
        for name in ("n_features_in_", "noise_power_", "smoothed_", "minimum_",
                     "next_minimum_", "presence_"):
            vars(self).pop(name, None)
        return self

    def process(self, power):
        """Noise power for the next frames of the stream."""
        if not hasattr(self, "n_frames_"):
            self.fit()
        power = _power(power)
        _bins(self, power)
        weights = _hann(1)
        out = np.empty_like(power)
        for t, frame in enumerate(power):
            local = _smooth_bins(frame, weights)
            if self.n_frames_ == 0:
                self.smoothed_ = local
                self.minimum_, self.next_minimum_ = local.copy(), local.copy()
                self.noise_power_ = frame.copy()
                self.presence_ = np.zeros_like(frame)
            else:
                self.smoothed_ = (self.alpha_s * self.smoothed_
                                  + (1 - self.alpha_s) * local)
                if self.n_frames_ % self.window == 0:
                    self.minimum_ = np.minimum(self.next_minimum_, self.smoothed_)
                    self.next_minimum_ = self.smoothed_.copy()
                else:
                    self.minimum_ = np.minimum(self.minimum_, self.smoothed_)
                    self.next_minimum_ = np.minimum(self.next_minimum_, self.smoothed_)
                speech = self.smoothed_ > self.delta * self.minimum_
                self.presence_ = (self.alpha_p * self.presence_
                                  + (1 - self.alpha_p) * speech)
                keep = self.alpha_d + (1 - self.alpha_d) * self.presence_
                self.noise_power_ = keep * self.noise_power_ + (1 - keep) * frame
            self.noise_power_ = np.maximum(self.noise_power_, _FLOOR)
            self.n_frames_ += 1
            out[t] = self.noise_power_
        return out


def log_mmse_gain(xi, gamma):
    """Gain of the log-spectral amplitude estimator (Ephraim and Malah, 1985,
    "Speech enhancement using a minimum mean-square error log-spectral amplitude
    estimator").

    ``xi / (1 + xi) * exp(E1(v) / 2)`` with ``v = gamma * xi / (1 + xi)``, where
    ``xi`` is the a priori SNR, ``gamma`` the noisy power over the noise power,
    and ``E1`` the exponential integral. The gain multiplies the noisy spectral
    coefficient. It can pass 1 where ``gamma`` is small.
    """
    xi, gamma = np.asarray(xi, float), np.asarray(gamma, float)
    ratio = xi / (1 + xi)
    return ratio * np.exp(0.5 * exp1(np.maximum(ratio * gamma, 1e-12)))


class OMLSAEnhancer(BaseEstimator):
    """Speech enhancement by the optimally modified log-spectral amplitude
    estimator (Cohen and Berdugo, 2001, "Speech enhancement for non-stationary
    noise environments"), or by the plain log-MMSE gain.

    Use it to lower the noise under speech before a recogniser or a listener.
    ``process`` takes the next complex frames of ``stft``, ``(n_frames,
    n_bins)``, and returns them with a real gain on each bin. It does not go
    back to samples; use ``istft`` for that. ``fit`` learns nothing; it
    starts a new signal.

    ``tracker`` estimates the noise: ``MCRANoiseTracker()`` by default, as in
    the paper, or ``UnbiasedMMSENoiseTracker()``. The a priori SNR is the
    decision-directed estimate with the weight ``alpha``, not below
    ``xi_min_db``.

    With ``presence_uncertainty`` the gain is
    ``G_H1 ** p * G_min ** (1 - p)``: ``G_H1`` is ``log_mmse_gain``, ``p`` the
    probability that the bin holds speech and ``G_min`` is ``gain_min_db``. The
    prior of ``p`` comes from the a priori SNR, averaged over time (``beta``),
    over near bins (``local``), over a wider range (``wide``) and over the
    frame; ``zeta_min_db`` to ``zeta_max_db`` is the range of the soft
    decision, ``peak_min_db`` to ``peak_max_db`` that of the frame peak and
    ``q_max`` the largest prior that speech is absent. The defaults are those of
    the paper for frames 8 ms apart at 16 kHz with 257 bins. Without
    ``presence_uncertainty`` the gain is ``log_mmse_gain`` alone.

    Deviations from the paper: the noise estimate of a frame includes that
    frame, and ``xi_min_db`` is a floor that the paper does not set.
    """

    def __init__(self, tracker=None, presence_uncertainty=True, alpha=0.92,
                 xi_min_db=-25.0, gain_min_db=-25.0, beta=0.7, local=1, wide=15,
                 zeta_min_db=-10.0, zeta_max_db=-5.0, peak_min_db=0.0,
                 peak_max_db=10.0, q_max=0.95):
        self.tracker = tracker
        self.presence_uncertainty = presence_uncertainty
        self.alpha = alpha
        self.xi_min_db = xi_min_db
        self.gain_min_db = gain_min_db
        self.beta = beta
        self.local = local
        self.wide = wide
        self.zeta_min_db = zeta_min_db
        self.zeta_max_db = zeta_max_db
        self.peak_min_db = peak_min_db
        self.peak_max_db = peak_max_db
        self.q_max = q_max

    def fit(self, X=None, y=None):
        self.tracker_ = (MCRANoiseTracker() if self.tracker is None
                         else clone(self.tracker)).fit()
        for name in ("n_features_in_", "clean_", "xi_", "zeta_", "frame_zeta_",
                     "peak_"):
            vars(self).pop(name, None)
        return self

    def process(self, spectra):
        """Enhance the next frames of the stream."""
        if not hasattr(self, "tracker_"):
            self.fit()
        spectra = np.asarray(spectra, complex)
        if spectra.ndim != 2:
            raise ValueError("spectra is (n_frames, n_bins)")
        power = _power(np.abs(spectra) ** 2)
        _bins(self, power)
        noise = self.tracker_.process(power)
        out = np.empty_like(spectra)
        for t, frame in enumerate(spectra):
            out[t] = frame * self._gain(power[t] / noise[t])
        return out

    def _gain(self, gamma):
        current = np.maximum(gamma - 1, 0)
        first = not hasattr(self, "xi_")
        previous = current if first else self.clean_
        xi = self.alpha * previous + (1 - self.alpha) * current
        xi = np.maximum(xi, 10 ** (self.xi_min_db / 10))
        gain = log_mmse_gain(xi, gamma)
        self.clean_ = gain ** 2 * gamma
        if first:
            self.zeta_ = np.zeros_like(xi)
            self.frame_zeta_, self.peak_ = 0.0, 10 ** (self.peak_min_db / 10)
        else:
            self.zeta_ = self.beta * self.zeta_ + (1 - self.beta) * self.xi_
        self.xi_ = xi
        if not self.presence_uncertainty:
            return gain
        absent = self._absence()
        # p = 1 / (1 + q / (1 - q) * (1 + xi) * exp(-v))
        v = gamma * xi / (1 + xi)
        present = expit(v - np.log1p(xi) - np.log(absent) + np.log1p(-absent))
        floor = 10 ** (self.gain_min_db / 20)
        return gain ** present * floor ** (1 - present)

    def _absence(self):
        """The a priori probability ``q`` that each bin holds no speech."""
        low, high = 10 ** (self.zeta_min_db / 10), 10 ** (self.zeta_max_db / 10)

        def soft(zeta):
            return np.clip(np.log(np.maximum(zeta, 1e-30) / low) / np.log(high / low), 0, 1)

        local = soft(_smooth_bins(self.zeta_, _hann(self.local)))
        wide = soft(_smooth_bins(self.zeta_, _hann(self.wide)))
        mean = float(self.zeta_.mean())
        if mean <= low:
            frame = 0.0
        elif mean > self.frame_zeta_:
            frame = 1.0
            self.peak_ = float(np.clip(mean, 10 ** (self.peak_min_db / 10),
                                       10 ** (self.peak_max_db / 10)))
        else:
            frame = float(soft(mean / self.peak_))
        self.frame_zeta_ = mean
        # q stays off 0, so that its logarithm is finite
        return np.clip(1 - local * wide * frame, 1e-12, self.q_max)


__all__ = ["UnbiasedMMSENoiseTracker", "MCRANoiseTracker", "log_mmse_gain",
           "OMLSAEnhancer"]
