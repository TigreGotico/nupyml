"""Pre-emphasis, the RASTA filter and perceptual linear prediction."""
import numpy as np
from scipy.signal import lfilter, lfilter_zi

from .lpc import levinson_durbin, lpc_to_cepstrum
from .spectral import _frame

_RASTA_NUMERATOR = np.array([0.2, 0.1, 0.0, -0.1, -0.2])


def preemphasis(x, coef=0.97):
    """First difference ``y[n] = x[n] - coef x[n-1]``, with ``y[0] = x[0]``
    (Markel and Gray, 1976, "Linear prediction of speech").

    It lifts the high frequencies by about 6 dB for each octave, against the
    fall of voiced speech, before linear prediction or a filterbank. ``x`` is
    one signal ``(n_samples,)``; apply it before the signal is cut into frames.
    """
    x = np.asarray(x, float)
    y = x.copy()
    y[1:] -= coef * x[:-1]
    return y


def rasta_filter(X, pole=0.98):
    """Band-pass each log band over time (Hermansky and Morgan, 1994, "RASTA
    processing of speech").

    ``X`` is ``(n_frames, n_bands)`` of log energies. The filter is
    ``0.1 (2 + z^-1 - z^-3 - 2 z^-4) / (1 - pole z^-1)``. It removes a fixed
    channel (a constant in the log) and very fast changes. The paper writes it
    with a ``z^4`` advance; this one is causal, so it is four frames later.
    The state starts as if the first frame had always been there, so a constant
    band gives zero from the start.
    """
    X = np.asarray(X, float)
    if len(X) == 0:
        raise ValueError("at least one frame is necessary")
    a = [1.0, -pole]
    zi = lfilter_zi(_RASTA_NUMERATOR, a)
    zi = zi.reshape((-1,) + (1,) * (X.ndim - 1)) * X[:1]
    return lfilter(_RASTA_NUMERATOR, a, X, axis=0, zi=zi)[0]


def _bark_filterbank(sr, n_fft):
    """Critical-band weights ``(n_bands, n_bins)`` and the band centres in Hz."""
    bins = 6 * np.arcsinh(np.arange(n_fft // 2 + 1) * sr / n_fft / 600.0)
    top = 6 * np.arcsinh(sr / 2 / 600.0)
    centres = np.linspace(0, top, int(np.ceil(top)) + 1)
    d = centres[:, None] - bins[None, :]
    weights = np.where(d <= -0.5, 10 ** (2.5 * (d + 0.5)), 10 ** (-(d - 0.5)))
    weights[np.abs(d) < 0.5] = 1.0
    weights[(d < -1.3) | (d > 2.5)] = 0.0
    return weights, 600 * np.sinh(centres / 6)


def _equal_loudness(hz, sr):
    w2 = (2 * np.pi * hz) ** 2
    curve = (w2 + 56.8e6) * w2 ** 2 / ((w2 + 6.3e6) ** 2 * (w2 + 0.38e9))
    if sr / 2 > 5000:
        curve = curve / (w2 ** 3 + 9.58e26)
    return curve


def plp(x, sr=16000, frame_length=256, hop=None, order=5, n_coeffs=None,
        rasta=False):
    """Perceptual linear prediction cepstra (Hermansky, 1990, "Perceptual linear
    predictive (PLP) analysis of speech").

    Each Hamming frame goes through: power spectrum, critical bands about one
    Bark apart, equal-loudness weighting, cube-root (power 0.33) loudness, then
    an all-pole model of ``order`` and its cepstrum. It keeps less of the
    speaker than plain linear prediction does.

    ``rasta=True`` filters the log of the critical bands over time first
    (RASTA-PLP, Hermansky and Morgan, 1994), with :func:`rasta_filter`.

    Returns ``(n_frames, n_coeffs)``; ``n_coeffs`` is ``order + 1`` if not
    given. The centres of the bands are evenly spaced from 0 to the Nyquist
    Bark value, and the two end bands copy their neighbours, as in the paper.
    The paper's convolution with the masking curve is read as
    ``sum P(centre - Omega) Psi(Omega)``, so each band reaches further down in
    frequency than up. The paper uses 20 ms frames; give ``frame_length`` for
    that (320 at 16 kHz).
    """
    x = np.asarray(x, float)
    if len(x) < frame_length:
        raise ValueError("the signal is shorter than one frame")
    hop = hop or frame_length // 4
    weights, hz = _bark_filterbank(sr, frame_length)
    if order >= len(hz):
        raise ValueError(f"order must be less than the {len(hz)} bands")
    n_coeffs = order + 1 if n_coeffs is None else n_coeffs
    frames = _frame(x, frame_length, hop) * np.hamming(frame_length)
    bands = np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ weights.T
    bands = np.maximum(bands, 1e-12)
    if rasta:
        bands = np.exp(rasta_filter(np.log(bands)))
    loudness = (bands * _equal_loudness(hz, sr)) ** 0.33
    loudness[:, 0], loudness[:, -1] = loudness[:, 1], loudness[:, -2]
    # the spectrum is even, so its inverse transform is the autocorrelation
    autocorrelation = np.fft.irfft(loudness, axis=1)[:, :order + 1]
    out = np.empty((len(frames), n_coeffs))
    for t, r in enumerate(autocorrelation):
        a, _, error = levinson_durbin(r)
        out[t] = lpc_to_cepstrum(a, error, n_coeffs)
    return out


__all__ = ["preemphasis", "rasta_filter", "plp"]
