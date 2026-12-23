"""Short-time Fourier features: STFT, spectrogram, mel-spectrogram, MFCC.

A single Fourier transform assumes the signal is stationary. Speech and music are
not -- their spectrum changes constantly -- so we chop the signal into short
overlapping frames and Fourier-transform each. The result is a TIME x FREQUENCY
picture, the foundation of essentially all audio features.
"""
import warnings

import numpy as np


def _window(window, n):
    """Periodic form: the symmetric window of ``n + 1`` points without its last."""
    if window is None:
        return np.ones(n)
    if isinstance(window, str):
        if window == "hann":
            return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
        if window == "hamming":
            return np.hamming(n + 1)[:-1]
        if window == "blackman":
            return np.blackman(n + 1)[:-1]
        if window in ("boxcar", "rectangular"):
            return np.ones(n)
    elif isinstance(window, tuple) and len(window) and isinstance(window[0], str):
        if len(window) == 2 and window[0] == "kaiser":
            return np.kaiser(n + 1, window[1])[:-1]
    else:
        w = np.asarray(window, float)
        if w.shape == (n,):
            return w
    raise ValueError(f"window must be 'hann', 'hamming', 'blackman', 'boxcar', "
                     f"'rectangular', None, ('kaiser', beta) or an array of "
                     f"{n} values, got {window!r}")


def _frame(x, frame_length, hop):
    if len(x) < frame_length:
        raise ValueError(f"the signal has {len(x)} samples, fewer than one frame "
                         f"of {frame_length}; pad it")
    n_frames = 1 + (len(x) - frame_length) // hop
    idx = np.arange(frame_length)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]                                    # (n_frames, frame_length)


def stft(x, frame_length=256, hop=None, window="hann"):
    """Short-time Fourier transform: FFT of each windowed frame.

    Returns a complex ``(n_frames, n_freqs)`` array. A window (Hann by default)
    tapers each frame to suppress the spectral leakage that a hard rectangular cut
    would cause. ``hop`` (default ``frame_length//4``) sets the overlap -- the
    time-frequency resolution trade-off lives here.

    ``window`` is ``"hann"``, ``"hamming"``, ``"blackman"``, ``("kaiser", beta)``,
    ``"boxcar"``, ``"rectangular"``, ``None`` (both mean no taper) or an array of
    ``frame_length`` values. Named windows are periodic.

    No padding: samples after the last full frame are not used, and a signal
    shorter than ``frame_length`` raises ``ValueError``.
    """
    x = np.asarray(x, float)
    hop = hop or frame_length // 4
    frames = _frame(x, frame_length, hop)
    return np.fft.rfft(frames * _window(window, frame_length), axis=1)


def istft(S, frame_length=256, hop=None, window="hann"):
    """Invert :func:`stft` by weighted overlap-add (Griffin and Lim, 1984).

    Each frame goes back to time, is multiplied by the window again and added at
    its place; the sum is divided by the sum of the squared windows. For a changed
    spectrogram, this is the signal whose STFT is nearest in the squared error.

    ``frame_length``, ``hop`` and ``window`` must be those of :func:`stft`. The
    result has ``(n_frames - 1) * hop + frame_length`` samples. A sample comes back
    exactly where the sum of squared windows is not zero; where it is below 1e-10
    of its maximum, the result is 0. The first sample under a Hann window is such a
    place: pad the signal with ``frame_length`` zeros at each end before
    :func:`stft` to get every sample back. Without padding, a changed spectrogram
    can give very large values at the ends, where that sum is small; cut off the
    padding to remove them.
    """
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[1] != frame_length // 2 + 1:
        raise ValueError(f"S must be (n_frames, {frame_length // 2 + 1}) for "
                         f"frame_length={frame_length}, got {S.shape}")
    hop = hop or frame_length // 4
    w = _window(window, frame_length)
    frames = np.fft.irfft(S, n=frame_length, axis=1) * w
    x = np.zeros((len(S) - 1) * hop + frame_length)
    norm = np.zeros_like(x)
    for i, frame in enumerate(frames):
        x[i * hop:i * hop + frame_length] += frame
        norm[i * hop:i * hop + frame_length] += w ** 2
    covered = norm > 1e-10 * norm.max()
    x[covered] /= norm[covered]
    x[~covered] = 0.0
    return x


def spectrogram(x, frame_length=256, hop=None, window="hann"):
    """Power spectrogram ``|STFT|^2`` -- energy at each time and frequency."""
    return np.abs(stft(x, frame_length, hop, window)) ** 2


def _mel_filterbank(n_filters, n_fft, sr):
    """Triangular filters equally spaced on the MEL scale (perceptual pitch)."""
    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700.0)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595.0) - 1)

    n_freqs = n_fft // 2 + 1
    mel_pts = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_filters + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)
    fb = np.zeros((n_filters, n_freqs))
    for m in range(1, n_filters + 1):
        lo, mid, hi = bins[m - 1], bins[m], bins[m + 1]
        for k in range(lo, mid):
            if mid > lo:
                fb[m - 1, k] = (k - lo) / (mid - lo)
        for k in range(mid, hi):
            if hi > mid:
                fb[m - 1, k] = (hi - k) / (hi - mid)
        if not fb[m - 1].any():          # the rounded edges left no bin: use exact ones
            left, centre, right = hz_pts[m - 1:m + 2]
            freqs = np.arange(n_freqs) * sr / n_fft
            fb[m - 1] = np.maximum(0, np.minimum((freqs - left) / (centre - left),
                                                 (right - freqs) / (right - centre)))
    empty = int((~fb.any(axis=1)).sum())
    if empty:
        warnings.warn(f"{empty} of {n_filters} mel bands hold no FFT bin; use a "
                      f"longer frame_length or fewer n_filters", stacklevel=3)
    return fb


def mel_spectrogram(x, sr=16000, frame_length=256, hop=None, n_filters=26):
    """Spectrogram warped onto the mel scale -- frequency as the ear hears it.

    Human pitch perception is roughly logarithmic: we resolve low frequencies
    finely and high ones coarsely. Projecting the power spectrogram through
    triangular mel filters mimics that, compressing the spectrum into a
    perceptually meaningful, lower-dimensional representation -- the input to MFCC.

    Band edges are rounded down to FFT bins. A band that this leaves with no bin
    takes its triangle at the exact bin frequencies, the rule of HTK and librosa.
    A band narrower than the bin spacing stays empty and gives a ``UserWarning``.
    """
    ps = spectrogram(x, frame_length, hop)
    fb = _mel_filterbank(n_filters, frame_length, sr)
    return ps @ fb.T                                 # (n_frames, n_filters)


def mfcc(x, sr=16000, frame_length=256, hop=None, n_filters=26, n_coeffs=13):
    """Mel-Frequency Cepstral Coefficients -- the classic speech feature.

    THE PIPELINE
    ------------
    mel-spectrogram -> log -> discrete cosine transform, keep the first few
    coefficients. The log mimics loudness perception; the DCT DECORRELATES the mel
    bands (adjacent mel filters overlap, so their energies are correlated) and
    compacts the spectral ENVELOPE -- the slowly-varying shape that encodes which
    phoneme was spoken -- into the low-order coefficients, discarding the fine
    detail (pitch, excitation). Keeping ~13 coefficients gives a compact,
    decorrelated descriptor that dominated speech recognition for decades.

    Returns ``(n_frames, n_coeffs)``.
    """
    from scipy.fft import dct
    mel = mel_spectrogram(x, sr, frame_length, hop, n_filters)
    log_mel = np.log(mel + 1e-10)
    return dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_coeffs]


__all__ = ["stft", "istft", "spectrogram", "mel_spectrogram", "mfcc"]
