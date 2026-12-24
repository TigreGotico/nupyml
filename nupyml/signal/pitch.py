"""Fundamental frequency by the YIN method."""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def yin(x, sr=16000, fmin=50.0, fmax=500.0, frame_length=None, hop=None,
        threshold=0.1):
    """Pitch of each frame (de Cheveigne and Kawahara, 2002, "YIN, a fundamental
    frequency estimator for speech and music").

    Use it for the pitch of one voice or instrument, with no training. For each
    lag the squared difference between a window and its shifted copy is divided
    by the mean over the shorter lags. The period is the first dip below
    ``threshold``, or the deepest dip if none is, refined by a parabola through
    the raw difference.

    ``frame_length`` is the summation window (25 ms if not given) and ``hop``
    is a quarter of it. Frame k starts at sample ``k * hop`` and reads
    ``frame_length + sr / fmin + 1`` samples.

    Limits. In noise the result is often a half or a third of the pitch: in
    white noise, synthetic voices of 70 to 450 Hz had an error above 20 % in
    about 12 % of the frames at 10 dB SNR and in more than half at 5 dB with
    the default ``threshold``. Raise it for a noisy signal: 0.2 gave about 1 %
    or less at 10 dB, and 0.3 under 1 % at 5 dB. A high value can add errors on
    a cleaner signal. ``aperiodicity < threshold`` does not remove every wrong
    frame. A tone above ``fmax`` gives a multiple
    of its period (600 Hz gives 300 Hz, with a low aperiodicity).

    Returns ``(f0, aperiodicity)``. ``f0`` is in Hz and is NaN for a frame
    with no variation. ``aperiodicity`` is the normalised difference at the
    chosen lag: near 0 for a periodic frame and near 1 for noise, so
    ``aperiodicity < threshold`` is a voiced decision.

    These are steps 1 to 5 of the paper. Step 6, a second search round each
    frame, is not here, and the dip is chosen from the sampled values, not from
    interpolated ones.
    """
    x = np.asarray(x, float)
    if x.ndim != 1 or np.isnan(x).any():
        raise ValueError("x must be one signal without NaN")
    if not 0 < fmin < fmax <= sr / 2:
        raise ValueError("0 < fmin < fmax <= sr / 2 is necessary")
    if np.isnan(threshold).any():
        raise ValueError("threshold must be a number, got NaN")
    window = frame_length or int(round(0.025 * sr))
    hop = hop or max(1, window // 4)
    tau_min, tau_max = int(sr // fmax), int(np.ceil(sr / fmin))
    span = window + tau_max + 1
    if len(x) < span:
        raise ValueError(f"at least {span} samples are necessary")
    frames = np.lib.stride_tricks.sliding_window_view(x, span)[::hop]
    # blocks of frames keep the memory small for a long signal
    blocks = [_yin_frames(frames[i:i + 512], sr, window, tau_min, tau_max, threshold)
              for i in range(0, len(frames), 512)]
    f0, aperiodicity = zip(*blocks)
    return np.concatenate(f0), np.concatenate(aperiodicity)


def _yin_frames(frames, sr, window, tau_min, tau_max, threshold):
    # d(tau) = energy of the window + energy of the shifted window - 2 correlation
    n = next_fast_len(frames.shape[1] + window)
    spectrum = rfft(frames, n) * np.conj(rfft(frames[:, :window], n))
    correlation = irfft(spectrum, n)[:, :tau_max + 2]
    total = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    energy = total[:, window:window + tau_max + 2] - total[:, :tau_max + 2]
    scale = energy[:, :1] + energy
    d = scale - 2 * correlation
    d[d <= 1e-12 * scale] = 0.0                  # rounding of the transform

    cumulative = np.cumsum(d[:, 1:], axis=1)
    normalised = np.ones_like(d)
    np.divide(d[:, 1:] * np.arange(1, tau_max + 2), cumulative,
              out=normalised[:, 1:], where=cumulative > 0)

    rows = np.arange(len(frames))
    search = normalised[:, tau_min:tau_max + 1]
    below = search < threshold
    # the bottom of a dip: the next lag is not lower
    bottom = normalised[:, tau_min + 1:tau_max + 2] >= search
    bottom[:, -1] = True
    in_dip = bottom & (np.arange(search.shape[1]) >= below.argmax(axis=1)[:, None])
    tau = tau_min + np.where(below.any(axis=1), in_dip.argmax(axis=1),
                             search.argmin(axis=1))

    left, mid, right = d[rows, tau - 1], d[rows, tau], d[rows, tau + 1]
    curve = left - 2 * mid + right
    shift = np.divide(0.5 * (left - right), curve, out=np.zeros_like(curve),
                      where=curve > 0)
    f0 = sr / (tau + np.clip(shift, -1, 1))
    f0[cumulative[:, -1] == 0] = np.nan
    return f0, normalised[rows, tau]


__all__ = ["yin"]
