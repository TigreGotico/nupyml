"""Start and end of one utterance from energy and zero crossings."""
import numpy as np


def detect_endpoints(x, sr=16000):
    """Find where an isolated utterance starts and ends (Rabiner and Sambur,
    1975, "An algorithm for determining the endpoints of isolated utterances").

    Use it to cut one recorded command out of its silence, with no training.
    It reads 10 ms frames. The first 100 ms must have no speech: they set the
    thresholds. The energy of a frame is the sum of ``|x|``. The word begins
    where the energy passes a low threshold and then reaches a five times
    higher one. It then moves out, by up to 250 ms, over weak sounds with many
    zero crossings, such as /f/ or /s/, if at least three frames have them.

    Use it only on a quiet recording, 20 dB SNR or more. Wide-band hiss has
    many zero crossings, so it moves each end out by the full 250 ms. A word at
    5 dB is not found, and one at 10 dB often is not. A click, or one nonzero sample after digital silence,
    starts the word.

    Returns ``(start, end)`` so that ``x[start:end]`` is the utterance, or
    ``None`` if no frame passes both thresholds. The paper band-passes the signal from 100 to
    4000 Hz first and stops with a warning when the silence is too loud; this
    function does neither, so remove any offset before.
    """
    x = np.asarray(x, float)
    step = sr // 100
    silence = 10
    if len(x) < silence * step:
        raise ValueError("at least 100 ms of signal is necessary")
    frames = x[:len(x) // step * step].reshape(-1, step)
    energy = np.abs(frames).sum(axis=1)
    negative = frames < 0
    crossings = (negative[:, 1:] != negative[:, :-1]).sum(axis=1)

    floor = energy[:silence].mean()
    low = min(0.03 * (energy.max() - floor) + floor, 4 * floor)
    high = 5 * low
    zc = crossings[:silence]
    zc_threshold = min(25.0, zc.mean() + 2 * zc.std())

    start = _onset(energy, low, high)
    if start is None:
        return None
    last = len(energy) - 1
    end = last - _onset(energy[::-1], low, high)

    first = max(0, start - 25)
    before = np.flatnonzero(crossings[first:start] > zc_threshold)
    if len(before) >= 3:
        start = first + before[0]
    after = np.flatnonzero(crossings[end + 1:end + 26] > zc_threshold)
    if len(after) >= 3:
        end = end + 1 + after[-1]
    return int(start) * step, int(end + 1) * step


def _onset(energy, low, high):
    """First frame above ``low`` whose run above ``low`` also passes ``high``."""
    onset = None
    for i, e in enumerate(energy):
        if e <= low:
            onset = None
        else:
            onset = i if onset is None else onset
            if e > high:
                return onset
    return None


__all__ = ["detect_endpoints"]
