"""IIR and FIR filter design and filtering."""
import numpy as np
from scipy.signal import lfilter

from ..base import BaseEstimator
from ..utils import check_array


def _signal(x):
    return check_array(x, ensure_2d=False)


def _band(cutoff, btype, fs):
    """The band edges as fractions of the Nyquist frequency, checked."""
    if btype not in ("lowpass", "highpass", "bandpass"):
        raise ValueError(f"btype is lowpass, highpass or bandpass, not {btype!r}")
    edges = np.atleast_1d(np.asarray(cutoff, float)) / (fs / 2)
    count = 2 if btype == "bandpass" else 1
    if edges.shape != (count,) or edges[0] <= 0 or edges[-1] >= 1 \
            or (count == 2 and edges[0] >= edges[1]):
        raise ValueError(f"a {btype} filter takes {count} cutoff(s), in order, "
                         "between 0 and fs / 2")
    return edges


def butterworth(order, cutoff, btype="lowpass", fs=2.0):
    """Butterworth filter (Butterworth, 1930, "On the theory of filter
    amplifiers") as second-order sections.

    The pass band is maximally flat and the gain at each cutoff is -3 dB. Use it
    to limit the band of a signal when a flat pass band matters more than a
    sharp edge. The digital filter comes from the analog prototype through the
    bilinear transform, with the cutoffs prewarped so that they stay in place.

    ``cutoff`` is in the unit of ``fs``; with the default it is a fraction of
    the Nyquist frequency. A band pass takes two cutoffs and has order
    ``2 * order``. The result is ``(n_sections, 6)`` rows of
    ``b0, b1, b2, 1, a1, a2``, the layout of ``scipy.signal``.
    """
    if order < 1:
        raise ValueError("order is at least 1")
    edges = _band(cutoff, btype, fs)
    warped = 2 * np.tan(np.pi * edges / 2)             # s = 2 (z - 1) / (z + 1)
    angle = np.pi * (2 * np.arange(order) + order + 1) / (2 * order)
    prototype = np.exp(1j * angle)
    if btype == "lowpass":
        poles, zeros, gain = warped[0] * prototype, 0, warped[0] ** order
    elif btype == "highpass":
        poles, zeros, gain = warped[0] / prototype, order, 1.0
    else:
        width, centre = warped[1] - warped[0], warped[0] * warped[1]
        half = prototype * width / 2
        root = np.sqrt(half ** 2 - centre)
        poles, zeros, gain = np.r_[half + root, half - root], order, width ** order
    # The analog zeros are all at s = 0, which goes to z = 1. The missing zeros
    # are at infinity, which goes to z = -1.
    gain = gain * np.real(2 ** zeros / np.prod(2 - poles))
    poles = (2 + poles) / (2 - poles)

    real = np.abs(poles.imag) < 1e-10
    reals = np.sort(poles[real].real)
    groups = [np.array([p, p.conjugate()]) for p in poles[~real & (poles.imag > 0)]]
    groups += [reals[i:i + 2] for i in range(0, len(reals), 2)]
    groups.sort(key=lambda g: np.abs(g).max())        # sharpest section last
    sos = np.zeros((len(groups), 6))
    for row, group in zip(sos, groups):
        if btype == "bandpass":
            zero = np.array([1.0, -1.0])
        else:
            zero = np.full(len(group), -1.0 if btype == "lowpass" else 1.0)
        b, a = np.poly(zero), np.real(np.poly(group))
        row[:len(b)] = b
        row[3:3 + len(a)] = a
    sos[0, :3] *= gain
    return sos


def _sections(sos):
    sos = check_array(sos)
    if sos.shape[1] != 6 or not np.all(sos[:, 3] == 1):
        raise ValueError("sos is (n_sections, 6) with a0 = 1 in each row")
    return sos


def sos_filter(sos, x, state=None):
    """Filter the 1-D signal ``x`` with a cascade of second-order sections.

    Use it, not one high-order difference equation, for an IIR filter: the
    sections keep their precision. With ``state`` (``(n_sections, 2)``, zeros
    at the start of a signal) the result is ``(y, new_state)``.
    """
    sos, y = _sections(sos), _signal(x)
    if y.ndim != 1:
        raise ValueError("x is one signal, a 1-D array")
    new = np.zeros((len(sos), 2)) if state is None else np.array(state, float)
    if len(y):                       # lfilter refuses an empty state for no input
        for i, row in enumerate(sos):
            y, new[i] = lfilter(row[:3], row[3:], y, zi=new[i])
    return y if state is None else (y, new)


class SOSFilter(BaseEstimator):
    """Second-order sections that filter a stream block by block.

    Use it for audio that arrives in pieces: the outputs of ``process``, joined,
    equal ``sos_filter`` of the joined input, for any block sizes. ``sos`` comes
    from ``butterworth``. ``fit`` learns nothing; it starts a new signal.
    """

    def __init__(self, sos):
        self.sos = sos

    def fit(self, X=None, y=None):
        self.state_ = np.zeros((len(_sections(self.sos)), 2))
        return self

    def process(self, x):
        """Filter the next samples of the stream."""
        if not hasattr(self, "state_"):
            self.fit()
        out, self.state_ = sos_filter(self.sos, x, self.state_)
        return out


def _steady_state(sos):
    """The state of the cascade after a long constant input of 1."""
    state, level = np.zeros((len(sos), 2)), 1.0
    for row, z in zip(sos, state):
        b, a = row[:3], row[3:]
        out = b.sum() / a.sum()
        z[1] = b[2] - a[2] * out
        z[0] = b[1] - a[1] * out + z[1]
        z *= level
        level *= out
    return state


def filtfilt_sos(sos, x, padlen=None):
    """Zero-phase filtering: run the sections forward, then backward.

    The result has no delay, and its magnitude response is the square of that of
    the filter. Use it on a whole recording; it cannot run on a stream. Each end
    is extended by ``padlen`` samples, reflected through the end value, and each
    pass starts in the steady state of its first sample, as in
    ``scipy.signal.sosfiltfilt``. Gustafsson (1996, "Determining the initial
    states in forward-backward filtering") solves for the initial states
    instead; that method is not here.
    """
    sos, x = _sections(sos), _signal(x)
    if x.ndim != 1:
        raise ValueError("x is one signal, a 1-D array")
    if padlen is None:
        unused = min(np.sum(sos[:, 2] == 0), np.sum(sos[:, 5] == 0))
        padlen = 3 * int(2 * len(sos) + 1 - unused)
    if not 0 <= padlen < len(x):
        raise ValueError(f"the signal must be longer than padlen = {padlen}")
    y = np.r_[2 * x[0] - x[padlen:0:-1], x,
              2 * x[-1] - x[-2:len(x) - padlen - 2:-1]]
    steady = _steady_state(sos)
    for _ in range(2):
        y = sos_filter(sos, y, steady * y[0])[0][::-1]
    return y[padlen:len(y) - padlen]


def kaiser_fir(cutoff, width, attenuation=60.0, btype="lowpass", fs=2.0):
    """Linear-phase FIR filter by the windowed-sinc method with a Kaiser window
    (Kaiser and Schafer, 1980, "On the use of the I0-sinh window for spectrum
    analysis").

    Use it when the phase must stay linear. The ideal impulse response is cut by
    a Kaiser window whose shape and length come from Kaiser's formulas:
    ``width`` is the transition band, in the unit of ``fs``, and
    ``attenuation`` the ripple in dB below 1, in the pass band and in the stop
    band. The formulas are empirical, so the ripple can differ a little from the
    request. The gain is 1 at 0 Hz, at Nyquist or at the band centre. Returns
    the taps; their delay is ``(len - 1) / 2`` samples.
    """
    edges = _band(cutoff, btype, fs)
    width = width / (fs / 2)
    if not 0 < width < 1:
        raise ValueError("width is between 0 and fs / 2")
    a = float(attenuation)
    if a > 50:
        beta = 0.1102 * (a - 8.7)
    elif a > 21:
        beta = 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21)
    else:
        beta = 0.0
    n_taps = max(int(np.ceil((a - 7.95) / (2.285 * np.pi * width) + 1)), 1)
    if btype == "highpass":
        n_taps |= 1                       # an even length has a zero at Nyquist
    n = np.arange(n_taps) - (n_taps - 1) / 2

    def lowpass(edge):
        return edge * np.sinc(edge * n)

    if btype == "lowpass":
        taps, at = lowpass(edges[0]), 0.0
    elif btype == "highpass":
        taps, at = np.sinc(n) - lowpass(edges[0]), 1.0
    else:
        taps, at = lowpass(edges[1]) - lowpass(edges[0]), edges.mean()
    taps = taps * np.kaiser(n_taps, beta)
    return taps / np.sum(taps * np.cos(np.pi * at * n))


__all__ = ["butterworth", "sos_filter", "SOSFilter", "filtfilt_sos", "kaiser_fir"]
