"""Linear prediction and the cepstrum.

The prediction polynomial is ``A(z) = 1 + a[1] z^-1 + ... + a[p] z^-p``, so the
all-pole model of a frame is ``G / A(z)`` and ``x[n]`` is predicted as
``-sum a[k] x[n-k]``. This is the sign of ``scipy.signal.lfilter``.
"""
import numpy as np
from scipy.fft import irfft, rfft


def levinson_durbin(r, order=None):
    """Solve the Toeplitz normal equations of linear prediction in O(order^2)
    (Levinson, 1946, "The Wiener (root mean square) error criterion in filter
    design and prediction"; Durbin, 1960, "The fitting of time-series models").

    ``r`` is the autocorrelation ``r[0], r[1], ...`` of one frame. Returns
    ``(a, k, error)``: the polynomial ``a`` with ``a[0] = 1``, the reflection
    coefficients ``k`` (all below 1 in size for a true autocorrelation) and the
    power of the prediction error.
    """
    r = np.asarray(r, float)
    order = len(r) - 1 if order is None else order
    if not 0 <= order < len(r):
        raise ValueError("order must be from 0 to len(r) - 1")
    if not r[0] > 0:
        raise ValueError("r[0] must be positive: a silent frame has no model")
    a = np.zeros(order + 1)
    a[0] = 1.0
    k = np.zeros(order)
    error = r[0]
    for i in range(1, order + 1):
        # a signal that the lower order predicts exactly has nothing left to fit
        if error <= r[0] * 1e-14:
            break
        k[i - 1] = -np.dot(a[:i], r[i:0:-1]) / error
        a[1:i + 1] += k[i - 1] * a[i - 1::-1]
        error *= max(1.0 - k[i - 1] ** 2, 0.0)
    return a, k, error


def lpc(x, order):
    """Linear prediction coefficients of one frame by the autocorrelation method
    (Makhoul, 1975, "Linear prediction: a tutorial review").

    Returns ``(a, error)``. The frame is used as it is: apply a window first
    (for speech, a Hamming window). The filter ``1 / A(z)`` is then stable.
    Use it for the envelope of a spectrum, apart from the pitch.
    """
    x = np.asarray(x, float)
    if not 0 <= order < len(x):
        raise ValueError("order must be less than the frame length")
    r = np.array([np.dot(x[:len(x) - lag], x[lag:]) for lag in range(order + 1)])
    a, _, error = levinson_durbin(r)
    return a, error


def lpc_to_cepstrum(a, error=1.0, n_coeffs=13):
    """Cepstrum of the all-pole model (Atal, 1974, "Effectiveness of linear
    prediction characteristics of the speech wave for automatic speaker
    identification and verification").

    Returns ``c[0 .. n_coeffs-1]`` of ``log(G / A(z)) = sum c[n] z^-n``, with
    ``c[0] = log G`` and ``G = sqrt(error)``. These are the LPC cepstra of
    speech recognisers. The recursion needs no Fourier transform.
    """
    a = np.asarray(a, float)
    p = len(a) - 1
    c = np.zeros(n_coeffs)
    if n_coeffs:
        c[0] = 0.5 * np.log(error)
    for n in range(1, n_coeffs):
        k = np.arange(max(1, n - p), n)
        c[n] = -np.dot(k * c[k], a[n - k]) / n - (a[n] if n <= p else 0.0)
    return c


def real_cepstrum(x, n_fft=None, floor=1e-12):
    """Inverse transform of the log magnitude spectrum (Bogert, Healy and Tukey,
    1963, "The quefrency alanysis of time series for echoes").

    A filter and its excitation add in the cepstrum, so the slow envelope is at
    low quefrency and a pitch or an echo is a peak at its period. Works on the
    last axis. ``floor`` keeps the log of an empty bin finite. ``n_fft`` pads
    or cuts the frame, as in ``numpy.fft``.
    """
    x = np.asarray(x, float)
    n_fft = x.shape[-1] if n_fft is None else n_fft
    return irfft(np.log(np.maximum(np.abs(rfft(x, n_fft)), floor)), n_fft)


def lpc_to_lsf(a):
    """Line spectral frequencies of a minimum-phase ``A(z)`` (Itakura, 1975,
    "Line spectrum representation of linear predictor coefficients of speech
    signals").

    Returns ``p`` angles in ``(0, pi)``, in increasing order. They are the unit
    circle roots of ``A(z) + z^-(p+1) A(1/z)`` and ``A(z) - z^-(p+1) A(1/z)``.
    Use them to quantise or to interpolate a filter: any increasing set gives a
    stable filter.
    """
    a = np.asarray(a, float)
    if np.any(np.abs(np.roots(a)) >= 1):
        raise ValueError("A(z) is not minimum phase")
    wide = np.append(a, 0.0)
    angles = []
    for poly in (wide + wide[::-1], wide - wide[::-1]):
        w = np.angle(np.roots(poly))
        # the fixed roots at z = 1 and z = -1 are not frequencies
        angles.append(w[(w > 1e-6) & (w < np.pi - 1e-6)])
    out = np.sort(np.concatenate(angles))
    if len(out) != len(a) - 1:
        raise ValueError("A(z) is not minimum phase")
    return out


def lsf_to_lpc(lsf):
    """The polynomial ``A(z)`` of increasing line spectral frequencies, the
    inverse of :func:`lpc_to_lsf`."""
    lsf = np.asarray(lsf, float)
    p = len(lsf)
    polys = []
    for parity in (0, 1):
        roots = np.exp(1j * lsf[parity::2])
        polys.append(np.real(np.poly(np.concatenate([roots, roots.conj()]))))
    P, Q = polys
    if p % 2:
        Q = np.convolve(Q, [1.0, 0.0, -1.0])
    else:
        P, Q = np.convolve(P, [1.0, 1.0]), np.convolve(Q, [1.0, -1.0])
    return (P + Q)[:p + 1] / 2


__all__ = ["levinson_durbin", "lpc", "lpc_to_cepstrum", "real_cepstrum",
           "lpc_to_lsf", "lsf_to_lpc"]
