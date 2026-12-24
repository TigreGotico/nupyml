"""Pre-emphasis, RASTA and PLP: closed forms and a second PLP written as loops."""
import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import freqz

from nupyml.signal import plp, preemphasis, rasta_filter


def test_preemphasis():
    assert np.allclose(preemphasis([1.0, 2.0, 4.0], 0.5), [1.0, 1.5, 3.0])
    assert preemphasis([]).shape == (0,)


def test_rasta_is_the_recursion_of_the_paper():
    X = np.random.RandomState(0).randn(30, 2)
    at = lambda t: X[max(t, 0)]
    y, last = [], 0.0
    for t in range(30):
        last = 0.98 * last + 0.1 * (2 * at(t) + at(t - 1) - at(t - 3) - 2 * at(t - 4))
        y.append(last)
    assert np.allclose(rasta_filter(X), y)


def test_rasta_frequency_response_and_constant():
    impulse = np.r_[0.0, 1.0, np.zeros(2046)]
    w = np.arange(1025) * np.pi / 1024
    _, H = freqz([0.2, 0.1, 0, -0.1, -0.2], [1, -0.9], worN=w)
    assert np.allclose(np.abs(np.fft.rfft(rasta_filter(impulse, pole=0.9))), np.abs(H))
    assert np.allclose(rasta_filter(np.full((10, 3), 7.0)), 0)


def reference_plp(x, sr, n, hop, order, n_coeffs):
    """The steps of Hermansky (1990), one band and one frame at a time."""
    top = 6 * np.log(sr / 2 / 600 + np.sqrt((sr / 2 / 600) ** 2 + 1))
    n_bands = int(np.ceil(top)) + 1
    out = []
    for start in range(0, len(x) - n + 1, hop):
        frame = x[start:start + n] * (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1)))
        power = [abs(sum(frame * np.exp(-2j * np.pi * k * np.arange(n) / n))) ** 2
                 for k in range(n // 2 + 1)]
        phi = []
        for i in range(n_bands):
            centre = i * top / (n_bands - 1)
            total = 0.0
            for k, p in enumerate(power):
                f = k * sr / n / 600
                omega = centre - 6 * np.log(f + np.sqrt(f * f + 1))
                if -1.3 <= omega <= -0.5:
                    total += p * 10 ** (2.5 * (omega + 0.5))
                elif -0.5 < omega < 0.5:
                    total += p
                elif 0.5 <= omega <= 2.5:
                    total += p * 10 ** (-(omega - 0.5))
            w = 2 * np.pi * 600 * np.sinh(centre / 6)
            E = (w**2 + 56.8e6) * w**4 / ((w**2 + 6.3e6)**2 * (w**2 + 0.38e9))
            if sr > 10000:
                E /= w**6 + 9.58e26
            phi.append((E * total) ** 0.33)
        phi[0], phi[-1] = phi[1], phi[-2]
        even = phi + phi[-2:0:-1]
        r = [np.real(sum(np.array(even) * np.exp(2j * np.pi * lag * np.arange(len(even))
                                                 / len(even)))) / len(even)
             for lag in range(order + 1)]
        a = np.r_[1.0, solve_toeplitz(r[:-1], -np.array(r[1:]))]
        H = np.sqrt(np.dot(r, a)) / np.fft.rfft(a, 4096)
        c = np.fft.irfft(np.log(np.abs(H)), 4096)[:n_coeffs]
        c[1:] *= 2
        out.append(c)
    return np.array(out)


@pytest.mark.parametrize("sr", [8000, 16000])
def test_plp_matches_the_loop_version(sr):
    x = np.random.RandomState(0).randn(200)
    out = plp(x, sr=sr, frame_length=64, hop=32, order=5)
    assert np.allclose(out, reference_plp(x, sr, 64, 32, 5, 6))


def test_rasta_plp_removes_a_change_of_gain_and_of_channel():
    x = np.random.RandomState(0).randn(4000)
    gain = plp(10 * x, rasta=True) - plp(x, rasta=True)
    # c[0] is the level; RASTA removes a fixed gain from all of them
    assert np.allclose(gain, 0, atol=1e-8)
    filtered = np.convolve(x, [1.0, -0.9])[:len(x)]
    plain = np.abs(plp(filtered) - plp(x))[:, 1:].mean()
    rasta = np.abs(plp(filtered, rasta=True) - plp(x, rasta=True))[:, 1:].mean()
    assert rasta < 0.25 * plain


def test_plp_of_silence_is_finite_and_short_input_is_an_error():
    assert np.isfinite(plp(np.zeros(600), rasta=True)).all()
    assert plp(np.zeros(256), n_coeffs=13).shape == (1, 13)
    with pytest.raises(ValueError):
        plp(np.zeros(100))
    with pytest.raises(ValueError):
        plp(np.zeros(600), order=40)


def test_preemphasis_matches_librosa():
    # librosa 1.0.1: librosa.effects.preemphasis(x, coef=0.97, zi=[0.0])
    assert np.allclose(preemphasis([1.0, 2, 4, 3, -1]), [1, 1.03, 2.06, -0.88, -3.91])


def test_rasta_plp_uses_the_pole_of_the_paper():
    # equal frames, ten times louder from frame 20: the log bands step by log(100)
    frame = np.random.RandomState(0).randn(64)
    x = np.tile(frame, 60) * np.where(np.arange(3840) < 20 * 64, 1, 10)
    c0 = plp(x, frame_length=64, hop=64, rasta=True)[:, 0]
    # step response of the filter: the running sum of its zeros, then the pole
    step = ((0.2 * 0.98 + 0.3) * 0.98 + 0.3) * 0.98 + 0.2
    expected = 0.5 * 0.33 * np.log(100) * step * 0.98 ** np.arange(37)
    assert np.allclose(c0[23:] - c0[0], expected)
