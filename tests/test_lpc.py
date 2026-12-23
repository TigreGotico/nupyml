"""Linear prediction: a Toeplitz solver, known poles and Fourier transforms."""
import numpy as np
import pytest
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

from nupyml.signal import (levinson_durbin, lpc, lpc_to_cepstrum, lpc_to_lsf,
                           lsf_to_lpc, real_cepstrum)

# two pairs of poles, inside the unit circle
POLES = np.array([0.9 * np.exp(0.3j), 0.8 * np.exp(1.7j)])
A = np.real(np.poly(np.concatenate([POLES, POLES.conj()])))


def impulse_response(n=4000):
    return lfilter([1.0], A, np.r_[1.0, np.zeros(n - 1)])


@pytest.mark.parametrize("order", [1, 2, 7, 12])
def test_levinson_matches_a_toeplitz_solver(order):
    x = np.random.RandomState(0).randn(200)
    r = np.correlate(x, x, "full")[199:199 + order + 1]
    a, k, error = levinson_durbin(r)
    w = solve_toeplitz(r[:-1], -r[1:])
    assert np.allclose(a[1:], w)
    assert np.isclose(error, r[0] + r[1:] @ w)
    assert k[-1] == a[-1] and np.all(np.abs(k) < 1)


def test_lpc_finds_the_poles_of_an_all_pole_signal():
    a, error = lpc(impulse_response(), 4)
    assert np.allclose(a, A, atol=1e-10)
    assert np.isclose(error, 1.0)


def test_a_higher_order_adds_nothing():
    a, _ = lpc(impulse_response(), 7)
    assert np.allclose(a, np.r_[A, 0, 0, 0], atol=1e-8)


def test_exactly_predictable_autocorrelation_stops():
    a, k, error = levinson_durbin(np.ones(4))
    assert np.allclose(a, [1, -1, 0, 0]) and error == 0


def test_silent_frame_and_bad_order_are_errors():
    with pytest.raises(ValueError):
        lpc(np.zeros(10), 2)
    with pytest.raises(ValueError):
        lpc(np.ones(3), 3)


@pytest.mark.parametrize("n_coeffs", [1, 4, 20])
def test_cepstrum_matches_the_fourier_transform_of_the_log_spectrum(n_coeffs):
    error = 2.5
    H = np.sqrt(error) / np.fft.rfft(A, 4096)
    real = np.fft.irfft(np.log(np.abs(H)), 4096)
    # a minimum-phase cepstrum is twice the real cepstrum, except at zero
    expected = np.r_[real[0], 2 * real[1:n_coeffs]]
    assert np.allclose(lpc_to_cepstrum(A, error, n_coeffs), expected)


def test_real_cepstrum_of_an_echo():
    # log|1 + g z^-d| has the real cepstrum g/2 at +d and -d, to first order
    g, d = 0.5, 20
    x = np.zeros(1024)
    x[0], x[d] = 1.0, g
    c = real_cepstrum(x)
    assert np.isclose(c[d], g / 2) and np.isclose(c[2 * d], -g ** 2 / 4)
    assert np.isclose(c[0], 0) and np.isclose(c[-d], g / 2)


def test_real_cepstrum_of_silence_is_finite_and_frames_work():
    assert np.isfinite(real_cepstrum(np.zeros(16))).all()
    X = np.random.RandomState(0).randn(3, 32)
    assert np.allclose(real_cepstrum(X)[1], real_cepstrum(X[1]))


def test_lsf_closed_form_for_order_one_and_two():
    assert np.allclose(lpc_to_lsf([1.0, 0.3]), [np.arccos(-0.3)])
    a1, a2 = -0.9, 0.5
    # P/(1+z^-1) and Q/(1-z^-1) are quadratics with cos w = these values
    cosines = [(1 - a1 - a2) / 2, -(1 + a1 - a2) / 2]
    assert np.allclose(lpc_to_lsf([1.0, a1, a2]), np.arccos(cosines))


@pytest.mark.parametrize("order", [1, 2, 5, 10])
def test_lsf_round_trip_and_order(order):
    x = np.random.RandomState(order).randn(300)
    a, _ = lpc(x * np.hamming(300), order)
    w = lpc_to_lsf(a)
    assert len(w) == order and np.all(np.diff(np.r_[0, w, np.pi]) > 0)
    assert np.allclose(lsf_to_lpc(w), a)


def test_lsf_of_an_unstable_filter_is_an_error():
    with pytest.raises(ValueError, match="minimum phase"):
        lpc_to_lsf([1.0, -2.5, 1.0])


@pytest.mark.parametrize("radius,angle", [(1.2, 1.0), (1.05, 0.4), (1.05, 1.0), (1.5, 2.0)])
def test_lsf_refuses_complex_roots_outside_the_circle(radius, angle):
    with pytest.raises(ValueError, match="minimum phase"):
        lpc_to_lsf([1.0, -2 * radius * np.cos(angle), radius ** 2])


def test_lsf_close_to_zero_frequency_is_kept():
    w = np.array([5e-4, 1.0])
    assert np.allclose(lpc_to_lsf(lsf_to_lpc(w)), w, rtol=1e-6)


def test_prediction_error_is_never_negative():
    # three cosines are predicted exactly by order 6
    rng = np.random.RandomState(0)
    for w in rng.uniform(0, np.pi, (200, 3)):
        assert levinson_durbin(np.cos(np.outer(np.arange(31), w)).sum(axis=1))[2] >= 0


def test_an_exact_model_stops_the_recursion():
    # one cosine is predicted exactly by order 2; rounding must add nothing
    a, k, _ = levinson_durbin(np.cos(0.3 * np.arange(11)))
    assert np.allclose(a[:3], [1, -2 * np.cos(0.3), 1])
    assert np.all(a[3:] == 0) and np.all(k[2:] == 0)
