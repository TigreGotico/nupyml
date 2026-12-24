"""The Sohn detector: two Gaussian densities and the sum over all state paths."""
from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import i0e

from nupyml import load, save
from nupyml.signal import StatisticalVAD, spectrogram
from nupyml.utils.estimator_checks import check_estimator


def frames_ratio(power, noise, xi):
    """Geometric mean over bins of p(X | speech) / p(X | noise), for complex
    Gaussians: p = exp(-|X|^2 / variance) / (pi variance)."""
    def log_density(variance):
        return -power / variance - np.log(np.pi * variance)
    return np.exp(np.mean(log_density(noise * (1 + xi)) - log_density(noise)))


def test_hang_over_equals_the_sum_over_all_state_paths():
    # alpha = 0 and fixed noise make each frame ratio depend on that frame only
    rng = np.random.RandomState(0)
    noise, X = np.array([1.0, 2.0, 0.5]), rng.exponential(3.0, (6, 3))
    a01, a10 = 0.3, 0.15
    vad = StatisticalVAD(a01=a01, a10=a10, alpha=0.0, noise_smoothing=1.0)
    vad.fit(noise[None, :])
    ratios = [frames_ratio(x, noise, np.maximum(x / noise - 1, 10 ** -2.5)) for x in X]
    move = np.array([[1 - a01, a01], [a10, 1 - a10]])
    stationary = np.array([a10, a01]) / (a01 + a10)
    expected = []
    for t in range(1, 7):
        joint = np.zeros(2)
        for path in product([0, 1], repeat=t + 1):   # path[0] is before frame 1
            p = stationary[path[0]]
            for n in range(t):
                p *= move[path[n], path[n + 1]] * (ratios[n] if path[n + 1] else 1.0)
            joint[path[-1]] += p
        expected.append(np.log(joint[1] / joint[0] * a10 / a01))
    assert np.allclose(vad.decision_function(X), expected)


def test_decision_directed_snr_uses_the_mmse_amplitude():
    """Second frame: xi = alpha A^2 / noise + (1 - alpha) max(gamma - 1, 0),
    with A the posterior mean of the Rician amplitude, here by quadrature."""
    noise, X = 1.0, np.array([[9.0], [4.0]])
    alpha = 0.9
    vad = StatisticalVAD(a01=0.5, a10=0.5, alpha=alpha, noise_smoothing=1.0)
    vad.fit(np.array([[noise]]))
    xi1 = (1 - alpha) * 8.0
    speech = xi1 * noise
    R = 3.0
    # posterior of the clean amplitude a, given |Y| = R: Rayleigh prior, Rician noise
    def post(a):
        return a * np.exp(-a * a / speech - (R - a) ** 2 / noise) * i0e(2 * a * R / noise)
    A = quad(lambda a: a * post(a), 0, 20)[0] / quad(post, 0, 20)[0]
    xi2 = alpha * A ** 2 / noise + (1 - alpha) * 3.0
    # with a01 = a10 = 0.5 the chain has no memory, so the score is the frame ratio
    expected = [np.log(frames_ratio(x, noise, xi)) for x, xi in zip(X, (xi1, xi2))]
    assert np.allclose(vad.decision_function(X), expected)


def signal():
    rng = np.random.RandomState(0)
    x = 0.1 * rng.randn(24000)
    t = np.arange(8000) / 8000
    x[8000:16000] += 0.3 * sum(np.sin(2 * np.pi * f * t) for f in (200, 400, 600, 800))
    return spectrogram(x, frame_length=256, hop=128)


def test_finds_a_burst_in_noise():
    S = signal()
    speech = StatisticalVAD().fit(S[:40]).predict(S)
    inside = np.zeros(len(S), bool)
    inside[62:124] = True                        # frames of samples 8000..16000
    assert speech[inside].mean() == 1.0
    assert speech[~inside].mean() < 0.15


def test_stream_equals_one_call_and_survives_a_save(tmp_path):
    S = signal()
    vad = StatisticalVAD().fit(S[:40])
    whole = vad.decision_function(S)
    first = vad.partial_decision_function(S[:70])
    save(vad, tmp_path / "vad")
    rest = load(tmp_path / "vad").partial_decision_function(S[70:])
    assert np.array_equal(np.r_[first, rest], whole)


def test_noise_follows_a_slow_rise():
    rng = np.random.RandomState(0)
    quiet = rng.exponential(1.0, (50, 64))
    louder = rng.exponential(1.0, (600, 64)) * np.linspace(1, 3, 600)[:, None]
    adaptive = StatisticalVAD().fit(quiet).predict(louder)
    fixed = StatisticalVAD(noise_smoothing=1.0).fit(quiet).predict(louder)
    assert adaptive.mean() < 0.05 < fixed.mean()


def test_extreme_input_stays_finite():
    vad = StatisticalVAD().fit(np.zeros((3, 4)))
    X = np.vstack([np.full((3, 4), 1e6), np.zeros((3, 4))])
    assert np.isfinite(vad.decision_function(X)).all()


def test_conformance():
    check_estimator(StatisticalVAD())


@pytest.mark.parametrize("bad", [-np.ones((2, 3)), np.ones((0, 3)), np.ones((2, 4))])
def test_bad_input_is_an_error(bad):
    with pytest.raises(ValueError):
        StatisticalVAD().fit(np.ones((2, 3))).predict(bad)


def test_given_noise_power_removes_the_false_alarms_after_a_step():
    rng = np.random.RandomState(0)
    quiet = rng.exponential(1.0, (40, 64))
    loud = rng.exponential(30.0, (500, 64))        # 15 dB up
    vad = StatisticalVAD().fit(quiet)
    assert vad.predict(loud).mean() > 0.9
    assert vad.predict(loud, noise_power=np.full(64, 30.0)).mean() < 0.01


def test_given_noise_power_of_each_frame_is_the_one_that_is_used():
    # with no memory (a01 = a10 = 0.5, alpha = 0) the score is the frame ratio
    rng = np.random.RandomState(0)
    X, noise = rng.exponential(3.0, (5, 3)), rng.uniform(0.5, 2.0, (5, 3))
    vad = StatisticalVAD(a01=0.5, a10=0.5, alpha=0.0).fit(np.ones((2, 3)))
    expected = [np.log(frames_ratio(x, n, np.maximum(x / n - 1, 10 ** -2.5)))
                for x, n in zip(X, noise)]
    assert np.allclose(vad.decision_function(X, noise_power=noise), expected)
    stream = [vad.partial_decision_function(X[i:i + 1], noise[i]) for i in range(5)]
    assert np.allclose(np.concatenate(stream), expected)


@pytest.mark.parametrize("bad", [-np.ones(3), np.full(3, np.nan), np.ones(4)])
def test_bad_noise_power_is_an_error(bad):
    with pytest.raises(ValueError):
        StatisticalVAD().fit(np.ones((2, 3))).predict(np.ones((2, 3)), noise_power=bad)


def test_default_threshold():
    # one bin, no memory: the score is gamma - 1 - log(gamma), 0.25 and 0.15 here
    X = np.array([brentq(lambda g: g - 1 - np.log(g) - s, 1.0001, 10)
                  for s in (0.25, 0.15)])[:, None]
    vad = StatisticalVAD(a01=0.5, a10=0.5, alpha=0.0).fit(np.ones((1, 1)))
    assert vad.predict(X).tolist() == [True, False]


@pytest.mark.parametrize("bad", [np.zeros(3), np.full(3, np.inf), np.r_[0.0, 1, 1],
                                 np.ones(1), np.ones((2, 1)), 1.0])
def test_noise_power_must_be_positive_finite_and_of_the_shape_of_the_frames(bad):
    with pytest.raises(ValueError, match="noise_power"):
        StatisticalVAD().fit(np.ones((2, 3))).predict(np.ones((2, 3)), noise_power=bad)


def test_the_stream_goes_on_from_the_last_given_noise_power():
    rng = np.random.RandomState(0)
    X, noise = rng.exponential(1.0, (5, 3)), rng.uniform(0.5, 2.0, (4, 3))
    vad = StatisticalVAD(a01=0.5, a10=0.5, alpha=0.0, noise_smoothing=0.5)
    vad.fit(np.ones((2, 3))).partial_decision_function(X[:4], noise)
    xi = np.maximum(X[4] / noise[3] - 1, 10 ** -2.5)
    expected = np.log(frames_ratio(X[4], noise[3], xi))
    assert np.allclose(vad.partial_decision_function(X[4:]), expected)


def test_a_tiny_noise_power_is_floored():
    X = np.full((2, 3), 2.0)
    vad = StatisticalVAD().fit(np.ones((2, 3)))
    assert np.array_equal(vad.decision_function(X, np.full(3, 1e-30)),
                          vad.decision_function(X, np.full(3, 1e-12)))


def test_default_transition_probabilities():
    # odds(1) = a01/a10 * L1, odds(2) = (a01 + a11 odds) / (a00 + a10 odds) * L2
    X = np.array([[2.0], [3.0]])
    L1, L2 = (frames_ratio(x, 1.0, x - 1) for x in X)
    first = 0.2 / 0.1 * L1
    second = (0.2 + 0.9 * first) / (0.8 + 0.1 * first) * L2
    vad = StatisticalVAD(alpha=0.0, noise_smoothing=1.0).fit(np.ones((1, 1)))
    assert np.allclose(vad.decision_function(X), np.log([first / 2, second / 2]))


def test_default_noise_smoothing():
    X = np.array([[2.0], [3.0]])
    L1 = frames_ratio(X[0], 1.0, 1.0)
    absent = 1 / (1 + L1)
    noise = 0.98 * 1.0 + 0.02 * (absent * 2.0 + (1 - absent) * 1.0)
    L2 = frames_ratio(X[1], noise, X[1] / noise - 1)
    vad = StatisticalVAD(a01=0.5, a10=0.5, alpha=0.0).fit(np.ones((1, 1)))
    assert np.allclose(vad.decision_function(X), np.log([L1, L2]), rtol=1e-12)
