"""Echo cancellers on a synthetic room, compared with the Wiener solution."""
import numpy as np
import pytest
from scipy.signal import lfilter

from nupyml.persistence import load, save
from nupyml.signal import (KalmanEchoCanceller, MultidelayEchoCanceller,
                           NLMSEchoCanceller)
from nupyml.utils.estimator_checks import check_estimator

RATE = 16000


def room(n_taps, seed=0):
    """A synthetic response: a delay, then decaying noise, gain about 0.3."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(n_taps) * np.exp(-np.arange(n_taps) / (n_taps / 5))
    h[:8] = 0
    return 0.3 * h / np.linalg.norm(h)


def scene(n, n_taps, noise=0.0, coloured=False, seed=1):
    rng = np.random.default_rng(seed)
    far = 0.3 * rng.standard_normal(n)
    if coloured:
        far = lfilter([1.0], [1.0, -0.8], far) * 0.6
    h = room(n_taps)
    mic = lfilter(h, [1.0], far) + noise * rng.standard_normal(n)
    return far, mic, h


def erle(mic, error):
    return 10 * np.log10(np.sum(mic ** 2) / np.sum(error ** 2))


def misalignment(estimate, h):
    padded = np.r_[h, np.zeros(len(estimate) - len(h))]
    return 10 * np.log10(np.sum((estimate - padded) ** 2) / np.sum(h ** 2))


def small():
    return [NLMSEchoCanceller(n_taps=128),
            MultidelayEchoCanceller(block_size=64, n_partitions=2),
            KalmanEchoCanceller(block_size=64, n_partitions=2)]


@pytest.mark.parametrize("canceller", small(), ids=lambda c: type(c).__name__)
@pytest.mark.parametrize("coloured", [False, True])
def test_finds_a_noise_free_path(canceller, coloured):
    far, mic, h = scene(64 * 600, 128, coloured=coloured)
    error = canceller.fit().process(far, mic)
    assert erle(mic[-8000:], error[-8000:]) > 30
    assert misalignment(canceller.impulse_response_, h) < -25


@pytest.mark.parametrize("canceller, within", [
    (NLMSEchoCanceller(n_taps=64, mu=0.05), 1.0),
    (MultidelayEchoCanceller(block_size=32, n_partitions=2, mu=0.05), 1.0),
    (KalmanEchoCanceller(block_size=32, n_partitions=2, transition=0.9999), 1.0),
], ids=["nlms", "multidelay", "kalman"])
def test_approaches_the_wiener_solution_in_noise(canceller, within):
    far, mic, _ = scene(32 * 2000, 64, noise=0.02)
    lags = np.column_stack([np.r_[np.zeros(k), far[:len(far) - k]] for k in range(64)])
    wiener = np.linalg.lstsq(lags, mic, rcond=None)[0]
    error = canceller.fit().process(far, mic)
    best = np.mean((mic - lags @ wiener)[-16000:] ** 2)
    assert 10 * np.log10(np.mean(error[-16000:] ** 2) / best) < within
    assert misalignment(canceller.impulse_response_, wiener) < -20


def test_nlms_equals_the_recursion():
    far, mic, _ = scene(300, 16, noise=0.1)
    h, x = np.zeros(20), np.zeros(20)
    want = []
    for sample, heard in zip(far, mic):
        x = np.r_[sample, x[:-1]]
        e = heard - h @ x
        h = h + 0.7 * e * x / (20 * 1e-6 + x @ x)
        want.append(e)
    canceller = NLMSEchoCanceller(n_taps=20, mu=0.7)
    np.testing.assert_allclose(canceller.process(far, mic), want, atol=1e-12)
    np.testing.assert_allclose(canceller.impulse_response_, h, atol=1e-12)


@pytest.mark.parametrize("canceller", small()[1:], ids=lambda c: type(c).__name__)
def test_a_block_is_filtered_by_the_reported_response(canceller):
    far, mic, _ = scene(64 * 40, 128, noise=0.05)
    canceller.fit().process(far[:-64], mic[:-64])
    learned = canceller.impulse_response_.copy()
    error = canceller.process(far[-64:], mic[-64:])
    np.testing.assert_allclose(error, (mic - lfilter(learned, [1.0], far))[-64:],
                               atol=1e-12)


def test_kalman_equals_the_equations():
    size, partitions, a = 16, 2, 0.99
    far, mic, _ = scene(size * 30, 32, noise=0.02)
    X, W = np.zeros((2, partitions, size + 1), complex)
    P, psi = np.full((partitions, size + 1), 0.5), np.zeros(size + 1)
    padded, want = np.r_[np.zeros(size), far], []
    for t in range(30):
        X = np.vstack([np.fft.rfft(padded[t * size:(t + 2) * size]), X[:-1]])
        e = mic[t * size:(t + 1) * size] - np.fft.irfft((X * W).sum(0))[size:]
        want.append(e)
        E = np.fft.rfft(np.r_[np.zeros(size), e])
        psi = 0.5 * psi + 0.5 * np.abs(E) ** 2
        # frame shift over transform length, R / K = 1 / 2
        K = 0.5 * P * X.conj() / (0.5 * (np.abs(X) ** 2 * P).sum(0) + psi)
        step = np.fft.irfft(K * E, axis=1)
        step[:, size:] = 0
        noise = (1 - a ** 2) * (P + np.abs(W) ** 2)
        P = a ** 2 * P * (1 - 0.5 * (X * K).real) + noise
        W = a * (W + np.fft.rfft(step, axis=1))
    canceller = KalmanEchoCanceller(size, partitions, transition=a,
                                    initial_uncertainty=0.5)
    np.testing.assert_allclose(canceller.process(far, mic), np.concatenate(want),
                               atol=1e-10)


def test_multidelay_equals_the_equations():
    size, partitions, mu = 16, 3, 0.5
    far, mic, _ = scene(size * 60, 48, noise=0.02)
    far[size * 20:size * 30] *= 0.01                   # an onset after a quiet part
    mic[size * 40:size * 41] += 1.0                    # double talk in one block
    X, W = np.zeros((2, partitions, size + 1), complex)
    power, held = np.zeros(size + 1), 0
    padded, want = np.r_[np.zeros(size * partitions), far], []
    for t in range(60):
        X = np.vstack([np.fft.rfft(padded[(t + partitions - 1) * size:][:2 * size]), X[:-1]])
        y = mic[t * size:(t + 1) * size]
        e = y - np.fft.irfft((X * W).sum(0))[size:]
        want.append(e)
        now = (np.abs(X) ** 2).sum(0)
        power = 0.9 * power + 0.1 * now
        heard = np.abs(padded[t * size:(t + partitions + 1) * size]).max()
        if np.abs(y).max() >= 0.9 * heard:
            held = 3                                    # this block and 2 more
        if held:
            held -= 1
            continue
        E = np.fft.rfft(np.r_[np.zeros(size), e])
        step = X.conj() * mu * E / (np.maximum(power, now) + 2 * size * partitions * 1e-6)
        taps = np.fft.irfft(step, axis=1)
        taps[:, size:] = 0
        W = W + np.fft.rfft(taps, axis=1)
    canceller = MultidelayEchoCanceller(size, partitions, double_talk=0.9)
    np.testing.assert_allclose(canceller.process(far, mic), np.concatenate(want),
                               atol=1e-10)


def test_nlms_learns_again_after_the_hangover():
    far, mic, _ = scene(400, 16)
    mic[200] += 5.0
    canceller = NLMSEchoCanceller(n_taps=16, double_talk=2.0, hangover=30)
    canceller.process(far[:200], mic[:200])
    before = canceller.impulse_response_.copy()
    canceller.process(far[200:231], mic[200:231])       # the sample and 30 more
    np.testing.assert_array_equal(canceller.impulse_response_, before)
    canceller.process(far[231:232], mic[231:232])
    assert (canceller.impulse_response_ != before).any()


@pytest.mark.parametrize("canceller", [
    NLMSEchoCanceller(n_taps=32, double_talk=0.5),
    MultidelayEchoCanceller(block_size=32, n_partitions=3, double_talk=0.5),
    KalmanEchoCanceller(block_size=32, n_partitions=3),
], ids=lambda c: type(c).__name__)
def test_independent_of_the_blocks_and_saved(canceller, tmp_path):
    far, mic, _ = scene(3000, 64, noise=0.05)
    mic[1000:1200] += 0.8
    want = canceller.fit().process(far, mic)
    canceller.fit()
    cuts = [0, 1, 1, 30, 31, 32, 500, 777, 1100, 1101, 2500]
    parts = [canceller.process(f, m) for f, m in
             zip(np.split(far, cuts), np.split(mic, cuts))]
    np.testing.assert_allclose(np.concatenate(parts), want, atol=1e-12)
    canceller.fit()
    head = canceller.process(far[:1111], mic[:1111])
    save(canceller, tmp_path / "c.npz")
    tail = load(tmp_path / "c.npz").process(far[1111:], mic[1111:])
    np.testing.assert_allclose(np.r_[head, tail], want, atol=1e-12)


@pytest.mark.parametrize("canceller, rule", [
    (NLMSEchoCanceller(n_taps=128), dict(double_talk=0.6)),
    (MultidelayEchoCanceller(block_size=64, n_partitions=2),
     dict(double_talk=0.6)),
], ids=["nlms", "multidelay"])
def test_double_talk_rule_keeps_the_path(canceller, rule):
    far, mic, h = scene(64 * 600, 128)
    start = 64 * 500
    mic = mic.copy()
    mic[start:] += 2.0 * np.random.default_rng(5).standard_normal(len(mic) - start)

    def damage(**params):
        c = canceller.fit().set_params(double_talk=None).set_params(**params)
        c.process(far, mic)
        return misalignment(c.impulse_response_, h)

    assert damage(**rule) < -25
    assert damage() > -5


def test_kalman_holds_through_double_talk():
    far, mic, h = scene(64 * 700, 128, noise=0.001)
    mic = mic.copy()
    mic[64 * 500:] += 0.3 * np.random.default_rng(5).standard_normal(64 * 200)

    def after(canceller):
        canceller.process(far[:64 * 600], mic[:64 * 600])
        return misalignment(canceller.impulse_response_, h)

    assert after(KalmanEchoCanceller(block_size=64, n_partitions=2)) < -10
    assert after(MultidelayEchoCanceller(block_size=64, n_partitions=2)) > -3


@pytest.mark.parametrize("canceller", small(), ids=lambda c: type(c).__name__)
def test_silence_and_bad_input(canceller):
    zero = np.zeros(640)
    np.testing.assert_array_equal(canceller.fit().process(zero, zero), zero)
    np.testing.assert_array_equal(canceller.impulse_response_, 0)
    heard = np.random.default_rng(0).standard_normal(640)
    np.testing.assert_allclose(canceller.process(zero, heard), heard)
    assert len(canceller.process(zero[:0], zero[:0])) == 0
    with pytest.raises(ValueError):
        canceller.process(zero, zero[:-1])
    with pytest.raises(ValueError):
        canceller.process(np.r_[zero, np.nan], np.r_[zero, 0])


@pytest.mark.parametrize("canceller", [NLMSEchoCanceller(), MultidelayEchoCanceller(),
                                       KalmanEchoCanceller()],
                         ids=lambda c: type(c).__name__)
def test_conformance(canceller):
    check_estimator(canceller)


def test_nlms_default_hangover_is_480_samples():
    far, mic, _ = scene(900, 16)
    mic[200] += 5.0
    canceller = NLMSEchoCanceller(n_taps=16, double_talk=2.0)
    canceller.process(far[:200], mic[:200])
    before = canceller.impulse_response_.copy()
    canceller.process(far[200:681], mic[200:681])       # the sample and 480 more
    np.testing.assert_array_equal(canceller.impulse_response_, before)
    canceller.process(far[681:682], mic[681:682])
    assert (canceller.impulse_response_ != before).any()


def test_kalman_path_fades_by_the_default_transition_in_silence():
    size = 16
    far, mic, _ = scene(size * 100, 48)
    canceller = KalmanEchoCanceller(size, 3)
    canceller.process(far, mic)
    silence = np.zeros(size * 4)                        # empties the far-end history
    canceller.process(silence, silence)
    before = canceller.impulse_response_.copy()
    silence = np.zeros(size * 100)
    canceller.process(silence, silence)
    np.testing.assert_allclose(canceller.impulse_response_, 0.998 ** 100 * before,
                               rtol=1e-9)
