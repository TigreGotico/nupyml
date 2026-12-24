"""Noise trackers and gains on synthetic spectra and signals."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import i0e

from nupyml.persistence import load, save
from nupyml.signal import (MCRANoiseTracker, OMLSAEnhancer,
                           StatisticalVAD, UnbiasedMMSENoiseTracker, log_mmse_gain,
                           istft, spectrogram, stft)
from nupyml.utils.estimator_checks import check_estimator

TRACKERS = [UnbiasedMMSENoiseTracker, MCRANoiseTracker]


def noise_frames(n_frames, n_bins=65, power=1.0, seed=0):
    """Periodograms of complex Gaussian noise: exponential with mean ``power``."""
    return power * np.random.default_rng(seed).exponential(size=(n_frames, n_bins))


def db(ratio):
    return 10 * np.log10(ratio)


def test_mcra_on_stationary_noise_of_known_power():
    out = MCRANoiseTracker().process(noise_frames(1000, power=4.0))
    assert abs(db(out[300:].mean() / 4.0)) < 0.2


def test_unbiased_mmse_on_stationary_noise_of_known_power():
    # The recursion rests where E[(1 - P(y)) (y - noise)] = 0, y exponential with
    # mean 1. That point is below 1, so the estimator reads low on noise alone.
    xi = 10 ** 1.5

    def drift(noise):
        def term(y):
            present = 1 / (1 + (1 + xi) * np.exp(-y / noise * xi / (1 + xi)))
            return (1 - present) * (y - noise) * np.exp(-y)
        return quad(term, 0, 60, limit=200)[0]

    rest = db(brentq(drift, 0.3, 2.0))
    out = UnbiasedMMSENoiseTracker().process(noise_frames(1000, power=4.0))
    assert abs(db(out[300:].mean() / 4.0) - rest) < 0.4


@pytest.mark.parametrize("tracker", TRACKERS)
@pytest.mark.parametrize("level", [10.0, 0.1])
def test_follows_a_step_in_the_noise(tracker, level):
    frames = noise_frames(900)
    frames[300:] *= level
    out = tracker().process(frames)
    assert abs(db(out[-200:].mean() / level)) < 1.5


@pytest.mark.parametrize("tracker", TRACKERS)
def test_does_not_follow_a_short_loud_tone(tracker):
    frames = noise_frames(600)
    frames[400:440, 10] += 100.0
    out = tracker().process(frames)
    assert out[400:440, 10].max() < 4.0


def test_unbiased_mmse_equals_the_equations():
    frames = noise_frames(200, 5)
    frames[50:150, 2] *= 1000.0                        # long enough to stagnate
    xi = 10 ** 1.5
    noise, mean, count, want = frames[0], np.zeros(5), 0, [frames[0]]
    for t in range(1, len(frames)):
        y = frames[t]
        if t < 5:
            noise = frames[:t + 1].mean(axis=0)
        else:
            p = 1 / (1 + (1 + xi) * np.exp(-y / noise * xi / (1 + xi)))
            mean = 0.9 * mean + 0.1 * p
            p = np.where(mean > 0.99, np.minimum(p, 0.99), p)
            count += int((mean > 0.99).any())
            noise = 0.8 * noise + 0.2 * ((1 - p) * y + p * noise)
        want.append(noise)
    assert count > 10                                   # the cap was in use
    np.testing.assert_allclose(UnbiasedMMSENoiseTracker().process(frames), want)


def test_mcra_equals_the_equations():
    frames = noise_frames(100, 7)
    frames[30:60] *= 30.0
    frames[60:] *= 0.3
    window = 9
    padded = np.pad(frames, ((0, 0), (1, 1)), mode="edge")
    local = 0.25 * padded[:, :-2] + 0.5 * padded[:, 1:-1] + 0.25 * padded[:, 2:]
    want = np.empty_like(frames)
    for k in range(7):
        s = minimum = tmp = local[0, k]
        noise, p = frames[0, k], 0.0
        want[0, k] = noise
        for t in range(1, len(frames)):
            s = 0.8 * s + 0.2 * local[t, k]
            if t % window == 0:
                minimum, tmp = min(tmp, s), s
            else:
                minimum, tmp = min(minimum, s), min(tmp, s)
            p = 0.2 * p + 0.8 * (s > 5 * minimum)
            keep = 0.95 + 0.05 * p
            noise = keep * noise + (1 - keep) * frames[t, k]
            want[t, k] = noise
    np.testing.assert_allclose(MCRANoiseTracker(window=window).process(frames), want)


@pytest.mark.parametrize("xi", [0.01, 0.3, 1.0, 20.0])
@pytest.mark.parametrize("gamma", [0.05, 1.0, 8.0])
def test_log_mmse_gain_equals_the_integral(xi, gamma):
    # Noise power 1: given Y, the clean coefficient is complex Gaussian with mean
    # w Y and variance w = xi / (1 + xi), so its amplitude a is Rician.
    w = xi / (1 + xi)
    mean = w * np.sqrt(gamma)

    def density(a):
        return 2 * a / w * np.exp(-(a - mean) ** 2 / w) * i0e(2 * a * mean / w)

    top = mean + 12 * np.sqrt(w)
    expected = quad(lambda a: np.log(a) * density(a), 0, top, limit=200)[0]
    np.testing.assert_allclose(log_mmse_gain(xi, gamma),
                               np.exp(expected) / np.sqrt(gamma), rtol=1e-6)


def spectra(n=16000 * 3, noise=0.1, seed=0):
    """A clean amplitude-modulated tone complex, and the same in white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    clean = sum(np.sin(2 * np.pi * f * t) for f in (437.5, 875, 1312.5, 2000)) * 0.2
    clean *= (np.sin(2 * np.pi * 2 * t) > 0) * (t > 0.5)
    mixed = clean + noise * rng.standard_normal(n)
    return clean, mixed, stft(mixed, frame_length=512, hop=128)


@pytest.mark.parametrize("params", [dict(), dict(tracker=UnbiasedMMSENoiseTracker()),
                                    dict(presence_uncertainty=False)])
def test_enhancement_raises_the_snr(params):
    clean, mixed, Y = spectra()
    out = istft(OMLSAEnhancer(**params).process(Y), 512, 128)
    clean, mixed = clean[:len(out)], mixed[:len(out)]

    def snr(x):
        return db(np.sum(clean[8000:-512] ** 2) / np.sum((x - clean)[8000:-512] ** 2))

    assert snr(out) > snr(mixed) + 7


def test_omlsa_lowers_noise_alone_to_near_the_floor():
    frames = np.sqrt(noise_frames(600, 257)) * np.exp(
        2j * np.pi * np.random.default_rng(3).random((600, 257)))

    def level(**params):
        out = OMLSAEnhancer(**params).process(frames)
        return db(np.mean(np.abs(out[200:]) ** 2) / np.mean(np.abs(frames[200:]) ** 2))

    assert -26 < level() < -18
    assert -40 < level(gain_min_db=-40) < -25
    assert level() < level(presence_uncertainty=False) - 3


def test_log_mmse_equals_the_decision_directed_recursion():
    frames = noise_frames(60, 9) * np.exp(1j)
    power = np.abs(frames) ** 2
    noise = UnbiasedMMSENoiseTracker().process(power)
    gamma = power / noise
    clean, want = np.maximum(gamma[0] - 1, 0), []
    for t in range(len(frames)):
        xi = np.maximum(0.92 * clean + 0.08 * np.maximum(gamma[t] - 1, 0), 10 ** -2.5)
        gain = log_mmse_gain(xi, gamma[t])
        clean = gain ** 2 * gamma[t]
        want.append(gain * frames[t])
    got = OMLSAEnhancer(UnbiasedMMSENoiseTracker(), presence_uncertainty=False)
    np.testing.assert_allclose(got.process(frames), want)


@pytest.mark.parametrize("make, key", [
    (UnbiasedMMSENoiseTracker, "power"),
    (lambda: MCRANoiseTracker(window=20), "power"),
    (lambda: OMLSAEnhancer(MCRANoiseTracker(window=20)), "spectra"),
], ids=["mmse", "mcra", "omlsa"])
def test_independent_of_the_blocks_and_saved(make, key, tmp_path):
    frames = spectra(16000)[2]
    if key == "power":
        frames = np.abs(frames) ** 2
    want = make().process(frames)
    stream = make()
    parts = [stream.process(b) for b in np.split(frames, [1, 2, 3, 20, 21, 63])
             if len(b)]
    np.testing.assert_array_equal(np.concatenate(parts), want)
    stream.fit()
    head = stream.process(frames[:50])
    save(stream, tmp_path / "s.npz")
    tail = load(tmp_path / "s.npz").process(frames[50:])
    np.testing.assert_array_equal(np.r_[head, tail], want)


@pytest.mark.parametrize("make", TRACKERS + [OMLSAEnhancer])
def test_edges(make):
    zero = np.zeros((300, 33))
    silent = 0 if make is OMLSAEnhancer else 1e-12      # a tracker never gives 0
    np.testing.assert_array_equal(make().process(zero), silent)
    assert make().process(np.ones((1, 1))).shape == (1, 1)
    stream = make()
    stream.process(np.ones((2, 33)))
    with pytest.raises(ValueError):
        stream.process(np.ones((2, 32)))
    with pytest.raises(ValueError):
        stream.process(np.full((2, 33), np.nan))
    with pytest.raises(ValueError):
        stream.process(np.ones(33))
    check_estimator(make())


def test_trackers_refuse_a_negative_power():
    for tracker in TRACKERS:
        with pytest.raises(ValueError):
            tracker().process(-np.ones((2, 3)))


@pytest.mark.parametrize("step_db", [10, 15])
def test_tracker_ends_the_false_speech_of_the_vad_after_a_noise_step(step_db):
    rate, hop, jump = 16000, 128, 4.0                 # frames 8 ms apart
    x = 0.01 * np.random.default_rng(0).standard_normal(rate * 14)
    x[int(rate * jump):] *= 10 ** (step_db / 20)
    power = spectrogram(x, frame_length=256, hop=hop)
    step = int(rate * jump) // hop
    vad = StatisticalVAD(threshold=1.0).fit(power[:40])

    alone = vad.predict(power)
    tracked = vad.predict(power, noise_power=MCRANoiseTracker().process(power))

    assert alone[step:].mean() > 0.9                  # 10 s later, still "speech"
    assert tracked[:step - 2].mean() < 0.01
    assert not tracked[step + int(2.5 * rate / hop):].any()     # over in 2.5 s


@pytest.mark.parametrize("tracker", TRACKERS)
def test_digital_silence_at_the_start(tracker):
    frames = noise_frames(1000, 129, power=0.01)
    frames[:250] = 0.0                                  # 2 s of zeros
    noise = tracker().process(frames)
    assert (noise >= 1e-12).all() and np.isfinite(noise).all()
    StatisticalVAD().fit(frames[250:290]).predict(frames, noise_power=noise)
    assert abs(db(noise[-300:].mean() / 0.01)) < 1.5    # found the noise again
    enhanced = OMLSAEnhancer(tracker()).process(np.sqrt(frames) + 0j)
    assert np.isfinite(enhanced).all()


def test_omlsa_equals_the_equations():
    # Cohen and Berdugo (2001), equations 9, 16 and 23 to 28, with Table 1
    rng = np.random.default_rng(4)
    n_bins = 40
    frames = rng.standard_normal((160, n_bins)) + 1j * rng.standard_normal((160, n_bins))
    frames[40:60, 8:16] *= 6.0
    frames[60:90] *= np.linspace(3, 1, 30)[:, None]
    frames[110:130, 20:] *= 12.0
    noise = MCRANoiseTracker().process(np.abs(frames) ** 2)

    def soft(value, low, high):
        return float(np.clip(np.log(max(value, 1e-300) / low) / np.log(high / low), 0, 1))

    def average(zeta, k, half):
        lags = np.arange(-half, half + 1)
        hann = 0.5 * (1 + np.cos(np.pi * lags / (half + 1)))
        return hann @ zeta[np.clip(k + lags, 0, n_bins - 1)] / hann.sum()

    zeta, before, peak = np.zeros(n_bins), 0.0, 1.0
    want, seen = [], set()
    for t in range(len(frames)):
        gamma = np.abs(frames[t]) ** 2 / noise[t]
        now = np.maximum(gamma - 1, 0)
        if t:
            zeta = 0.7 * zeta + 0.3 * xi
        xi = np.maximum(0.92 * (clean if t else now) + 0.08 * now, 10 ** -2.5)
        v = gamma * xi / (1 + xi)
        g1 = log_mmse_gain(xi, gamma)
        clean = g1 ** 2 * gamma
        mean = zeta.mean()
        if mean <= 0.1:
            whole = 0.0
        elif mean > before:
            whole, peak = 1.0, min(max(mean, 1.0), 10.0)
        else:
            whole = soft(mean / peak, 0.1, 10 ** -0.5)
        before = mean
        seen.add((peak == 10.0, 0 < whole < 1))
        for k in range(n_bins):
            q = 1 - whole * (soft(average(zeta, k, 1), 0.1, 10 ** -0.5)
                             * soft(average(zeta, k, 15), 0.1, 10 ** -0.5))
            q = min(max(q, 1e-12), 0.95)
            p = 1 / (1 + q / (1 - q) * (1 + xi[k]) * np.exp(-v[k]))
            want.append(frames[t, k] * g1[k] ** p * 10 ** (-1.25 * (1 - p)))
    assert (True, True) in seen                       # each branch was in use
    tracker = MCRANoiseTracker()
    tracker.process(np.abs(frames) ** 2)              # its state must not be used
    got = OMLSAEnhancer(tracker).process(frames)
    np.testing.assert_allclose(got, np.reshape(want, frames.shape), rtol=1e-9)


def test_mcra_default_window_is_125_frames():
    # The minimum restarts each 125 frames and keeps the last window too, so a
    # step at frame 10 is taken as noise only from the second restart, frame 250.
    power = np.ones((300, 5))
    power[10:] = 100.0
    noise = MCRANoiseTracker().process(power)[:, 2]
    assert noise[240] < 3          # the first frames of the step let about 1.2 in
    assert noise[270] > 20
