"""YIN: tones of known pitch and the method written as loops."""
import tracemalloc

import numpy as np
import pytest

from nupyml.signal import yin

SR = 16000


def tone(f0, harmonics=((1, 1.0),), seconds=0.2, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return sum(a * np.sin(2 * np.pi * f0 * k * t + k) for k, a in harmonics)


@pytest.mark.parametrize("hz", [62.0, 110.0, 220.5, 331.0, 440.0])
def test_sine_of_known_pitch(hz):
    f0, aperiodicity = yin(tone(hz), SR)
    assert np.allclose(f0, hz, rtol=2e-3)
    assert aperiodicity.max() < 0.1


@pytest.mark.parametrize("harmonics", [
    ((1, 0.2), (2, 1.0), (3, 0.3)),     # a strong second harmonic
    ((2, 1.0), (3, 1.0), (4, 1.0)),     # no fundamental at all
])
def test_no_octave_error(harmonics):
    assert np.allclose(yin(tone(150.0, harmonics), SR)[0], 150.0, rtol=2e-3)


def loop_yin(frame, window, tau_min, tau_max, threshold):
    d = [sum((frame[j] - frame[j + tau]) ** 2 for j in range(window))
         for tau in range(tau_max + 2)]
    norm = [1.0] + [d[t] / (sum(d[1:t + 1]) / t) for t in range(1, tau_max + 2)]
    for tau in range(tau_min, tau_max + 1):
        if norm[tau] < threshold:
            while tau < tau_max and norm[tau + 1] < norm[tau]:
                tau += 1
            break
    else:
        tau = min(range(tau_min, tau_max + 1), key=norm.__getitem__)
    a, b, c = d[tau - 1], d[tau], d[tau + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c > 0 else 0.0
    return 8000 / (tau + max(-1.0, min(1.0, shift))), norm[tau]


@pytest.mark.parametrize("threshold", [0.1, 0.5, 0.0])
def test_matches_the_loop_version(threshold):
    rng = np.random.RandomState(0)
    x = tone(170.0, ((1, 1.0), (2, 0.7)), 0.1, 8000) + 0.3 * rng.randn(800)
    x[400:] = rng.randn(400)
    f0, ap = yin(x, 8000, fmin=80, fmax=400, frame_length=100, hop=60,
                 threshold=threshold)
    expected = [loop_yin(x[s:s + 201], 100, 20, 100, threshold)
                for s in range(0, len(x) - 200, 60)]
    assert np.allclose(np.c_[f0, ap], expected)


def test_noise_is_aperiodic_and_silence_has_no_pitch():
    noise = np.random.RandomState(0).randn(4000)
    assert yin(noise, SR)[1].min() > 0.5
    for flat in (np.zeros(2000), np.full(2000, 0.3)):
        f0, aperiodicity = yin(flat, SR)
        assert np.isnan(f0).all() and np.all(aperiodicity == 1)


@pytest.mark.parametrize("x,kwargs", [
    (np.zeros(100), {}), (np.r_[np.nan, np.zeros(2000)], {}),
    (np.zeros((2, 2000)), {}), (np.zeros(2000), {"fmin": 600}),
])
def test_bad_input_is_an_error(x, kwargs):
    with pytest.raises(ValueError):
        yin(x, SR, **kwargs)


def test_close_to_librosa():
    # librosa 1.0.1: yin(x, fmin=50, fmax=500, sr=16000, frame_length=1024,
    # hop_length=256, center=False)[0] = 187.657 for this tone of 187.3 Hz;
    # its difference function is not the same, so only near agreement
    x = tone(187.3, ((1, 1.0), (2, 0.6), (3, 0.4)))
    f0 = yin(x, SR)[0]
    assert np.allclose(f0, 187.657, rtol=3e-3)
    assert np.allclose(f0, 187.3, rtol=1e-4)


def peak_memory(run):
    tracemalloc.start()
    run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_long_signal_needs_little_memory():
    x = np.random.RandomState(0).randn(16000 * 20)
    assert peak_memory(lambda: yin(x)) < 40e6


def test_blocks_give_the_result_of_each_part():
    x = np.random.RandomState(0).randn(16000 * 10)
    whole = yin(x)[1]
    hop = 100
    assert len(whole) > 2 * 512
    assert np.allclose(whole[600:700], yin(x[600 * hop:])[1][:100])


def test_default_hop_is_a_quarter_window():
    # window 400, longest lag 320: a frame reads 721 samples
    assert len(yin(np.zeros(4000))[0]) == (4000 - 721) // 100 + 1


@pytest.mark.parametrize("hz", [98.0, 95.0])
def test_period_past_the_longest_lag(hz):
    # fmin=100 at 8 kHz gives lag 80; the dip is at the last lag and the
    # parabola may move it by one sample, no more
    f0 = yin(tone(hz, sr=8000), 8000, fmin=100, threshold=0.5)[0]
    assert np.allclose(f0, 8000 / 81)
