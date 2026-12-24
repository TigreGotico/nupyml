"""Filters and rate change, compared with scipy.signal and closed forms."""
import tracemalloc

import numpy as np
import pytest
from scipy import signal

from nupyml.persistence import load, save
from nupyml.signal import (Resampler, SOSFilter, butterworth, filtfilt_sos,
                           kaiser_fir, resample_poly, sos_filter)
from nupyml.utils.estimator_checks import check_estimator

DESIGNS = [(order, cutoff, btype)
           for order in (1, 2, 3, 5, 8)
           for cutoff, btype in ((0.2, "lowpass"), (0.7, "highpass"),
                                 ((0.1, 0.4), "bandpass"), ((0.05, 0.9), "bandpass"))]


def noise(n, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def blocks(x, seed=1):
    """Cut ``x`` at random places, empty and one-sample blocks included."""
    cuts = np.sort(np.random.default_rng(seed).integers(0, len(x), 40))
    return np.split(x, np.r_[0, 1, cuts])


@pytest.mark.parametrize("order, cutoff, btype", DESIGNS)
def test_butterworth_equals_scipy(order, cutoff, btype):
    ours = butterworth(order, cutoff, btype)
    theirs = signal.butter(order, cutoff, btype, output="sos")
    w, h = signal.sosfreqz(ours, 512)
    np.testing.assert_allclose(h, signal.sosfreqz(theirs, 512)[1], atol=1e-9)
    assert ours.shape == theirs.shape


@pytest.mark.parametrize("order", [1, 4, 7])
def test_butterworth_closed_form_magnitude(order):
    # |H|^2 = 1 / (1 + (tan(w/2) / tan(wc/2))^(2n)) for the bilinear design
    fs, cutoff = 16000.0, 1000.0
    f = np.array([50.0, 500.0, 1000.0, 2000.0, 6000.0])
    h = signal.sosfreqz(butterworth(order, cutoff, fs=fs), f, fs=fs)[1]
    ratio = np.tan(np.pi * f / fs) / np.tan(np.pi * cutoff / fs)
    np.testing.assert_allclose(np.abs(h) ** 2, 1 / (1 + ratio ** (2 * order)), rtol=1e-9)


@pytest.mark.parametrize("cutoff, btype", [(0, "lowpass"), (1, "lowpass"),
                                           ((0.4, 0.2), "bandpass"),
                                           (0.3, "bandpass"), (0.3, "notch")])
def test_butterworth_rejects_a_bad_band(cutoff, btype):
    with pytest.raises(ValueError):
        butterworth(2, cutoff, btype)


@pytest.mark.parametrize("cutoff, btype, fs", [
    (np.nan, "lowpass", 2.0), (np.nan, "highpass", 2.0),
    ((np.nan, 0.4), "bandpass", 2.0), ((0.2, np.nan), "bandpass", 2.0),
    (0.3, "lowpass", np.nan)])
def test_a_nan_band_edge_is_refused(cutoff, btype, fs):
    with pytest.raises(ValueError, match="between 0 and fs / 2"):
        butterworth(2, cutoff, btype, fs=fs)
    with pytest.raises(ValueError, match="between 0 and fs / 2"):
        kaiser_fir(cutoff, 0.1, btype=btype, fs=fs)


def test_sos_filter_and_stream():
    sos = butterworth(5, (300, 3400), "bandpass", fs=16000)
    x = noise(3000)
    want = signal.sosfilt(sos, x)
    np.testing.assert_allclose(sos_filter(sos, x), want, rtol=1e-10, atol=1e-12)
    stream = SOSFilter(sos)
    got = np.concatenate([stream.process(b) for b in blocks(x)])
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
    assert len(sos_filter(sos, x[:0])) == 0
    with pytest.raises(ValueError):
        sos_filter(sos, x.reshape(2, -1))
    with pytest.raises(ValueError):
        sos_filter(sos, np.r_[x, np.nan])


def test_stream_state_survives_save(tmp_path):
    x = noise(500)
    stream = SOSFilter(butterworth(4, 0.3))
    head = stream.process(x[:200])
    save(stream, tmp_path / "f.npz")
    tail = load(tmp_path / "f.npz").process(x[200:])
    np.testing.assert_allclose(np.r_[head, tail], sos_filter(stream.sos, x), atol=1e-12)


@pytest.mark.parametrize("order, cutoff, btype", DESIGNS)
def test_filtfilt_equals_scipy(order, cutoff, btype):
    sos = butterworth(order, cutoff, btype)
    x = noise(400) + 3.0
    want = signal.sosfiltfilt(signal.butter(order, cutoff, btype, output="sos"), x)
    np.testing.assert_allclose(filtfilt_sos(sos, x), want, atol=1e-8)


def test_filtfilt_of_the_shortest_signal_equals_scipy():
    sos = butterworth(2, 0.3)                           # default padlen 9
    x = noise(10)
    np.testing.assert_allclose(filtfilt_sos(sos, x), signal.sosfiltfilt(sos, x))
    for padlen in (0, 4, 9):
        np.testing.assert_allclose(filtfilt_sos(sos, x, padlen),
                                   signal.sosfiltfilt(sos, x, padlen=padlen))


def test_filtfilt_has_no_delay_and_squares_the_gain():
    fs = 16000
    t = np.arange(4000) / fs
    x = np.sin(2 * np.pi * 1000 * t)
    y = filtfilt_sos(butterworth(4, 1000, fs=fs), x)
    np.testing.assert_allclose(y[1000:3000], 0.5 * x[1000:3000], atol=1e-6)
    with pytest.raises(ValueError):
        filtfilt_sos(butterworth(4, 0.1), x[:10])


@pytest.mark.parametrize("cutoff, btype, pass_zero", [(1000, "lowpass", True),
                                                      (3000, "highpass", False),
                                                      ((500, 2000), "bandpass", False)])
@pytest.mark.parametrize("attenuation", [15, 35, 45, 50, 60])
def test_kaiser_fir_equals_scipy(cutoff, btype, pass_zero, attenuation):
    fs, width = 16000, 300
    n, beta = signal.kaiserord(attenuation, width / (fs / 2)) if attenuation > 8 else (0, 0)
    if btype == "highpass":
        n |= 1
    want = signal.firwin(n, cutoff, window=("kaiser", beta), pass_zero=pass_zero, fs=fs)
    np.testing.assert_allclose(kaiser_fir(cutoff, width, attenuation, btype, fs),
                               want, atol=1e-12)


def test_kaiser_fir_meets_its_ripple():
    fs = 16000
    taps = kaiser_fir(2000, 400, 60, fs=fs)
    f, h = signal.freqz(taps, worN=8192, fs=fs)
    assert np.abs(np.abs(h[f <= 1800]) - 1).max() < 10 ** (-55 / 20)
    assert np.abs(h[f >= 2200]).max() < 10 ** (-55 / 20)


@pytest.mark.parametrize("up, down, n", [(1, 3, 1000), (160, 441, 4410), (3, 1, 100),
                                         (3, 2, 7), (2, 3, 1), (4, 4, 50), (1, 3, 0),
                                         (441, 160, 800)])
def test_resample_equals_scipy(up, down, n):
    x = noise(n)
    want = signal.resample_poly(x, up, down) if n else x
    np.testing.assert_allclose(resample_poly(x, up, down), want, atol=1e-12)


def test_resample_with_own_taps():
    x = noise(300)
    taps = signal.firwin(31, 1 / 3)
    np.testing.assert_allclose(resample_poly(x, 2, 3, taps),
                               signal.resample_poly(x, 2, 3, window=taps), atol=1e-12)
    with pytest.raises(ValueError):
        resample_poly(x, 2, 3, taps[:-1])
    with pytest.raises(ValueError):
        resample_poly(x, 0, 3)


def test_resample_of_a_tone():
    t48, t16 = np.arange(4800) / 48000, np.arange(1600) / 16000
    y = resample_poly(np.sin(2 * np.pi * 1000 * t48), 1, 3)
    np.testing.assert_allclose(y[100:-100], np.sin(2 * np.pi * 1000 * t16)[100:-100],
                               atol=2e-3)


def test_resample_in_chunks(monkeypatch):
    x = noise(1000)
    want = resample_poly(x, 2, 3)
    monkeypatch.setattr("nupyml.signal.resample._CHUNK", 7)
    np.testing.assert_array_equal(resample_poly(x, 2, 3), want)


def test_resample_memory_does_not_grow_with_the_filter(monkeypatch):
    monkeypatch.setattr("nupyml.signal.resample._CHUNK", 50_000)
    x = np.zeros(200_000)
    tracemalloc.start()
    resample_poly(x, 1, 1000)                           # a filter of 20001 taps
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 15e6                                  # 200 windows at once: 32 MB


@pytest.mark.parametrize("up, down", [(1, 3), (160, 441), (3, 1), (3, 2), (1, 1)])
def test_resampler_is_independent_of_the_blocks(up, down):
    x = noise(2000)
    want = resample_poly(x, up, down)
    stream = Resampler(up, down)
    for _ in range(2):                                  # flush starts again
        parts = [stream.process(b) for b in blocks(x)] + [stream.flush()]
        np.testing.assert_allclose(np.concatenate(parts), want, atol=1e-12)
    assert len(stream.history_) == 0


def test_resampler_memory_and_save(tmp_path):
    x = noise(5000)
    stream = Resampler(160, 441)
    head = stream.process(x[:3000])
    assert len(stream.history_) <= stream.phases_.shape[1] + 3
    save(stream, tmp_path / "r.npz")
    other = load(tmp_path / "r.npz")
    got = np.r_[head, other.process(x[3000:]), other.flush()]
    np.testing.assert_allclose(got, resample_poly(x, 160, 441), atol=1e-12)


@pytest.mark.parametrize("estimator", [SOSFilter(butterworth(2, 0.3)), Resampler()])
def test_conformance(estimator):
    check_estimator(estimator)
