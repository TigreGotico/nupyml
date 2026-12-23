"""Lengths, borders, windows and frame shapes of the signal functions.

Expected values come from scipy.signal, a least-squares solve, an enumeration of
all warping paths, and numbers computed once with PyWavelets 1.10 and librosa
1.0.1, which are not test dependencies.
"""
import warnings

import numpy as np
import pytest
from scipy import signal as ss

from nupyml import signal as sg
from nupyml.autograd import Tensor, gradcheck
from nupyml.nn import soft_dtw
from nupyml.sequence import dtw_distance, dtw_path
from nupyml.signal.spectral import _mel_filterbank
from nupyml.timeseries import dtw_barycenter_averaging
from nupyml.tsclass import KNeighborsTimeSeriesClassifier


def noise(*shape, seed=0):
    return np.random.RandomState(seed).randn(*shape)


# --- wavelets -------------------------------------------------------------

@pytest.mark.parametrize("wavelet", ["haar", "db2"])
@pytest.mark.parametrize("level", [None, 1, 3, 6])
def test_dwt_reconstructs_every_length(wavelet, level):
    for n in list(range(1, 70)) + [1001, 16000]:
        x = noise(n, seed=n)
        rec = sg.idwt(sg.dwt(x, wavelet, level), wavelet)
        assert n <= len(rec) <= n + 1
        np.testing.assert_allclose(rec[:n], x, atol=1e-9)
        if n % 2 == 0:
            assert len(rec) == n


def test_dwt_odd_length_coefficients_match_pywavelets_haar():
    # pywt.wavedec(np.arange(1., 8.) ** 2, "haar", "periodization", 2)
    got = sg.dwt(np.arange(1.0, 8.0) ** 2, "haar", level=2)
    want = [[15.0, 79.5], [-10.0, -18.5],
            [-2.1213203436, -4.9497474683, -7.7781745931, 0.0]]
    assert [len(c) for c in got] == [2, 2, 4]
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, atol=1e-9)


def test_dwt_odd_level_repeats_the_last_sample():
    x = noise(9)
    a, d = sg.dwt(x, "db2", level=1)
    assert np.sum(a ** 2) + np.sum(d ** 2) == pytest.approx(np.sum(x ** 2) + x[-1] ** 2)


def test_idwt_reads_coefficients_with_floor_lengths():
    """The form that dropped odd samples: cD1 of 5 values over cA2, cD2 of 2."""
    s = np.sqrt(0.5)
    a2, d2, d1 = np.array([2.0, 4.0]), np.array([0.0, 2.0]), np.zeros(5)
    a1 = s * np.array([2.0, 2.0, 6.0, 2.0])
    np.testing.assert_allclose(sg.idwt([a2, d2, d1], "haar"), s * np.repeat(a1, 2))


def test_wavelet_denoise_keeps_a_clean_sine():
    x = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)
    np.testing.assert_allclose(sg.wavelet_denoise(x, threshold=0.0), x, atol=1e-9)


@pytest.mark.parametrize("n", [1, 3, 5, 9, 1001])
def test_wavelet_denoise_keeps_an_odd_length(n):
    x = noise(n)
    np.testing.assert_allclose(sg.wavelet_denoise(x, threshold=0.0), x, atol=1e-9)


# --- STFT and its inverse -------------------------------------------------

WINDOWS = ["hann", "hamming", "blackman", "boxcar", ("kaiser", 8.6)]


def frames_of(x, frame_length, hop):
    return np.stack([x[i:i + frame_length]
                     for i in range(0, len(x) - frame_length + 1, hop)])


@pytest.mark.parametrize("window", WINDOWS + ["rectangular", None, "array"])
def test_stft_applies_the_window(window):
    x = noise(1000)
    if window == "array":
        window = w = np.linspace(0.1, 1.0, 64)
    else:
        name = "boxcar" if window in (None, "rectangular") else window
        w = ss.get_window(name, 64)
    np.testing.assert_allclose(sg.stft(x, 64, 16, window),
                               np.fft.rfft(frames_of(x, 64, 16) * w), atol=1e-12)


@pytest.mark.parametrize("window", ["xyz", "hanning", "kaiser", ("kaiser",),
                                    ("gauss", 2.0), np.ones(63)])
def test_stft_rejects_an_unknown_window(window):
    with pytest.raises(ValueError, match="window"):
        sg.stft(noise(100), 64, window=window)


@pytest.mark.parametrize("n", [0, 1, 63])
def test_stft_rejects_a_signal_shorter_than_one_frame(n):
    with pytest.raises(ValueError, match="fewer than one frame"):
        sg.stft(np.ones(n), 64)
    assert sg.stft(np.ones(64), 64).shape == (1, 33)


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("frame_length,hop", [(64, 16), (64, 32), (63, 10), (64, None)])
def test_istft_gives_the_padded_signal_back(window, frame_length, hop):
    x = noise(640)
    padded = np.pad(x, frame_length)
    y = sg.istft(sg.stft(padded, frame_length, hop, window), frame_length, hop, window)
    np.testing.assert_allclose(y[frame_length:frame_length + len(x)], x, atol=1e-10)


@pytest.mark.filterwarnings("ignore:NOLA")    # hann[0] = 0, without padding
@pytest.mark.parametrize("window", WINDOWS)
def test_istft_of_a_changed_spectrogram_is_the_scipy_overlap_add(window):
    S = noise(9, 33) + 1j * noise(9, 33, seed=1)
    w = ss.get_window(window, 64)
    _, want = ss.istft(S.T / w.sum(), window=w, nperseg=64, noverlap=48,
                       boundary=False)
    got = sg.istft(S, 64, 16, window)
    assert got.shape == want.shape == (8 * 16 + 64,)
    inner = slice(1, -1)          # end samples: the two use different thresholds
    np.testing.assert_allclose(got[inner], want[inner], atol=1e-10)


def test_istft_is_the_least_squares_signal():
    frame_length, hop, n = 16, 4, 48
    w = ss.get_window("hamming", frame_length)
    starts = range(0, n - frame_length + 1, hop)
    A = np.zeros((len(starts) * frame_length, n))
    for i, s in enumerate(starts):
        A[i * frame_length:(i + 1) * frame_length, s:s + frame_length] = np.diag(w)
    frames = noise(len(starts), frame_length)
    want = np.linalg.lstsq(A, frames.ravel(), rcond=None)[0]
    got = sg.istft(np.fft.rfft(frames), frame_length, hop, "hamming")
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_istft_gives_zero_where_the_window_condition_fails():
    y = sg.istft(sg.stft(np.ones(32), 8, 12), 8, 12)     # hop longer than a frame
    assert y.shape == (32,)
    covered = np.zeros(32, bool)
    for s in (0, 12, 24):
        covered[s + 1:s + 8] = True                      # hann[0] is 0
    np.testing.assert_allclose(y, covered.astype(float), atol=1e-12)


@pytest.mark.parametrize("S", [np.zeros((3, 32)), np.zeros(33)])
def test_istft_rejects_a_wrong_shape(S):
    with pytest.raises(ValueError, match="n_frames"):
        sg.istft(S, 64)


# --- mel filters ----------------------------------------------------------

@pytest.mark.parametrize("frame_length,bands,weights", [
    (400, [1, 3, 6, 10], [{1: 0.7835525565}, {2: 0.4744159877},
                          {4: 0.6129970084}, {7: 0.8128365702}]),
    (512, [2], [{2: 0.7459967372}]),
])
def test_bands_with_no_rounded_bin_have_the_librosa_weights(frame_length, bands,
                                                           weights):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fb = _mel_filterbank(80, frame_length, 16000)
    assert fb.any(axis=1).all()
    for band, want in zip(bands, weights):
        assert np.flatnonzero(fb[band]).tolist() == list(want)
        np.testing.assert_allclose(fb[band, list(want)], list(want.values()),
                                   atol=1e-9)


def test_a_band_narrower_than_the_bin_spacing_warns():
    # librosa.filters.mel(sr=16000, n_fft=256, n_mels=80, htk=True) leaves 0 and 3
    with pytest.warns(UserWarning, match="2 of 80 mel bands"):
        mel = sg.mel_spectrogram(noise(1000), n_filters=80)
    assert np.flatnonzero(~mel.any(axis=0)).tolist() == [0, 3]


def test_bands_with_a_rounded_bin_keep_the_rounded_triangles():
    sr, n_fft, n = 16000, 256, 26
    mels = np.linspace(0, 2595 * np.log10(1 + sr / 2 / 700), n + 2)
    edges = np.floor((n_fft + 1) * 700 * (10 ** (mels / 2595) - 1) / sr)
    k = np.arange(n_fft // 2 + 1)
    for row, lo, mid, hi in zip(_mel_filterbank(n, n_fft, sr),
                                edges, edges[1:], edges[2:]):
        want = np.interp(k, [lo, mid, hi], [0, 1, 0], left=0, right=0)
        np.testing.assert_allclose(row, want, atol=1e-12)


# --- DTW on frames ----------------------------------------------------------

def path_costs(C):
    """The cost of every monotone path through the cost matrix ``C``."""
    n, m = C.shape

    def walk(i, j):
        if (i, j) == (n - 1, m - 1):
            return [C[i, j]]
        steps = [(i + 1, j), (i, j + 1), (i + 1, j + 1)]
        return [C[i, j] + c for a, b in steps if a < n and b < m for c in walk(a, b)]

    return np.array(walk(0, 0))


def test_dtw_on_frames_is_the_cheapest_path():
    a, b = noise(5, 3), noise(6, 3, seed=1)
    C = np.sqrt(((a[:, None] - b[None]) ** 2).sum(axis=2))
    best = path_costs(C).min()
    assert dtw_distance(a, b) == pytest.approx(best)
    assert dtw_distance(a, b, window=6) == pytest.approx(best)
    path, cost = dtw_path(a, b)
    assert cost == pytest.approx(best)
    assert sum(C[i, j] for i, j in path) == pytest.approx(best)


@pytest.mark.parametrize("gamma", [0.1, 1.0])
def test_soft_dtw_on_frames_is_the_soft_minimum_over_paths(gamma):
    a, b = noise(4, 3), noise(5, 3, seed=1)
    C = ((a[:, None] - b[None]) ** 2).sum(axis=2)
    costs = path_costs(C)
    low = costs.min()
    want = low - gamma * np.log(np.exp(-(costs - low) / gamma).sum())
    assert float(soft_dtw(a, b, gamma).data) == pytest.approx(want)
    gradcheck(lambda x, y: soft_dtw(x, y, gamma), [a, b])


def test_dtw_results_for_one_number_per_frame_are_unchanged():
    a, b = noise(9), np.random.RandomState(0).randn(21)[9:]
    for x, y in [(a, b), (a[:, None], b[:, None]), (a, b[:, None])]:
        assert dtw_distance(x, y) == float.fromhex("0x1.33895fe1d33cap+3")
        assert dtw_distance(x, y, window=4) == float.fromhex("0x1.358f6f1e1758dp+3")
        assert dtw_path(x, y)[1] == float.fromhex("0x1.33895fe1d33cap+3")
        assert float(soft_dtw(x, y, 0.5).data) == pytest.approx(
            float.fromhex("0x1.3169538f3ff82p+3"), rel=1e-14)


@pytest.mark.parametrize("f", [dtw_distance, dtw_path, soft_dtw])
@pytest.mark.parametrize("a,b", [(np.zeros((4, 3)), np.zeros((4, 2))),
                                 (np.zeros((4, 3)), np.zeros(4))])
def test_dtw_rejects_unequal_features(f, a, b):
    with pytest.raises(ValueError, match="features"):
        f(a, b)


def test_barycenter_of_equal_frame_series_is_that_series():
    s = noise(6, 3)
    np.testing.assert_allclose(dtw_barycenter_averaging([s, s, s]), s)


def test_soft_dtw_takes_tensors_of_frames():
    x = Tensor(noise(4, 2), requires_grad=True)
    soft_dtw(x, noise(5, 2, seed=1)).backward()
    assert x.grad.shape == (4, 2)


@pytest.mark.parametrize("n,m,window", [(10, 4, 5), (4, 10, 0)])
def test_dtw_window_smaller_than_the_length_difference_raises(n, m, window):
    with pytest.raises(ValueError, match=f"window={window} .* difference 6"):
        dtw_distance(noise(n), noise(m), window=window)


def test_dtw_window_equal_to_the_length_difference_has_a_path():
    a, b = noise(7), noise(4, seed=1)
    C = np.abs(a[:, None] - b[None])
    got = dtw_distance(a, b, window=3)
    assert np.isfinite(got) and got >= path_costs(C).min() - 1e-12


def test_classifier_takes_frames_with_several_features():
    train, test = noise(6, 4, 2), noise(5, 4, 2, seed=1)
    y = np.arange(6)                                  # the label names the series
    want = [np.argmin([path_costs(np.linalg.norm(t[:, None] - r[None], axis=2)).min()
                       for r in train]) for t in test]
    clf = KNeighborsTimeSeriesClassifier().fit(train, y)
    assert clf.predict(test).tolist() == want
    with pytest.raises(ValueError, match="inconsistent"):
        clf.fit(train, y[:5])


# --- peaks ----------------------------------------------------------------

@pytest.mark.parametrize("x", [
    [0, 1, 1, 0], [0, 1, 1, 1, 0], [0, 2, 2, 3, 0], [0, 3, 2, 2, 0], [1, 1, 0],
    [0, 1, 1], [2, 2, 2], [0, 1, 1, 2, 2, 1, 0], [], [1], [1, 2],
    [0, np.inf, np.inf, 0], [0, 1, np.nan, 1, 0],
])
def test_find_peaks_is_scipy_on_flat_tops(x):
    x = np.array(x, float)
    assert sg.find_peaks(x).tolist() == ss.find_peaks(x)[0].tolist()


def test_find_peaks_is_scipy_on_random_steps():
    rng = np.random.RandomState(0)
    for _ in range(300):
        x = rng.randint(0, 3, size=rng.randint(1, 30)).astype(float)
        assert sg.find_peaks(x).tolist() == ss.find_peaks(x)[0].tolist()
        assert sg.find_peaks(x, height=2).tolist() == ss.find_peaks(x, height=2)[0].tolist()


def test_find_peaks_distance_is_scipy():
    rng = np.random.RandomState(1)
    for trial in range(600):
        n = rng.randint(1, 200)
        x = (rng.randn(n) if trial % 3 == 0 else       # distinct heights
             rng.randint(0, 3, size=n).astype(float) if trial % 3 == 1 else   # ties
             np.repeat(rng.randint(0, 4, size=n), rng.randint(1, 4)).astype(float))
        for distance in (1, 2, 3, 7):
            assert (sg.find_peaks(x, distance=distance).tolist()
                    == ss.find_peaks(x, distance=distance)[0].tolist())
            assert (sg.find_peaks(x, height=1, distance=distance).tolist()
                    == ss.find_peaks(x, height=1, distance=distance)[0].tolist())


def test_find_peaks_keeps_a_peak_exactly_distance_away():
    assert sg.find_peaks([0, 2, 0, 1, 0], distance=2).tolist() == [1, 3]
    assert sg.find_peaks([0, 2, 0, 1, 0], distance=3).tolist() == [1]
