"""Thresholds: exhaustive search over the splits, brute-force windows, closed forms.

The stored numbers come from scikit-image 0.26.0 on the images of ``_images``.
"""
from itertools import combinations

import numpy as np
import pytest

from nupyml.image import (
    bernsen_threshold, bradley_threshold, intermeans_threshold,
    max_entropy_threshold, minimum_error_threshold, multi_otsu_thresholds,
    niblack_threshold, otsu_threshold, sauvola_threshold, triangle_threshold,
    wolf_jolion_threshold, yen_threshold)

GLOBAL = [otsu_threshold, intermeans_threshold, max_entropy_threshold,
          minimum_error_threshold, triangle_threshold, yen_threshold]


def _images():
    rng = np.random.default_rng(0)
    two = np.concatenate([rng.normal(60, 12, 3000), rng.normal(170, 25, 1000)])
    tail = np.concatenate([rng.normal(40, 6, 3900), rng.uniform(40, 250, 100)])
    return [np.clip(a, 0, 255).astype(np.uint8).reshape(50, 80)
            for a in (two, tail, 255 - tail)]


# skimage.filters threshold_otsu, threshold_triangle, threshold_yen
STORED = {otsu_threshold: [115, 103, 146],
          triangle_threshold: [90, 56, 198],
          yen_threshold: [83, 58, 195]}


@pytest.mark.parametrize("function", list(STORED))
def test_stored_reference_values(function):
    assert [function(image) for image in _images()] == STORED[function]


def test_stored_multi_otsu_and_float_triangle():
    cuts = [multi_otsu_thresholds(image).tolist() for image in _images()]
    assert cuts == [[100, 170], [74, 160], [89, 173]]
    # a float image has 256 bins over its own range, not one bin for each level
    # scikit-image gives the centre 65.52734375 of that bin; this is its top
    x = _images()[0] / 255.0
    half_bin = (x.max() - x.min()) / 512
    assert triangle_threshold(x) == pytest.approx(65.52734375 / 255 + half_bin, abs=1e-12)


def _best_split(image, score):
    """Exhaustive search: the first level that maximises ``score``."""
    x = image.ravel().astype(float)
    cuts = np.arange(x.min(), x.max())
    values = [score(x[x <= t], x[x > t]) for t in cuts]
    return cuts[int(np.nanargmax(values))]


def _entropy(part):
    p = np.unique(part, return_counts=True)[1] / len(part)
    return -(p * np.log(p)).sum()


def _minimum_error_score(a, b):
    if a.std() == 0 or b.std() == 0:
        return np.nan
    n = len(a) + len(b)
    return -sum(len(c) / n * (np.log(c.std()) - np.log(len(c) / n)) for c in (a, b))


@pytest.mark.parametrize("function, score", [
    (otsu_threshold,
     lambda a, b: len(a) * len(b) * (a.mean() - b.mean()) ** 2),
    (max_entropy_threshold, lambda a, b: _entropy(a) + _entropy(b)),
    (minimum_error_threshold, _minimum_error_score),
])
def test_exhaustive_search(function, score):
    for image in _images():
        assert function(image) == _best_split(image, score)


def test_multi_otsu_against_all_combinations():
    rng = np.random.default_rng(1)
    image = rng.choice([0, 1, 2, 5, 9, 10, 11, 18, 19], 200,
                       p=[.2, .1, .05, .2, .1, .1, .05, .1, .1]).astype(np.uint8)
    x = image.astype(float)
    for n_classes in (2, 3, 4):
        def between(cuts):
            classes = np.digitize(x, cuts, right=True)
            if len(np.unique(classes)) < n_classes:
                return -np.inf
            return sum((classes == c).sum() * (x[classes == c].mean() - x.mean()) ** 2
                       for c in range(n_classes))
        best = max(between(c) for c in combinations(range(19), n_classes - 1))
        found = multi_otsu_thresholds(image, n_classes)
        assert between(found) == pytest.approx(best, rel=1e-12)
    assert multi_otsu_thresholds(image, 2)[0] == otsu_threshold(image)
    with pytest.raises(ValueError, match="occupied"):
        multi_otsu_thresholds(image, 10)


def test_intermeans_is_a_fixed_point():
    for image in _images():
        t = intermeans_threshold(image)
        assert t == pytest.approx(
            (image[image <= t].mean() + image[image > t].mean()) / 2, abs=1e-9)


@pytest.mark.parametrize("function", GLOBAL)
def test_edges(function):
    assert function(np.full((4, 4), 7, np.uint8)) == 7
    assert function(np.array([0.25])) == 0.25
    with pytest.raises(ValueError, match="empty"):
        function(np.empty((0, 3)))
    with pytest.raises(ValueError, match="NaN"):
        function(np.array([0.0, np.nan]))


# the triangle level depends on the bins, so it has its own stored value above
@pytest.mark.parametrize("function", [f for f in GLOBAL if f is not triangle_threshold])
def test_float_image_in_the_units_of_the_image(function):
    image = _images()[0]
    t = function(image / 255.0)
    assert t * 255 == pytest.approx(function(image), abs=1.5)


def test_two_levels():
    image = np.array([[10, 10, 10], [200, 200, 200]], np.uint8)
    for function in (otsu_threshold, max_entropy_threshold, yen_threshold,
                     intermeans_threshold, triangle_threshold):
        assert 10 <= function(image) < 200
    with pytest.raises(ValueError, match="two levels"):
        minimum_error_threshold(image)


def _windows(image, window):
    half = window // 2
    padded = np.pad(image.astype(float), half, mode="reflect")
    return np.lib.stride_tricks.sliding_window_view(padded, (window, window))


def test_local_thresholds_against_brute_force_windows():
    image = _images()[0][:20, :23]
    w = _windows(image, 7)
    mean, std = w.mean((2, 3)), w.std((2, 3))
    low, high = w.min((2, 3)), w.max((2, 3))
    np.testing.assert_allclose(niblack_threshold(image, 7), mean - 0.2 * std)
    np.testing.assert_allclose(sauvola_threshold(image, 7),
                               mean * (1 + 0.5 * (std / 128 - 1)))
    np.testing.assert_allclose(
        wolf_jolion_threshold(image, 7),
        mean - 0.5 * (1 - std / std.max()) * (mean - image.min()))
    flat = np.where((low + high) / 2 >= 127.5, -np.inf, np.inf)
    np.testing.assert_allclose(
        bernsen_threshold(image, 7, contrast_min=60),
        np.where(high - low < 60, flat, (low + high) / 2))
    assert (high - low < 60).any() and (high - low >= 60).any()


def test_bradley_against_cut_off_windows():
    image = _images()[0][:12, :17]
    expected = [[0.85 * image[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].mean()
                 for j in range(17)] for i in range(12)]
    np.testing.assert_allclose(bradley_threshold(image, 5), expected)
    np.testing.assert_array_equal(bradley_threshold(image), bradley_threshold(image, 3))


def test_local_reads_text_under_uneven_light():
    page = np.tile(np.linspace(0.3, 1.0, 64), (32, 1))
    text = np.zeros(page.shape, bool)
    text[10:13, 4:60:6] = True
    image = np.where(text, page * 0.3, page)
    for function in (bradley_threshold, sauvola_threshold):
        kwargs = {} if function is bradley_threshold else {"k": 0.2}
        np.testing.assert_array_equal(image <= function(image, 15, **kwargs), text)


@pytest.mark.parametrize("function", [niblack_threshold, sauvola_threshold,
                                      wolf_jolion_threshold, bernsen_threshold,
                                      bradley_threshold])
def test_local_edges(function):
    assert function(np.full((3, 3), 0.5), 5).shape == (3, 3)
    with pytest.raises(ValueError, match="odd"):
        function(np.zeros((5, 5)), 4)
    with pytest.raises(ValueError, match="2-D"):
        function(np.zeros((5, 5, 3)), 3)


@pytest.mark.parametrize("function", [otsu_threshold, yen_threshold,
                                      max_entropy_threshold, triangle_threshold,
                                      minimum_error_threshold,
                                      lambda x: multi_otsu_thresholds(x, 2)[0]])
def test_a_bin_is_never_split_by_its_own_threshold(function):
    # 256 bins for a wide integer image and for floats
    image = np.concatenate([[0], np.repeat(np.arange(200, 229), 30),
                            np.repeat(np.arange(59000, 60000, 10), 5)])
    for x in (image.astype(np.uint16), image / 60000):
        counts, edges = np.histogram(x, 256, range=(float(x.min()), float(x.max())))
        dark = (x <= function(x)).sum()
        assert dark in np.cumsum(counts)


def test_otsu_keeps_a_narrow_mode_on_one_side():
    image = np.concatenate([[0], np.repeat(np.arange(200, 229), 30),
                            np.repeat(np.arange(59000, 60000, 10), 5)]).astype(np.uint16)
    assert (image > otsu_threshold(image)).sum() == 500


def test_default_range_of_sauvola_and_bernsen():
    image = _images()[0][:12, 12:30]
    for x, r in ((image.astype(np.uint16) * 257, 32768), (image / 255, 0.5)):
        w = _windows(x, 5)
        np.testing.assert_allclose(sauvola_threshold(x, 5),
                                   w.mean((2, 3)) * (1 + 0.5 * (w.std((2, 3)) / r - 1)))
    for step, flat in ((14, True), (16, False)):
        for x in (np.array([[100, 100 + step]] * 2, np.uint8),
                  np.array([[100, 100 + step]] * 2) / 255):
            assert np.isinf(bernsen_threshold(x, 3)).all() == flat


def test_the_type_range_must_be_known():
    for function in (sauvola_threshold, bernsen_threshold):
        with pytest.raises(ValueError, match="uint8 or uint16"):
            function(np.zeros((4, 4), np.int64), 3)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            function(np.full((4, 4), 200.0), 3)
    assert sauvola_threshold(np.full((4, 4), 200.0), 3, r=128).shape == (4, 4)


@pytest.mark.parametrize("function", [sauvola_threshold, bernsen_threshold])
def test_local_default_range_allows_the_rounding_of_a_filter(function):
    image = np.tile([-2e-16, 1 + 2e-16], (4, 2))
    np.testing.assert_allclose(function(image, 3), function(np.clip(image, 0, 1), 3),
                               atol=1e-12)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        function(np.full((4, 4), -0.5), 3)


@pytest.mark.parametrize("function", [otsu_threshold, yen_threshold, max_entropy_threshold,
                                      triangle_threshold, minimum_error_threshold])
def test_a_pixel_on_the_edge_of_a_bin(function):
    # each of the 256 bins holds two values: its lower edge and its middle
    rng = np.random.default_rng(8)
    for _ in range(20):
        image = np.repeat(np.arange(513) / 512, rng.integers(1, 40, 513))
        counts = np.histogram(image, 256, range=(0, 1))[0]
        assert (image <= function(image)).sum() in np.cumsum(counts)


@pytest.mark.parametrize("function", [otsu_threshold, yen_threshold, max_entropy_threshold,
                                      intermeans_threshold, triangle_threshold])
def test_neighbouring_floats(function):
    for low, high in ((1.0, np.nextafter(1.0, 2)), (0.3, np.nextafter(0.3, 1)), (10, 11)):
        for n_low, n_high in ((5, 3), (3, 5)):
            image = np.array([low] * n_low + [high] * n_high)
            assert (image > function(image)).sum() == n_high


def test_neighbouring_floats_have_no_minimum_error_split():
    with pytest.raises(ValueError, match="two levels in each class"):
        minimum_error_threshold(np.array([1.0] * 5 + [np.nextafter(1.0, 2)] * 3))
