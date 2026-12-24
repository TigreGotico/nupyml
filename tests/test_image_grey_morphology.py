"""Grey morphology against scipy.ndimage, brute force and threshold sets."""
import numpy as np
import pytest
from scipy import ndimage

from nupyml.image import (
    area_opening, black_tophat, grey_closing, grey_dilation, grey_erosion,
    grey_opening, hit_or_miss, reconstruction, running_minimum, white_tophat)

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
LOPSIDED = np.array([[1, 1, 0], [0, 0, 1]], bool)


def _image(seed=0, shape=(17, 22), levels=50):
    return np.random.default_rng(seed).integers(0, levels, shape).astype(np.uint8)


@pytest.mark.parametrize("footprint", [1, 2, 3, 4, 7, CROSS, LOPSIDED,
                                       np.ones((4, 2), bool)])
def test_erosion_and_dilation_against_scipy(footprint):
    image = _image()
    shape = np.full((footprint, footprint), True) if np.isscalar(footprint) else footprint
    for ours, theirs, fill in ((grey_erosion, ndimage.grey_erosion, 255),
                               (grey_dilation, ndimage.grey_dilation, 0)):
        expected = theirs(image, footprint=shape, mode="constant", cval=fill)
        result = ours(image, footprint)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("window", [1, 2, 3, 8, 31, 80])
def test_running_minimum_brute_force(window):
    x = np.random.default_rng(1).normal(size=(3, 29))
    before = window // 2
    expected = [[row[max(i - before, 0):i - before + window].min()
                 for i in range(29)] for row in x]
    np.testing.assert_array_equal(running_minimum(x, window), expected)
    np.testing.assert_array_equal(running_minimum(x.T, window, axis=0).T, expected)


def test_opening_closing_and_tophats():
    image = _image().astype(float) / 49
    for footprint in (3, LOPSIDED):
        opened, closed = grey_opening(image, footprint), grey_closing(image, footprint)
        assert (opened <= image).all() and (closed >= image).all()
        np.testing.assert_array_equal(grey_opening(opened, footprint), opened)
        np.testing.assert_array_equal(grey_closing(closed, footprint), closed)
        np.testing.assert_allclose(white_tophat(image, footprint), image - opened)
        np.testing.assert_allclose(black_tophat(image, footprint), closed - image)
    speck = np.zeros((9, 9), np.uint8)
    speck[4, 4] = 200
    np.testing.assert_array_equal(white_tophat(speck), speck)
    np.testing.assert_array_equal(black_tophat(200 - speck), speck)
    assert white_tophat(speck > 0).sum() == 1


def test_hit_or_miss_against_scipy():
    binary = _image(2, levels=2).astype(bool)
    hit = np.array([[0, 0, 0], [0, 1, 1], [0, 1, 0]], bool)
    miss = np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0]], bool)
    for h, m in ((hit, miss), (hit, ~hit)):
        expected = ndimage.binary_hit_or_miss(binary, h, m)
        np.testing.assert_array_equal(hit_or_miss(binary, h, m), expected)
    assert hit_or_miss(np.ones((1, 1), bool), np.array([[1]]), CROSS ^ True).all()
    with pytest.raises(ValueError, match="share"):
        hit_or_miss(binary, hit, hit)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_reconstruction_against_iterated_dilation(connectivity):
    footprint = CROSS if connectivity == 4 else np.ones((3, 3), bool)
    mask = _image(3)
    marker = np.where(_image(4) > 44, mask, 0).astype(np.uint8)
    expected = marker
    while True:
        step = np.minimum(ndimage.grey_dilation(
            expected, footprint=footprint, mode="constant"), mask)
        if np.array_equal(step, expected):
            break
        expected = step
    result = reconstruction(marker, mask, connectivity=connectivity)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(
        reconstruction(255 - marker, 255 - mask, "erosion", connectivity), 255 - expected)


def test_reconstruction_long_path_and_errors():
    mask = np.zeros((5, 9))
    mask[0], mask[:, -1], mask[-1] = 1, 1, 1
    marker = np.zeros_like(mask)
    marker[0, 0] = 1
    np.testing.assert_array_equal(reconstruction(marker, mask), mask)
    with pytest.raises(ValueError, match="above"):
        reconstruction(mask + 1, mask)
    with pytest.raises(ValueError, match="below"):
        reconstruction(mask - 1, mask, "erosion")
    with pytest.raises(ValueError, match="connectivity"):
        reconstruction(marker, mask, connectivity=6)


def _area_opening_by_levels(image, area, structure):
    """The highest level at which the part that holds the pixel is large enough."""
    out = np.full(image.shape, image.min())
    for level in np.unique(image):
        labels, _ = ndimage.label(image >= level, structure)
        large = np.bincount(labels.ravel()) >= area
        large[0] = False
        out[large[labels]] = level
    return out


@pytest.mark.parametrize("connectivity", [4, 8])
def test_area_opening_against_threshold_sets(connectivity):
    structure = CROSS if connectivity == 4 else np.ones((3, 3))
    for seed in range(8):
        image = _image(seed, (11, 13), levels=6 if seed % 2 else 40)
        for area in (1, 2, 5, 20, 143, 500):
            np.testing.assert_array_equal(
                area_opening(image, area, connectivity),
                _area_opening_by_levels(image, area, structure))


def test_edges():
    one = np.array([[0.5]])
    for function in (grey_erosion, grey_dilation, grey_opening, grey_closing):
        np.testing.assert_array_equal(function(one), one)
    np.testing.assert_array_equal(area_opening(one, 10), one)
    with pytest.raises(ValueError, match="2-D"):
        grey_erosion(np.zeros(4))
    with pytest.raises(ValueError, match="NaN"):
        grey_erosion(np.full((2, 2), np.nan))
    with pytest.raises(ValueError, match="footprint"):
        grey_erosion(one, np.zeros((3, 3)))


def test_hit_or_miss_with_large_patterns_against_scipy():
    rng = np.random.default_rng(5)
    for shape in ((5, 5), (7, 3), (9, 9)):
        for _ in range(20):
            binary = rng.random((8, 10)) < 0.7
            kind = rng.choice(3, shape, p=[0.04, 0.04, 0.92])
            np.testing.assert_array_equal(
                hit_or_miss(binary, kind == 0, kind == 1),
                ndimage.binary_hit_or_miss(binary, kind == 0, kind == 1)
                if (kind == 1).any() else ndimage.binary_erosion(binary, kind == 0))


def test_hit_or_miss_refuses_a_kernel_with_other_values():
    with pytest.raises(ValueError, match="0 and 1"):
        hit_or_miss(np.eye(3, dtype=bool), np.array([[-1, 1, -1]]))


@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.float32])
def test_reconstruction_of_two_types(dtype):
    mask = _image(6)
    marker = mask.astype(dtype) - 20
    result = reconstruction(marker, mask)
    assert result.dtype == np.result_type(dtype, np.uint8)
    np.testing.assert_array_equal(
        result, reconstruction(marker.astype(float), mask.astype(float)))


@pytest.mark.parametrize("size", [0, -1, 2.5, (3, 3)])
def test_bad_footprint(size):
    with pytest.raises(ValueError, match="footprint"):
        grey_erosion(np.zeros((4, 4)), size)


def test_reconstruction_of_an_integer_marker_under_a_float_mask():
    mask = _image(6) + 0.5
    marker = (_image(6) // 2).astype(np.uint8)
    result = reconstruction(marker, mask)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, reconstruction(marker.astype(float), mask))


def test_hit_or_miss_with_a_miss_larger_than_the_hit():
    binary = np.random.default_rng(2).random((12, 14)) < 0.15
    miss = np.zeros((5, 5), bool)
    miss[0], miss[-1], miss[:, 0], miss[:, -1] = True, True, True, True
    centre = np.zeros((5, 5), bool)
    centre[2, 2] = True
    np.testing.assert_array_equal(hit_or_miss(binary, [[1]], miss),
                                  ndimage.binary_hit_or_miss(binary, centre, miss))
    with pytest.raises(ValueError, match="0 and 1"):
        hit_or_miss(binary, [[0, 1, 0]], [[-1, 0, 1]])
