"""Contrast functions against OpenCV values, closed forms and a plain loop.

The stored numbers come from opencv-python-headless 5.1.0 on ``_image``.
"""
import numpy as np
import pytest

from nupyml.image import clahe, equalize_histogram, gamma_correction
from nupyml.image.contrast import _clip_histograms

EQUALIZE = [528546, 8, 24, 100, 20, 39, 143, 95, 127, 196]
CLAHE_TILES = [[120, 199, 210, 122], [135, 190, 244, 237], [112, 228, 221, 62], [198, 113, 177, 154]]


def _image(shape=(64, 64), seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    return np.clip(40 + x + y / 2 + rng.normal(0, 8, shape), 0, 255).astype(np.uint8)


def _probe(image):
    return [int(image.sum())] + image[5::20, 5::20].ravel().tolist()


def test_equalize_against_opencv_and_the_formula():
    image = _image()
    out = equalize_histogram(image)
    assert out.dtype == np.uint8
    assert _probe(out) == EQUALIZE                     # cv2.equalizeHist
    cdf = np.array([(image <= v).mean() for v in image.ravel()])
    floor = (image == image.min()).mean()
    np.testing.assert_array_equal(out.ravel(), np.rint((cdf - floor) / (1 - floor) * 255))
    wide = equalize_histogram(image.astype(np.uint16) * 257)
    assert wide.dtype == np.uint16 and wide.max() == 65535 and wide.min() == 0


def test_clahe_tile_mappings_against_opencv():
    # the centre pixel of a 15 x 15 tile takes only the mapping of its own tile.
    # cv2.createCLAHE(clipLimit=1000, tileGridSize=(1, 1)) on each tile alone.
    out = clahe(_image((60, 60)), clip_limit=1000, tiles=(4, 4))
    np.testing.assert_array_equal(out[7::15, 7::15], CLAHE_TILES)


def test_clahe_blends_between_tile_centres():
    image = _image((60, 90))
    whole = clahe(image, 1000, (2, 2))
    def mapping(i, j, level):
        tile = image[30 * i:30 * i + 30, 45 * j:45 * j + 45]
        return (tile <= level).mean() * 255
    for y, x in ((20, 30), (3, 40), (44, 89)):
        fy = np.clip((y + 0.5) / 30 - 0.5, 0, 1)
        fx = np.clip((x + 0.5) / 45 - 0.5, 0, 1)
        expected = sum(wy * wx * mapping(i, j, image[y, x])
                       for i, wy in enumerate((1 - fy, fy)) for j, wx in enumerate((1 - fx, fx)))
        assert whole[y, x] == np.rint(expected)


def test_clahe_one_tile_is_equalisation_by_the_cdf():
    image = _image((20, 30))
    cdf = np.array([(image <= v).mean() for v in image.ravel()]).reshape(image.shape)
    np.testing.assert_array_equal(clahe(image, 1000, (1, 1)), np.rint(cdf * 255))
    # a limit of one mean bin makes a flat histogram: the identity, one level up
    np.testing.assert_allclose(clahe(image, 1.0, (1, 1)), (image + 1.0) * 255 / 256,
                               atol=0.51)


def test_clip_histograms_against_a_loop():
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 3, (50, 16)) * rng.integers(0, 30, (50, 16))
    counts = counts.astype(float)
    for limit in (counts.sum(1).max() / 16, 30.0, 1000.0):
        out = _clip_histograms(counts, limit)
        for row, expected_total in zip(counts, counts.sum(1)):
            low, high = 0.0, limit                     # bisect the share
            for _ in range(100):
                mid = (low + high) / 2
                total = np.minimum(np.minimum(row, limit) + mid, limit).sum()
                low, high = (mid, high) if total < expected_total else (low, mid)
            np.testing.assert_allclose(
                _clip_histograms(row, limit), np.minimum(np.minimum(row, limit) + low, limit),
                atol=1e-8)
        assert out.max() <= limit
        np.testing.assert_allclose(out.sum(1), np.minimum(counts.sum(1), 16 * limit))


def test_clahe_limit_bounds_the_contrast_of_noise():
    flat = np.random.default_rng(2).integers(100, 104, (64, 64)).astype(np.uint8)
    assert clahe(flat, 2.0, (2, 2)).std() < 0.25 * clahe(flat, 100, (2, 2)).std()
    assert clahe(flat.astype(float) / 255).dtype == np.float64
    assert clahe(flat[:13, :11], tiles=(4, 4)).shape == (13, 11)


def test_gamma():
    image = np.array([0, 64, 128, 255], np.uint8)
    np.testing.assert_array_equal(gamma_correction(image, 2), [0, 16, 64, 255])
    np.testing.assert_array_equal(gamma_correction(image, 1, gain=3), [0, 192, 255, 255])
    np.testing.assert_allclose(gamma_correction(image / 255, 0.5), np.sqrt(image / 255))
    with pytest.raises(ValueError, match="negative"):
        gamma_correction(image, -1)


def test_edges():
    flat = np.full((8, 8), 9, np.uint8)
    np.testing.assert_array_equal(equalize_histogram(flat), flat)
    for function in (equalize_histogram, clahe):
        with pytest.raises(ValueError, match="empty"):
            function(np.zeros((0, 4), np.uint8))
        with pytest.raises(ValueError, match="floats in"):
            function(np.full((4, 4), 2.0))
    with pytest.raises(ValueError, match="clip_limit"):
        clahe(flat, 0.5)
    with pytest.raises(ValueError, match="2-D"):
        clahe(flat[0])


def test_clahe_mirrors_the_image_to_whole_tiles():
    # four tiles of 2 columns need 8 columns: the last tile is columns 5 and 4 again,
    # so the last pixel, the lower of its tile, maps to half of the range
    image = np.array([[0, 0, 0, 0, 200, 100]], np.uint8)
    assert clahe(image, 1000, (1, 4))[0, 5] == 128
    assert clahe(image.T, 1000, (4, 1))[5, 0] == 128


def test_refused_input():
    for function in (equalize_histogram, clahe):
        with pytest.raises(ValueError, match="floats in"):
            function(np.zeros((4, 4), np.uint32))
    with pytest.raises(ValueError, match="tiles"):
        clahe(np.zeros((4, 4), np.uint8), tiles=(0, 1))


def test_rounding_of_a_filter_is_allowed():
    image = _image() / 255
    image[:8], image[-8:] = -2e-16, 1 + 2e-16
    clipped = np.clip(image, 0, 1)
    for function in (equalize_histogram, clahe, lambda x: gamma_correction(x, 0.5)):
        np.testing.assert_allclose(function(image), function(clipped), atol=1e-12)


def test_clahe_pads_with_the_border_pixel_first():
    image = _image((13, 11))
    whole = np.pad(image, ((0, 3), (0, 1)), mode="symmetric")
    np.testing.assert_array_equal(clahe(image, tiles=(4, 4)),
                                  clahe(whole, tiles=(4, 4))[:13, :11])
