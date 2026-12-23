"""Colour spaces against colorsys, the published matrices and stored values."""
import colorsys

import numpy as np
import pytest

from nupyml.image import (
    gray_to_rgb, hsv_to_rgb, lab_to_rgb, rgb_to_gray, rgb_to_hsv, rgb_to_lab,
    rgb_to_ycbcr, ycbcr_to_rgb)

COLOURS = np.vstack([np.random.default_rng(0).random((200, 3)), np.eye(3),
                     1 - np.eye(3), np.zeros(3), np.ones(3), np.full(3, 0.01)])


def test_hsv_against_colorsys():
    expected = np.array([colorsys.rgb_to_hsv(*c) for c in COLOURS])
    np.testing.assert_allclose(rgb_to_hsv(COLOURS), expected, atol=1e-12)
    expected = [colorsys.hsv_to_rgb(*c) for c in COLOURS]
    np.testing.assert_allclose(hsv_to_rgb(COLOURS), expected, atol=1e-12)


# skimage.color.rgb2lab (0.26.0) and rgb2ycbcr / 255 of these colours
PROBES = np.array([[1, 0, 0], [0.2, 0.4, 0.6], [0.01, 0.02, 0.03], [1, 1, 1]])
LAB = [[53.2405879, 80.0923082, 67.2027510],
       [42.0080006, -0.1540412, -32.8428974],
       [1.3000539, -0.3123503, -1.1997650],
       [100.0000000, -0.0024549, 0.0046534]]
YCBCR = [[0.3195333, 0.3537373, 0.9411765],
       [0.3744980, 0.6194486, 0.3998322],
       [0.0783327, 0.5078352, 0.4968544],
       [0.9215686, 0.5019608, 0.5019608]]


def test_lab_and_studio_ycbcr_stored_values():
    # skimage rounds the slope of the dark part to 7.787; CIE gives 841/108
    np.testing.assert_allclose(rgb_to_lab(PROBES), LAB, atol=1e-5)
    np.testing.assert_allclose(rgb_to_ycbcr(PROBES, full_range=False), YCBCR, atol=1e-6)


def test_full_range_ycbcr_is_jfif():
    # the constants of the JFIF 1.02 specification, four decimals
    jfif = np.array([[0.299, 0.587, 0.114], [-0.1687, -0.3313, 0.5],
                     [0.5, -0.4187, -0.0813]])
    np.testing.assert_allclose(rgb_to_ycbcr(COLOURS),
                               COLOURS @ jfif.T + [0, 128 / 255, 128 / 255], atol=1e-4)


def test_round_trips():
    for forward, back, tolerance in (
            (rgb_to_hsv, hsv_to_rgb, 1e-12), (rgb_to_ycbcr, ycbcr_to_rgb, 1e-12),
            (rgb_to_lab, lab_to_rgb, 1e-6)):
        np.testing.assert_allclose(back(forward(COLOURS)), COLOURS, atol=tolerance)
    studio = rgb_to_ycbcr(COLOURS, full_range=False)
    np.testing.assert_allclose(ycbcr_to_rgb(studio, full_range=False), COLOURS, atol=1e-12)


def test_types_shapes_and_gray():
    image = np.array([[[255, 0, 0], [0, 255, 0]]], np.uint8)
    np.testing.assert_allclose(rgb_to_gray(image), [[0.299, 0.587]])
    np.testing.assert_allclose(rgb_to_gray(image.astype(np.uint16) * 257), [[0.299, 0.587]])
    np.testing.assert_allclose(rgb_to_hsv(image), rgb_to_hsv(image / 255))
    assert rgb_to_lab(np.zeros((0, 3))).shape == (0, 3)
    gray = np.array([[0, 255]], np.uint8)
    np.testing.assert_array_equal(gray_to_rgb(gray), [[[0, 0, 0], [1, 1, 1]]])
    for function in (rgb_to_gray, rgb_to_hsv, rgb_to_lab, lab_to_rgb, ycbcr_to_rgb):
        with pytest.raises(ValueError, match="3 channels"):
            function(np.zeros((4, 4)))


@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.uint32])
def test_other_integer_types_are_refused(dtype):
    for function in (rgb_to_gray, rgb_to_hsv, rgb_to_lab):
        with pytest.raises(ValueError, match="uint8 or uint16"):
            function(np.full((2, 3), 200, dtype))
