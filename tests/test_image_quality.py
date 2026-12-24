"""Quality scores: stored values of OpenCV and scikit-image, closed forms, loops.

opencv-python-headless 5.1.0: ``Laplacian(x, CV_64F).var()`` and the mean of
``Sobel(x, CV_64F, 1, 0)**2 + Sobel(x, CV_64F, 0, 1)**2``. scikit-image 0.26.0:
``structural_similarity(a, b, data_range=1, gaussian_weights=True, sigma=1.5,
use_sample_covariance=False)``.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import convolve2d

from nupyml.image import (
    gradient_magnitude_similarity, multiscale_structural_similarity,
    structural_similarity, tenengrad, universal_quality_index,
    variance_of_laplacian)

LAPLACIAN = 1.7954078198587873
TENENGRAD = 1.8462823105147053
SSIM = 0.8836356929077532


def _pair(shape=(40, 52), seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random(shape)
    return a, np.clip(a + rng.normal(0, 0.15, shape), 0, 1)


def test_stored_focus_and_ssim_values():
    a, b = _pair()
    assert variance_of_laplacian(a) == pytest.approx(LAPLACIAN, rel=1e-12)
    assert tenengrad(a) == pytest.approx(TENENGRAD, rel=1e-12)
    assert structural_similarity(a, b) == pytest.approx(SSIM, rel=1e-12)


def test_focus_falls_with_blur():
    a, _ = _pair()
    for measure in (variance_of_laplacian, tenengrad):
        values = [measure(gaussian_filter(a, s)) for s in (0, 0.7, 1.5, 3)]
        assert values == sorted(values, reverse=True)
        assert measure(np.full((5, 5), 0.3)) == 0
    ramp = np.tile(np.arange(8) / 10, (8, 1))
    # the Sobel response of a slope of 0.1 is 8 * 0.1; the two mirrored columns give 0
    assert tenengrad(ramp) == pytest.approx(0.64 * 6 / 8)
    assert tenengrad(ramp, threshold=1.0) == 0


def test_ssim_closed_form_on_constants():
    a, b = np.full((16, 16), 0.2), np.full((16, 16), 0.6)
    luminance = (2 * 0.12 + 1e-4) / (0.04 + 0.36 + 1e-4)
    assert structural_similarity(a, b) == pytest.approx(luminance)
    assert structural_similarity(a, a) == 1
    big = np.full((176, 176), 0.2), np.full((176, 176), 0.6)
    assert multiscale_structural_similarity(*big) == pytest.approx(luminance ** 0.1333)


def test_multiscale_from_its_scales():
    a, b = _pair((64, 72))
    assert multiscale_structural_similarity(a, b, (1.0,)) == structural_similarity(a, b)
    half = [x.reshape(32, 2, 36, 2).mean((1, 3)) for x in (a, b)]
    # contrast-structure of the first scale, by a window loop
    kernel = np.exp(-np.arange(-5, 6) ** 2 / 4.5)
    kernel = np.outer(kernel, kernel) / kernel.sum() ** 2

    def local(x):
        return convolve2d(x, kernel, mode="valid")

    var = [local(x * x) - local(x) ** 2 for x in (a, b)]
    covariance = local(a * b) - local(a) * local(b)
    structure = ((2 * covariance + 9e-4) / (var[0] + var[1] + 9e-4)).mean()
    assert multiscale_structural_similarity(a, b, (0.3, 0.7)) == pytest.approx(
        structure ** 0.3 * structural_similarity(*half) ** 0.7)
    assert multiscale_structural_similarity(a, 1 - a, (0.5, 0.5)) == 0


def test_universal_quality_index_by_loop():
    a, b = _pair((14, 17))
    values = []
    for i in range(14 - 7):
        for j in range(17 - 7):
            x, y = a[i:i + 8, j:j + 8], b[i:i + 8, j:j + 8]
            covariance = ((x - x.mean()) * (y - y.mean())).mean()
            values.append(4 * covariance * x.mean() * y.mean()
                          / ((x.var() + y.var()) * (x.mean() ** 2 + y.mean() ** 2)))
    assert universal_quality_index(a, b) == pytest.approx(np.mean(values))
    assert universal_quality_index(a, a) == pytest.approx(1)
    zero = np.zeros((9, 9))
    assert universal_quality_index(zero, zero) == 1
    assert universal_quality_index(zero + 0.2, zero + 0.6) == pytest.approx(0.6)


def test_gradient_magnitude_similarity_by_the_matlab_steps():
    a, b = _pair((21, 30))
    prewitt = np.array([[1, 0, -1]] * 3) / 3

    def magnitude(x):
        x = convolve2d(x, np.ones((2, 2)) / 4, mode="full")[1:, 1:][::2, ::2]
        return np.hypot(convolve2d(x, prewitt, "same"), convolve2d(x, prewitt.T, "same"))

    u, v = magnitude(a), magnitude(b)
    similarity = (2 * u * v + 170 / 255 ** 2) / (u ** 2 + v ** 2 + 170 / 255 ** 2)
    assert gradient_magnitude_similarity(a, b) == pytest.approx(similarity.std())
    assert gradient_magnitude_similarity(a, b, "mean") == pytest.approx(similarity.mean())
    assert gradient_magnitude_similarity(a, a) == 0
    assert gradient_magnitude_similarity(a, a, "mean") == 1


def test_integer_images_and_errors():
    a, b = (np.round(x * 255).astype(np.uint8) for x in _pair())
    for score in (structural_similarity, universal_quality_index,
                  gradient_magnitude_similarity):
        assert score(a, b) == pytest.approx(score(a / 255, b / 255))
        with pytest.raises(ValueError, match="same shape"):
            score(a, b[1:])
    with pytest.raises(ValueError, match="11 x 11"):
        structural_similarity(a[:10], b[:10])
    with pytest.raises(ValueError, match="176"):
        multiscale_structural_similarity(a, b)
    with pytest.raises(ValueError, match="2-D"):
        variance_of_laplacian(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError, match="pooling"):
        gradient_magnitude_similarity(a, b, "max")


ONE_IMAGE = [variance_of_laplacian, tenengrad]
TWO_IMAGES = [structural_similarity, universal_quality_index,
              gradient_magnitude_similarity, multiscale_structural_similarity]


@pytest.mark.parametrize("score", ONE_IMAGE + TWO_IMAGES)
def test_values_outside_the_range_are_refused(score):
    image = np.random.default_rng(0).integers(0, 256, (180, 180))
    images = (image,) * (1 if score in ONE_IMAGE else 2)
    with pytest.raises(ValueError, match="uint8 or uint16"):
        score(*images)
    for bad in (images[0] / 1.0, images[0] / -255.0):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            score(*(bad,) * len(images))


def test_rounding_of_a_filter_is_allowed():
    z = np.random.default_rng(0).integers(0, 256, (40, 40)) / 255
    z[:16], z[25:] = 1, 0
    blurred = uniform_filter(z, 3)
    assert blurred.min() < 0 or blurred.max() > 1
    assert structural_similarity(z, blurred) == pytest.approx(
        structural_similarity(z, np.clip(blurred, 0, 1)), abs=1e-12)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        structural_similarity(z, z + 1e-5)


@pytest.mark.parametrize("score", [variance_of_laplacian, tenengrad, structural_similarity,
                                   universal_quality_index, gradient_magnitude_similarity,
                                   multiscale_structural_similarity])
def test_nan_is_refused(score):
    image = np.full((192, 192), 0.5)
    bad = image.copy()
    bad[3, 3] = np.nan
    arguments = (bad,) if score in (variance_of_laplacian, tenengrad) else (image, bad)
    with pytest.raises(ValueError, match="NaN"):
        score(*arguments)
