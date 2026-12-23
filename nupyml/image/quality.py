"""Scores of image quality: sharpness of one image, and likeness to a reference.

The images are 2-D gray; use ``rgb_to_gray`` first. ``uint8`` and ``uint16``
images are divided by the largest value of their type; float images must lie in
[0, 1]. Other input, NaN included, raises ``ValueError``.
"""
import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter, laplace, sobel, uniform_filter

from .color import _unit


def _gray_image(image, smallest=1):
    x = _unit(image, bounded=True)
    if x.ndim != 2 or min(x.shape) < smallest:
        raise ValueError(f"a 2-D image of at least {smallest} x {smallest} is needed; "
                         f"got shape {x.shape}")
    return x


def _pair(reference, image, smallest=1):
    a, b = _gray_image(reference, smallest), _gray_image(image, smallest)
    if a.shape != b.shape:
        raise ValueError("the two images must have the same shape")
    return a, b


def variance_of_laplacian(image):
    """Focus measure: the variance of the four-neighbour Laplacian.

    Pech-Pacheco, Cristobal, Chamorro-Martinez and Fernandez-Valdivia (2000),
    "Diatom autofocusing in brightfield microscopy: a comparative study". Higher
    is sharper. Compare only views of one scene; noise also raises it.
    """
    return laplace(_gray_image(image), mode="mirror").var()


def tenengrad(image, threshold=0.0):
    """Focus measure: the mean squared Sobel gradient above ``threshold``.

    Tenenbaum (1970), "Accommodation in computer vision", as Krotkov (1988),
    "Focusing", reports it. Higher is sharper. The mean is taken, not the sum,
    so that the size of the image does not count. Squared gradients up to ``threshold`` count as zero, which removes noise.
    """
    x = _gray_image(image)
    square = sobel(x, 0, mode="mirror") ** 2 + sobel(x, 1, mode="mirror") ** 2
    return np.where(square > threshold, square, 0).mean()


def _ssim_parts(a, b, window_sigma):
    """Luminance and contrast-structure maps over the windows inside the image."""
    def local(x):
        return gaussian_filter(x, window_sigma, radius=5)[5:-5, 5:-5]

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mean_a, mean_b = local(a), local(b)
    var_a = local(a * a) - mean_a ** 2
    var_b = local(b * b) - mean_b ** 2
    covariance = local(a * b) - mean_a * mean_b
    luminance = (2 * mean_a * mean_b + c1) / (mean_a ** 2 + mean_b ** 2 + c1)
    structure = (2 * covariance + c2) / (var_a + var_b + c2)
    return luminance, structure


def structural_similarity(reference, image):
    """Mean SSIM: likeness of luminance, contrast and structure in local windows.

    Wang, Bovik, Sheikh and Simoncelli (2004), "Image quality assessment: from
    error visibility to structural similarity". 1 means equal. The windows are
    11 x 11 Gaussian with deviation 1.5 and lie inside the image, so both sides
    must be at least 11. The loss ``nn.SSIMLoss`` takes its statistics in
    another way, so ``1 - loss`` need not equal this score.
    """
    luminance, structure = _ssim_parts(*_pair(reference, image, 11), 1.5)
    return (luminance * structure).mean()


def multiscale_structural_similarity(reference, image,
                                     weights=(0.0448, 0.2856, 0.3001, 0.2363, 0.1333)):
    """SSIM over a pyramid of scales, which depends less on the viewing distance.

    Wang, Simoncelli and Bovik (2003), "Multiscale structural similarity for
    image quality assessment". Each scale halves the one before (2 x 2 mean).
    The contrast-structure means of all scales and the luminance of the last one
    are multiplied with the ``weights`` as powers; a negative mean counts as 0.
    With five scales both sides must be at least 176. The paper does not fix the
    low-pass filter of the halving, and an odd last row or column is left out.
    """
    scales = len(weights)
    a, b = _pair(reference, image, 11 * 2 ** (scales - 1))
    score = 1.0
    for level, weight in enumerate(weights):
        luminance, structure = _ssim_parts(a, b, 1.5)
        value = structure.mean() if level < scales - 1 else (luminance * structure).mean()
        score *= max(value, 0) ** weight
        if level < scales - 1:
            a, b = (_halve(x) for x in (a, b))
    return score


def _halve(x):
    height, width = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2
    return x[:height, :width].reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))


def universal_quality_index(reference, image, window=8):
    """Correlation, mean and contrast likeness in sliding windows, averaged.

    Wang and Bovik (2002), "A universal image quality index". 1 means equal. It
    is SSIM without the stabilising constants, so it is unstable where both
    windows are nearly flat or nearly black. A window with no variance in either
    image is scored by its means alone, and one that is zero in both as 1; these
    two cases are a choice of this library.
    """
    a, b = _pair(reference, image, window)

    def local(x):
        start = window // 2
        return uniform_filter(x, window)[start:x.shape[0] - window + start + 1,
                                         start:x.shape[1] - window + start + 1]

    mean_a, mean_b = local(a), local(b)
    var_a = np.maximum(local(a * a) - mean_a ** 2, 0)
    var_b = np.maximum(local(b * b) - mean_b ** 2, 0)
    covariance = local(a * b) - mean_a * mean_b
    spread, level = var_a + var_b, mean_a ** 2 + mean_b ** 2
    # below this a variance is the rounding error of the running sums
    flat, black = spread < 1e-10, level < 1e-10
    structure = np.where(flat, 1, 2 * covariance / np.where(flat, 1, spread))
    means = np.where(black, 1, 2 * mean_a * mean_b / np.where(black, 1, level))
    return (structure * means).mean()


def gradient_magnitude_similarity(reference, image, pooling="deviation"):
    """Likeness of the edge strength of two images, pixel by pixel.

    Xue, Zhang, Mou and Bovik (2014), "Gradient magnitude similarity deviation:
    a highly efficient perceptual image quality index". Both images are averaged
    and halved, and compared by their Prewitt gradients. ``pooling="deviation"``
    is the GMSD of the paper, the deviation of the similarity map: 0 means
    equal and higher is worse. ``pooling="mean"`` is the mean of the map, where
    1 means equal. It is cheap and follows human judgement well. The paper does
    not state the border; here the outside is zero.
    """
    if pooling not in ("deviation", "mean"):
        raise ValueError(f"pooling must be 'deviation' or 'mean'; got {pooling!r}")

    def magnitude(x):
        x = np.pad(x, ((0, 1), (0, 1)))
        x = ((x[1:, 1:] + x[1:, :-1] + x[:-1, 1:] + x[:-1, :-1]) / 4)[::2, ::2]
        gradients = []
        for axis in (0, 1):
            d = correlate1d(x, [-1, 0, 1], axis, mode="constant")
            gradients.append(correlate1d(d, [1 / 3] * 3, 1 - axis, mode="constant"))
        return np.hypot(*gradients)

    a, b = (magnitude(x) for x in _pair(reference, image, 2))
    c = 170 / 255 ** 2
    similarity = (2 * a * b + c) / (a ** 2 + b ** 2 + c)
    return similarity.std() if pooling == "deviation" else similarity.mean()
