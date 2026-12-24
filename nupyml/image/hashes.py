"""Perceptual hashes: a few bits that stay nearly equal when an image is resized
or its brightness changes.

Each hash is a 1-D boolean array; compare two with ``hamming_distance``. The
image is 2-D gray or (height, width, 3) RGB. The resize is an exact area
average, so the bits are not the same as those of packages that resize with
another filter; hash both sides with the same code.
"""
import numpy as np
from scipy.fft import dct

from .color import _unit, rgb_to_gray


def _area_weights(n, m):
    """The (m, n) matrix that averages ``n`` samples into ``m`` equal parts."""
    edges = np.arange(m + 1) * n / m
    start = np.arange(n)
    overlap = (np.minimum(edges[1:, None], start + 1)
               - np.maximum(edges[:-1, None], start))
    return np.clip(overlap, 0, None) * m / n


def _small_gray(image, height, width):
    image = np.asarray(image)
    gray = rgb_to_gray(image) if image.ndim == 3 else _unit(image)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"a hash needs a non-empty image; got shape {image.shape}")
    if not np.isfinite(gray).all():
        raise ValueError("the image contains NaN or infinity")
    small = (_area_weights(gray.shape[0], height) @ gray
             @ _area_weights(gray.shape[1], width).T)
    # equal areas must compare as equal, not differ by rounding
    return np.round(small, 12)


def average_hash(image, hash_size=8):
    """One bit for each cell of a small copy: brighter than the mean or not.

    Krawetz (2011), "Looks like it". The fastest and the least strict hash.
    """
    small = _small_gray(image, hash_size, hash_size)
    # a cell equal to the mean is not above it, despite the rounding of the mean
    return (small > small.mean() + 1e-12).ravel()


def difference_hash(image, hash_size=8):
    """One bit for each pair of neighbours in a row: brighter to the right or not.

    Krawetz (2013), "Kind of like that", who credits the idea to David Oftedal.
    Use it to recognise a screen, a page or
    a cover that was seen before.
    """
    small = _small_gray(image, hash_size, hash_size + 1)
    return (small[:, 1:] > small[:, :-1]).ravel()


def perceptual_hash(image, hash_size=8, highfreq_factor=4):
    """Low frequencies of the cosine transform: above their median or not.

    Coskun and Sankur (2004), "Robust video hash extraction"; in the form of the
    pHash library that Zauner (2010), "Implementation and benchmarking of
    perceptual image hash functions", describes. The image is first reduced to
    ``hash_size * highfreq_factor``. It withstands blur, noise and a change of
    gamma. Deviations from that form, as in the imagehash package: the block
    keeps the zero-frequency row and column (Zauner takes frequencies 1 to 8),
    there is no 7 x 7 mean filter before the resize, and a coefficient equal to
    the median gives 0, not 1.
    """
    side = hash_size * highfreq_factor
    small = _small_gray(image, side, side)
    low = dct(dct(small, axis=0), axis=1)[:hash_size, :hash_size]
    low = np.where(np.abs(low) < 1e-9, 0, low)       # exact zeros, not rounding
    return (low > np.median(low)).ravel()


def block_mean_hash(image, hash_size=16, size=256):
    """Mean of each block of a normalised copy, above the median of the means or not.

    Yang, Gu and Niu (2006), "Block mean value based image perceptual hashing"
    (their method 1 as Zauner (2010) gives it, without the key that permutes the
    bits; a mean equal to the median gives 0 here and 1 there). The wavelet hash
    with the Haar wavelet gives these same bits when ``size`` and ``hash_size``
    are powers of two, so there is no separate function for it.
    """
    small = _small_gray(_small_gray(image, size, size), hash_size, hash_size)
    return (small > np.median(small)).ravel()


def hamming_distance(hash1, hash2):
    """The number of bits that differ; each element is one bit, not a packed byte.

    ``sequence.hamming`` does the same for two strings.
    """
    hash1, hash2 = np.asarray(hash1), np.asarray(hash2)
    if not (np.isin(hash1, (0, 1)).all() and np.isin(hash2, (0, 1)).all()):
        raise ValueError("a hash holds one bit for each element; unpack bytes first")
    if hash1.shape != hash2.shape:
        raise ValueError("the hashes have different sizes")
    return int(np.count_nonzero(hash1 != hash2))
