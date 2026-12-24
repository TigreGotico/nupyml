"""Thresholds that split an image into dark and bright pixels.

Each function returns a threshold ``t`` in the units of the image; the bright
class is ``image > t``. A global method returns one number (``multi_otsu``
returns several). A local method returns one threshold for each pixel.

Integer images keep their integer levels as histogram bins when they span fewer
than ``n_bins`` levels. Other images use ``n_bins`` equal bins, and ``t`` is the
top of a bin, so each pixel lies on the side on which its bin was counted. A constant image gives its own value from each global method.
"""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from .color import _in_unit_range, _wrong_integers
from .shape import integral_image


def _check(image):
    image = np.asarray(image)
    if image.size == 0:
        raise ValueError("the image is empty")
    if image.dtype.kind == "f" and not np.isfinite(image).all():
        raise ValueError("the image contains NaN or infinity")
    return image


def _histogram(image, n_bins):
    """Counts and level of each bin; the first and last bin are never empty."""
    image = _check(image).ravel()
    lo, hi = image.min(), image.max()
    if lo == hi:
        return np.array([image.size]), np.array([float(lo)])
    if image.dtype.kind in "iu" and int(hi) - int(lo) < n_bins:
        counts = np.bincount(image.astype(np.int64) - int(lo))
        return counts, np.arange(int(lo), int(hi) + 1, dtype=float)
    if float(hi) - float(lo) <= n_bins * np.spacing(max(abs(float(lo)), abs(float(hi)))):
        # too narrow for equal bins: one bin for each value
        levels, counts = np.unique(image.astype(float), return_counts=True)
        return counts, levels
    counts, edges = np.histogram(image.astype(float), n_bins,
                                 range=(float(lo), float(hi)))
    return counts, np.nextafter(edges[1:], -np.inf)      # the top of each bin


def otsu_threshold(image, n_bins=256):
    """The threshold with the largest variance between the two classes.

    Otsu (1979), "A threshold selection method from gray-level histograms". Use
    it when the histogram has two modes of similar spread.
    """
    counts, levels = _histogram(image, n_bins)
    if len(levels) == 1:
        return levels[0]
    n0 = np.cumsum(counts)[:-1]
    n1 = counts.sum() - n0
    moment = np.cumsum(counts * (levels - levels[0]))
    between = (moment[-1] * n0 - moment[:-1] * counts.sum()) ** 2 / (n0 * n1)
    return levels[np.argmax(between)]


def multi_otsu_thresholds(image, n_classes=3, n_bins=256):
    """``n_classes - 1`` thresholds with the largest between-class variance.

    Otsu (1979), "A threshold selection method from gray-level histograms". The
    exact optimum comes from dynamic programming over the bins, not from a
    search of all combinations. ``np.digitize(image, t, right=True)`` gives the
    class of each pixel. Time and memory grow with ``n_bins`` squared.
    """
    counts, levels = _histogram(image, n_bins)
    occupied = np.count_nonzero(counts)
    if not 2 <= n_classes <= occupied:
        raise ValueError(f"n_classes must be from 2 to {occupied}, the number "
                         f"of occupied levels; got {n_classes}")
    centred = levels - (counts * levels).sum() / counts.sum()
    n = np.concatenate([[0], np.cumsum(counts)])
    m = np.concatenate([[0], np.cumsum(counts * centred)])
    size = n[None, 1:] - n[:-1, None]                  # bins i..j
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(size > 0, (m[None, 1:] - m[:-1, None]) ** 2 / size,
                         -np.inf)
    best, starts = score[0], []
    for _ in range(n_classes - 1):
        total = best[:-1, None] + score[1:]            # last class starts at i + 1
        starts.append(np.argmax(total, axis=0))
        best = total.max(axis=0)
    end, cuts = len(levels) - 1, []
    for start in reversed(starts):
        end = start[end]
        cuts.append(levels[end])
    return np.array(cuts[::-1])


def triangle_threshold(image, n_bins=256):
    """The level farthest below the line from the histogram peak to its long tail.

    Zack, Rogers and Latt (1977), "Automatic measurement of sister chromatid
    exchange frequency". Use it when one large mode has a small tail, such as a
    few bright spots on a dark background. The line ends at height zero on the
    last occupied bin of the longer side. No offset is added to the level;
    some implementations add one or move by a bin. An image with two levels
    gives the lower one, so the split is between them; scikit-image can give
    the upper one, which leaves no bright pixel.
    """
    counts, levels = _histogram(image, n_bins)
    if len(levels) <= 2:                   # two levels: the split is between them
        return levels[0]
    peak = np.argmax(counts)
    flip = peak < len(counts) - 1 - peak               # the long tail goes left
    if flip:
        counts = counts[::-1]
        peak = len(counts) - 1 - peak
    x = np.arange(peak)
    best = np.argmax(counts[peak] * x - peak * counts[:peak])
    return levels[len(counts) - 1 - best] if flip else levels[best]


def intermeans_threshold(image, max_iter=1000):
    """The threshold that lies midway between the means of its two classes.

    Ridler and Calvard (1978), "Picture thresholding using an iterative
    selection method". The iteration starts at the image mean (the paper starts
    from the image corners) and works on the pixels, not on a histogram.
    """
    x = _check(image).astype(float).ravel()
    if x.min() == x.max():
        return x[0]
    # rounding of a mean must not leave a class without pixels
    lowest, highest = x.min(), np.nextafter(x.max(), -np.inf)
    t = np.clip(x.mean(), lowest, highest)
    for _ in range(max_iter):
        bright = x > t
        middle = (x[bright].mean() + x[~bright].mean()) / 2
        previous, t = t, np.clip(middle, lowest, highest)
        if t == previous:
            break
    return t


def max_entropy_threshold(image, n_bins=256):
    """The threshold with the largest sum of the entropies of the two classes.

    Kapur, Sahoo and Wong (1985), "A new method for gray-level picture
    thresholding using the entropy of the histogram".
    """
    counts, levels = _histogram(image, n_bins)
    if len(levels) == 1:
        return levels[0]
    clog = np.cumsum(counts * np.log(np.maximum(counts, 1)))
    n0 = np.cumsum(counts)[:-1]
    n1 = counts.sum() - n0
    entropy = (np.log(n0) - clog[:-1] / n0
               + np.log(n1) - (clog[-1] - clog[:-1]) / n1)
    return levels[np.argmax(entropy)]


def minimum_error_threshold(image, n_bins=256):
    """The threshold that best fits one normal distribution to each class.

    Kittler and Illingworth (1986), "Minimum error thresholding". Use it when
    the two modes differ much in size or spread. A split that leaves a class on
    a single level is not considered; an image with no other split raises
    ``ValueError``.
    """
    counts, levels = _histogram(image, n_bins)
    if len(levels) == 1:
        return levels[0]
    x = levels - levels[0]
    n, total = counts.sum(), np.cumsum(counts)[:-1]
    s1, s2 = np.cumsum(counts * x), np.cumsum(counts * x ** 2)
    n_levels = np.cumsum(counts > 0)
    valid = (n_levels[:-1] > 1) & (n_levels[-1] - n_levels[:-1] > 1)
    if not valid.any():
        raise ValueError("no split leaves two levels in each class")
    n0, n1 = total[valid], n - total[valid]
    m0, q0 = s1[:-1][valid], s2[:-1][valid]
    var0 = q0 / n0 - (m0 / n0) ** 2
    var1 = (s2[-1] - q0) / n1 - ((s1[-1] - m0) / n1) ** 2
    p0, p1 = n0 / n, n1 / n
    cost = (p0 * np.log(var0) + p1 * np.log(var1)
            - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))
    return levels[:-1][valid][np.argmin(cost)]


def yen_threshold(image, n_bins=256):
    """The threshold with the largest entropic correlation of the two classes.

    Yen, Chang and Chang (1995), "A new criterion for automatic multilevel
    thresholding".
    """
    counts, levels = _histogram(image, n_bins)
    if len(levels) == 1:
        return levels[0]
    p = counts / counts.sum()
    below = np.cumsum(p)[:-1]
    square_below = np.cumsum(p ** 2)[:-1]
    square_above = np.cumsum(p[::-1] ** 2)[::-1][1:]
    gain = (2 * np.log(below * (1 - below))
            - np.log(square_below * square_above))
    return levels[np.argmax(gain)]


def _full_range(image):
    """The largest level: the type maximum of uint8 and uint16, else 1."""
    if image.dtype in (np.uint8, np.uint16):
        return float(np.iinfo(image.dtype).max)
    if image.dtype.kind in "iu":
        raise _wrong_integers(image.dtype)
    if not _in_unit_range(image):
        raise ValueError("a float image must lie in [0, 1]")
    return 1.0


def _local(image, window):
    image = _check(image)
    if image.ndim != 2:
        raise ValueError("a local threshold needs a 2-D image")
    if not window >= 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd number; got {window}")
    return image


def _mean_std(x, window):
    """Mean and deviation in a square window; the border is mirrored."""
    offset = x.mean()
    mean = uniform_filter(x - offset, window, mode="mirror")
    square = uniform_filter((x - offset) ** 2, window, mode="mirror")
    return mean + offset, np.sqrt(np.maximum(square - mean ** 2, 0))


def niblack_threshold(image, window=15, k=-0.2):
    """``mean + k * deviation`` in a window around each pixel.

    Niblack (1986), "An introduction to digital image processing". Use a
    negative ``k`` for dark marks on a bright page. Where the window holds only
    paper it marks the noise, and on flat paper (deviation 0, such as saturated
    white) the threshold is the level itself, so ``image > t`` calls the paper
    dark; ``sauvola_threshold`` corrects both.
    """
    if not np.isfinite(k).all():
        raise ValueError(f"k must be a finite number, got {k!r}")
    image = _local(image, window)
    mean, std = _mean_std(image.astype(float), window)
    return mean + k * std


def sauvola_threshold(image, window=15, k=0.5, r=None):
    """``mean * (1 + k * (deviation / r - 1))`` in a window around each pixel.

    Sauvola and Pietikainen (2000), "Adaptive document image binarization"
    (first published with Seppanen and Haapakoski, 1997). Use
    it for text on stained or unevenly lit pages. ``r`` is the largest expected
    deviation: by default half of the type range (128 for 8 bits, 0.5 for
    floats in [0, 1]).
    """
    if not np.isfinite(k).all():
        raise ValueError(f"k must be a finite number, got {k!r}")
    if r is not None and not np.all(r > 0):
        raise ValueError(f"r must be above 0, got {r!r}")
    image = _local(image, window)
    if r is None:
        full = _full_range(image)
        r = np.ceil(full / 2) if full > 1 else 0.5
    mean, std = _mean_std(image.astype(float), window)
    return mean * (1 + k * (std / r - 1))


def wolf_jolion_threshold(image, window=15, k=0.5):
    """Sauvola's rule, normalised by the darkest level and the largest deviation.

    Wolf, Jolion and Chassaing (2002), "Text localization, enhancement and
    binarization in multimedia documents"; also Wolf and Jolion (2004). ``R`` is
    the largest window deviation and ``M`` the darkest level of the image. Use
    it for text of low contrast, as in video frames.
    """
    if not np.isfinite(k).all():
        raise ValueError(f"k must be a finite number, got {k!r}")
    image = _local(image, window)
    x = image.astype(float)
    mean, std = _mean_std(x, window)
    largest = std.max()
    ratio = std / largest if largest > 0 else std
    return mean - k * (1 - ratio) * (mean - x.min())


def bernsen_threshold(image, window=31, contrast_min=None):
    """The midpoint of the lowest and highest level in a window around each pixel.

    Bernsen (1986), "Dynamic thresholding of grey-level images". A window whose
    contrast is below ``contrast_min`` (default 15/255 of the type range) holds
    one class only: bright when its midpoint is in the upper half of the type
    range (threshold ``-inf``), else dark (``+inf``).
    """
    image = _local(image, window)
    full = _full_range(image)
    if contrast_min is None:
        contrast_min = 15 / 255 * full
    x = image.astype(float)
    low = minimum_filter(x, window, mode="mirror")
    high = maximum_filter(x, window, mode="mirror")
    mid = (low + high) / 2
    flat = np.where(mid >= full / 2, -np.inf, np.inf)
    return np.where(high - low < contrast_min, flat, mid)


def bradley_threshold(image, window=None, t=0.15):
    """The window mean lowered by the fraction ``t``, from an integral image.

    Bradley and Roth (2007), "Adaptive thresholding using the integral image".
    Use it on camera frames with uneven light: its cost does not depend on the
    window. ``window`` defaults to about an eighth of the width. At the border
    the window is cut off and the mean uses the true pixel count.
    """
    if window is None:
        window = 2 * (np.shape(image)[-1] // 16) + 1
    image = _local(image, window)
    table = np.pad(integral_image(image), ((1, 0), (1, 0)))
    edges = []
    for size in image.shape:
        index = np.arange(size)
        edges.append((np.maximum(index - window // 2, 0),
                      np.minimum(index + window // 2 + 1, size)))
    (top, bottom), (left, right) = edges
    total = (table[np.ix_(bottom, right)] - table[np.ix_(top, right)]
             - table[np.ix_(bottom, left)] + table[np.ix_(top, left)])
    count = np.outer(bottom - top, right - left)
    return total / count * (1 - t)
