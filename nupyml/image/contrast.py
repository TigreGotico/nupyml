"""Contrast: histogram equalisation, CLAHE and gamma correction.

Each function takes a ``uint8`` or ``uint16`` image, or a float image in [0, 1],
and returns the same type.
"""
import numpy as np

from .color import _in_unit_range


def _levels(image, n_bins):
    """Integer bin of each pixel, the number of bins and the largest level."""
    image = np.asarray(image)
    if image.size == 0:
        raise ValueError("the image is empty")
    if image.dtype in (np.uint8, np.uint16):
        top = int(np.iinfo(image.dtype).max)
        n_bins = n_bins or top + 1
        return (image.astype(np.int64) * n_bins) // (top + 1), n_bins, top
    if image.dtype.kind != "f" or not _in_unit_range(image):
        raise ValueError("the image must be uint8, uint16 or floats in [0, 1]")
    n_bins = n_bins or 256
    image = np.clip(image, 0, 1)
    return np.minimum((image * n_bins).astype(np.int64), n_bins - 1), n_bins, 1.0


def _as_type(values, dtype):
    """Levels in [0, top] back in the type of the image."""
    return (np.rint(values) if dtype.kind == "u" else values).astype(dtype)


def equalize_histogram(image, n_bins=None):
    """Remap the levels so that they spread evenly over the whole range.

    Hall (1974), "Almost uniform distributions for computer image enhancement";
    Hummel (1977), "Image enhancement by histogram transformation". Level ``v``
    becomes ``(cdf(v) - cdf_min) / (1 - cdf_min)`` of the range, as in OpenCV.
    Use it for a dim or flat image; where a large area is one level it also
    raises the noise, which ``clahe`` limits. ``n_bins`` defaults to one bin for
    each integer level, or 256 for floats.
    """
    index, n_bins, top = _levels(image, n_bins)
    cdf = np.cumsum(np.bincount(index.ravel(), minlength=n_bins))
    first = cdf[index.min()]
    if first == index.size:
        return np.array(image)
    table = np.clip(cdf - first, 0, None) / (index.size - first) * top
    return _as_type(table[index], np.asarray(image).dtype)


def _clip_histograms(counts, limit):
    """Cut every bin at ``limit`` and share the excess among the bins below it."""
    n_bins = counts.shape[-1]
    clipped = np.minimum(counts, limit)
    excess = counts.sum(axis=-1) - clipped.sum(axis=-1)
    # with the k smallest bins not yet full, each gets the same share
    order = np.argsort(clipped, axis=-1)
    ascending = np.take_along_axis(clipped, order, axis=-1)
    room = limit - ascending
    # what it takes to raise all bins by the room of bin j (the fuller ones fill first)
    k = np.arange(n_bins)
    above = np.cumsum(room[..., ::-1], axis=-1)[..., ::-1]
    needed = above + room * k
    short = np.count_nonzero(needed >= excess[..., None], axis=-1)
    short = np.maximum(short, 1)
    filled = np.where(short < n_bins,
                      np.take_along_axis(above, np.minimum(short, n_bins - 1)[..., None],
                                         axis=-1)[..., 0], 0)
    share = (excess - filled) / short
    return np.minimum(clipped + share[..., None], limit)


def clahe(image, clip_limit=2.0, tiles=(8, 8), n_bins=None):
    """Equalisation in tiles, with a limit on how much the contrast may grow.

    Pizer et al. (1987), "Adaptive histogram equalization and its variations";
    Zuiderveld (1994), "Contrast limited adaptive histogram equalization". Each
    tile gets its own mapping from its histogram, whose bins are cut at
    ``clip_limit`` times the mean bin (as in OpenCV; at least 1) and the excess
    shared among the other bins. A pixel blends the mappings of the four nearest
    tile centres. Use it to see into a dark room. ``tiles`` is (rows, columns);
    the image is mirrored at the right and bottom to a whole number of tiles.
    ``n_bins`` defaults to 256.

    The excess is shared as in the code of Zuiderveld: equal shares, and no bin
    passes the limit. Results differ from OpenCV for that reason: it gives a
    share to the full bins too, which then pass the limit (some tens of 8-bit
    levels at ``clip_limit=2``). Pixel centres are at ``(x + 0.5) / tile``; Zuiderveld's
    code and OpenCV place a pixel half a pixel to the left and above.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("clahe needs a 2-D image")
    if not 1 <= clip_limit < np.inf:
        raise ValueError(f"clip_limit must be at least 1 and finite; got {clip_limit}")
    index, n_bins, top = _levels(image, n_bins or 256)
    rows, cols = tiles
    if rows < 1 or cols < 1:
        raise ValueError(f"tiles must be at least (1, 1); got {tiles}")
    height, width = -(-image.shape[0] // rows), -(-image.shape[1] // cols)
    padded = np.pad(index, ((0, rows * height - image.shape[0]),
                            (0, cols * width - image.shape[1])), mode="symmetric")
    tile = (np.arange(rows * height) // height)[:, None] * cols + np.arange(cols * width) // width
    counts = np.bincount((tile * n_bins + padded).ravel(),
                         minlength=rows * cols * n_bins).reshape(rows, cols, n_bins)
    area = height * width
    counts = _clip_histograms(counts.astype(float), clip_limit * area / n_bins)
    table = np.cumsum(counts, axis=-1) * (top / area)

    def neighbours(size, tile_size, n_tiles):
        position = np.clip((np.arange(size) + 0.5) / tile_size - 0.5, 0, n_tiles - 1)
        low = position.astype(int)
        return low, np.minimum(low + 1, n_tiles - 1), position - low

    y0, y1, fy = neighbours(image.shape[0], height, rows)
    x0, x1, fx = neighbours(image.shape[1], width, cols)
    fy = fy[:, None]
    upper = (1 - fx) * table[y0[:, None], x0, index] + fx * table[y0[:, None], x1, index]
    lower = (1 - fx) * table[y1[:, None], x0, index] + fx * table[y1[:, None], x1, index]
    return _as_type((1 - fy) * upper + fy * lower, image.dtype)


def gamma_correction(image, gamma, gain=1.0):
    """``gain * image ** gamma`` on the range of the image, clipped to it.

    Oliver (1950), "Tone rendition in television"; Poynton (1998),
    "Rehabilitation of gamma". ``gamma`` below 1 brightens
    the dark parts and above 1 darkens them.
    """
    if not gamma >= 0:
        raise ValueError(f"gamma must not be negative; got {gamma}")
    if not np.isfinite(gain).all():       # one value, or one for each channel
        raise ValueError(f"gain must be a finite number, got {gain!r}")
    image = np.asarray(image)
    _, _, top = _levels(image, None)
    level = np.clip(image / top, 0, 1)       # a negative base would give NaN
    return _as_type(np.clip(gain * level ** gamma, 0, 1) * top, image.dtype)
