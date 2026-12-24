"""Grey-scale morphology: minimum and maximum filters and what is built on them.

A ``footprint`` is the set of neighbours: a 2-D boolean array with its origin at
``shape // 2``, or an integer for a filled square of that side. Pixels outside
the image are ignored. Each result has the type of the input (integer, float or
boolean), and the values keep their scale.
"""
import numpy as np


def _image(image):
    image = np.asarray(image)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("morphology needs a non-empty 2-D image")
    if image.dtype.kind == "f" and np.isnan(image).any():
        raise ValueError("the image contains NaN")
    return image


def _lowest_and_highest(dtype):
    if dtype.kind == "f":
        return -np.inf, np.inf
    if dtype.kind == "b":
        return False, True
    return np.iinfo(dtype).min, np.iinfo(dtype).max


def running_minimum(x, window, axis=-1):
    """Minimum of each window of ``window`` samples, centred, along ``axis``.

    van Herk (1992), "A fast algorithm for local minimum and maximum filters on
    rectangular and octagonal kernels", and Gil and Werman (1993). The cost for
    each sample does not depend on the window. The window of sample ``i`` is
    ``i - window // 2`` to ``i - window // 2 + window - 1``, cut off at the ends.
    """
    x = np.moveaxis(np.asarray(x), axis, -1)
    if window < 1:
        raise ValueError(f"window must be at least 1; got {window}")
    return np.moveaxis(_van_herk(x, window, np.minimum), -1, axis)


def _van_herk(x, window, ufunc):
    lowest, highest = _lowest_and_highest(x.dtype)
    fill = highest if ufunc is np.minimum else lowest
    n = x.shape[-1]
    before = window // 2
    length = -(-(n + window - 1) // window) * window
    padded = np.full(x.shape[:-1] + (length,), fill, x.dtype)
    padded[..., before:before + n] = x
    blocks = padded.reshape(x.shape[:-1] + (-1, window))
    # a window covers the tail of one block and the head of the next one
    prefix = ufunc.accumulate(blocks, axis=-1).reshape(padded.shape)
    suffix = ufunc.accumulate(blocks[..., ::-1], axis=-1)[..., ::-1].reshape(padded.shape)
    return ufunc(suffix[..., :n], prefix[..., window - 1:window - 1 + n])


def _filter(image, footprint, ufunc, reflect):
    image = _image(image)
    if np.isscalar(footprint):
        if not isinstance(footprint, (int, np.integer)) or footprint < 1:
            raise ValueError(f"an integer footprint must be at least 1; got {footprint}")
        for axis in (0, 1):
            x = np.moveaxis(image, axis, -1)
            # the reflected window of an even size starts one sample later
            if reflect and footprint % 2 == 0:
                x = _van_herk(x[..., ::-1], footprint, ufunc)[..., ::-1]
            else:
                x = _van_herk(x, footprint, ufunc)
            image = np.moveaxis(x, -1, axis)
        return image
    footprint = np.asarray(footprint, bool)
    if footprint.ndim != 2 or not footprint.any():
        raise ValueError("footprint must be an integer side or a 2-D array with a True")
    offsets = np.argwhere(footprint) - np.array(footprint.shape) // 2
    if reflect:
        offsets = -offsets
    lowest, highest = _lowest_and_highest(image.dtype)
    fill = highest if ufunc is np.minimum else lowest
    reach = np.abs(offsets).max(axis=0)
    padded = np.pad(image, [(r, r) for r in reach], constant_values=fill)
    out = np.full_like(image, fill)
    for y, x in offsets + reach:
        ufunc(out, padded[y:y + image.shape[0], x:x + image.shape[1]], out=out)
    return out


def grey_erosion(image, footprint=3):
    """The minimum of the neighbours: bright details shrink.

    Pixels outside the image are ignored; ``erosion`` of masks counts them as
    background.

    Nakagawa and Rosenfeld (1978), "A note on the use of local min and max
    operations in digital picture processing"; Sternberg (1986), "Grayscale
    morphology".
    """
    return _filter(image, footprint, np.minimum, reflect=False)


def grey_dilation(image, footprint=3):
    """The maximum over the reflected footprint: bright details grow.

    Nakagawa and Rosenfeld (1978), "A note on the use of local min and max
    operations in digital picture processing"; Sternberg (1986), "Grayscale
    morphology".
    """
    return _filter(image, footprint, np.maximum, reflect=True)


def grey_opening(image, footprint=3):
    """Erosion then dilation: removes bright details smaller than the footprint.

    Matheron (1975), "Random sets and integral geometry"; Serra (1982), "Image analysis and mathematical morphology".
    """
    return grey_dilation(grey_erosion(image, footprint), footprint)


def grey_closing(image, footprint=3):
    """Dilation then erosion: fills dark details smaller than the footprint.

    Matheron (1975), "Random sets and integral geometry"; Serra (1982), "Image analysis and mathematical morphology".
    """
    return grey_erosion(grey_dilation(image, footprint), footprint)


def white_tophat(image, footprint=3):
    """The image minus its opening: small bright details on any background.

    Meyer (1979), "Iterative image transformations for an automatic screening of
    cervical smears". For a boolean image this is the set difference.
    """
    image = _image(image)
    opened = grey_opening(image, footprint)
    return image ^ opened if image.dtype == bool else image - opened


def black_tophat(image, footprint=3):
    """The closing minus the image: small dark details on any background.

    Meyer (1979), "Iterative image transformations for an automatic screening of
    cervical smears". For a boolean image this is the set difference.
    """
    image = _image(image)
    closed = grey_closing(image, footprint)
    return closed ^ image if image.dtype == bool else closed - image


def hit_or_miss(binary, hit, miss=None):
    """Pixels where ``hit`` fits the foreground and ``miss`` fits the background.

    Serra (1982), "Image analysis and mathematical morphology". Use it to find
    an exact local pattern, such as an isolated pixel or a corner. ``miss``
    defaults to the complement of ``hit``. Both hold only 0 and 1 (or booleans),
    not the -1 of an OpenCV kernel: a pixel in neither array is not checked.
    Pixels outside the image are background.
    """
    binary = _image(binary).astype(bool)
    hit = np.asarray(hit)
    miss = hit == 0 if miss is None else np.asarray(miss)
    if not (np.isin(hit, (0, 1)).all() and np.isin(miss, (0, 1)).all()):
        raise ValueError("hit and miss hold only 0 and 1")
    hit, miss = hit.astype(bool), miss.astype(bool)
    if (hit.shape == miss.shape) and (hit & miss).any():
        raise ValueError("hit and miss must not share a pixel")
    pad = max(*hit.shape, *miss.shape)
    padded = np.pad(binary, pad)
    out = np.ones(padded.shape, bool)
    if hit.any():
        out &= grey_erosion(padded, hit)
    if miss.any():
        out &= grey_erosion(~padded, miss)
    return out[pad:-pad, pad:-pad]


def _neighbour_offsets(connectivity):
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8; got {connectivity}")
    return [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)
            if (y or x) and (connectivity == 8 or not (y and x))]


def reconstruction(marker, mask, method="dilation", connectivity=8):
    """Spread ``marker`` under (or over) ``mask`` until nothing changes.

    Vincent (1993), "Morphological grayscale reconstruction in image analysis:
    applications and efficient algorithms" (first at CVPR 1992).
    By dilation, ``marker <= mask`` and each step is a dilation cut off at the
    mask; it keeps the parts of the mask that the marker reaches. By erosion,
    ``marker >= mask``. Only the pixels that changed are processed again, a
    wave at a time, instead of the queue of single pixels of the paper. The
    result has the common type of ``marker`` and ``mask``.
    """
    marker, mask = _image(marker), _image(mask)
    if marker.shape != mask.shape:
        raise ValueError("marker and mask must have the same shape")
    dtype = np.result_type(marker, mask)
    marker, mask = marker.astype(dtype), mask.astype(dtype)
    if method == "dilation":
        ufunc, limit = np.maximum, np.minimum
    elif method == "erosion":
        ufunc, limit = np.minimum, np.maximum
    else:
        raise ValueError(f"method must be 'dilation' or 'erosion'; got {method!r}")
    if not np.array_equal(limit(marker, mask), marker):
        side = "above" if method == "dilation" else "below"
        raise ValueError(f"marker must not be {side} the mask for {method}")
    lowest, highest = _lowest_and_highest(marker.dtype)
    fill = lowest if method == "dilation" else highest
    out = np.pad(marker, 1, constant_values=fill)
    bound = np.pad(mask, 1, constant_values=fill).ravel()
    values = out.ravel()
    width = out.shape[1]
    steps = np.array([y * width + x for y, x in _neighbour_offsets(connectivity)])
    changed = np.arange(values.size).reshape(out.shape)[1:-1, 1:-1].ravel()
    while changed.size:
        source = np.repeat(changed, len(steps))
        target = source + np.tile(steps, len(changed))
        offered = limit(values[source], bound[target])
        better = ufunc(values[target], offered) != values[target]
        target = target[better]
        ufunc.at(values, target, offered[better])
        changed = np.unique(target)
    return out[1:-1, 1:-1]


def area_opening(image, area, connectivity=8):
    """Lower each bright part until it covers at least ``area`` pixels.

    Vincent (1993), "Grayscale area openings and closings, their efficient
    implementation and applications". It removes bright specks
    without a change to the shape of anything larger. The implementation is the
    union-find of Meijster and Wilkinson (2002), one Python step for each pixel.
    The area closing is ``-area_opening(-image, area)`` for signed types.
    """
    image = _image(image)
    offsets = _neighbour_offsets(connectivity)
    height, width = image.shape
    stride = width + 2
    steps = [y * stride + x for y, x in offsets]
    values = np.pad(image, 1).ravel().tolist()
    inside = np.pad(np.arange(image.size).reshape(image.shape), 1, constant_values=-1).ravel()
    order = np.flatnonzero(inside >= 0)
    order = order[np.argsort(image.ravel(), kind="stable")[::-1]].tolist()
    parent = [-1] * len(values)        # -1: not yet reached
    size = [0] * len(values)

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for p in order:
        parent[p], size[p] = p, 1
        for step in steps:
            q = p + step
            if parent[q] < 0:
                continue
            root = find(q)
            if root == p:
                continue
            # a part that is large enough, at a higher level, stays closed
            if size[root] < area:
                size[p] += size[root]
                parent[root] = p
            else:
                size[p] = max(size[p], area)
    for p in reversed(order):
        if parent[p] != p:
            values[p] = values[parent[p]]
    out = np.array(values, image.dtype).reshape(height + 2, stride)[1:-1, 1:-1]
    return out
