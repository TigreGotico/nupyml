"""Colour spaces.

Each function takes an array whose last axis holds the three channels, so one
colour, a row or an image all work. ``uint8`` and ``uint16`` input is divided by
the largest value of its type and boolean input is 0 or 1; other integer types
are refused. Float input is taken as already in [0, 1] and is not checked,
because a colour outside the gamut is valid here. The result is float. RGB
means sRGB.
"""
import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114])                # ITU-R BT.601
# linear sRGB to CIE XYZ (BT.709 primaries), and the D65 white of the 2 degree observer
_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                 [0.212671, 0.715160, 0.072169],
                 [0.019334, 0.119193, 0.950227]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def _in_unit_range(image):
    """Whether floats lie in [0, 1] up to the rounding of a filter; NaN does not."""
    return image.size == 0 or (image.min() >= -1e-6 and image.max() <= 1 + 1e-6)


def _wrong_integers(dtype):
    return ValueError(
        f"integer images must be uint8 or uint16, got {dtype}; if its levels are 0 to "
        "255, convert with astype(np.uint8), else divide by the largest level of the "
        "data (4095 for 12 bits) to get floats in [0, 1]")


def _unit(image, bounded=False):
    """``image`` as float in [0, 1]; ``bounded`` refuses floats outside it."""
    image = np.asarray(image)
    if image.dtype.kind in "iu":
        if image.dtype not in (np.uint8, np.uint16):
            raise _wrong_integers(image.dtype)
        return image / np.iinfo(image.dtype).max
    image = image.astype(float)
    if bounded:
        if not _in_unit_range(image):
            raise ValueError("a float image must lie in [0, 1], without NaN")
        image = np.clip(image, 0, 1)
    return image


def _channels(image):
    image = _unit(image)
    if image.ndim == 0 or image.shape[-1] != 3:
        raise ValueError(f"the last axis must hold 3 channels; got shape {image.shape}")
    return image


def rgb_to_gray(image):
    """Luma ``0.299 R + 0.587 G + 0.114 B`` (ITU-R BT.601), in [0, 1]."""
    return _channels(image) @ _LUMA


def gray_to_rgb(image):
    """Three equal channels from one gray channel."""
    return np.repeat(_unit(image)[..., None], 3, axis=-1)


def rgb_to_hsv(image):
    """Hue, saturation and value, each in [0, 1]. A gray pixel has hue 0.

    Smith (1978), "Color gamut transform pairs". Use it to select by colour
    with little effect from the light level.
    """
    rgb = _channels(image)
    value = rgb.max(axis=-1)
    chroma = value - rgb.min(axis=-1)
    r, g, b = np.moveaxis(rgb, -1, 0)
    safe = np.where(chroma > 0, chroma, 1)
    hue = np.select([value == r, value == g],
                    [(g - b) / safe, 2 + (b - r) / safe], 4 + (r - g) / safe)
    hue = np.where(chroma > 0, hue / 6 % 1, 0)
    saturation = chroma / np.where(value > 0, value, 1)
    return np.stack([hue, saturation, value], axis=-1)


def hsv_to_rgb(image):
    """The inverse of ``rgb_to_hsv`` (Smith, 1978)."""
    h, s, v = np.moveaxis(_channels(image), -1, 0)
    k = (np.array([5, 3, 1]) + h[..., None] * 6) % 6
    return v[..., None] - (v * s)[..., None] * np.clip(np.minimum(k, 4 - k), 0, 1)


def _ycbcr_matrix(full_range):
    kr, kg, kb = _LUMA
    matrix = np.array([[kr, kg, kb],
                       [-kr / (2 * (1 - kb)), -kg / (2 * (1 - kb)), 0.5],
                       [0.5, -kg / (2 * (1 - kr)), -kb / (2 * (1 - kr))]])
    if full_range:
        return matrix, np.array([0, 128, 128]) / 255
    return matrix * np.array([219, 224, 224])[:, None] / 255, np.array([16, 128, 128]) / 255


def rgb_to_ycbcr(image, full_range=True):
    """Luma and two colour differences (ITU-R BT.601), in [0, 1].

    ``full_range=True`` is the form of JPEG files (JFIF, Hamilton 1992): the
    zero of Cb and Cr is 128/255. ``full_range=False`` is the studio range of
    BT.601: Y from 16/255 to 235/255, Cb and Cr from 16/255 to 240/255.
    """
    matrix, offset = _ycbcr_matrix(full_range)
    return _channels(image) @ matrix.T + offset


def ycbcr_to_rgb(image, full_range=True):
    """The inverse of ``rgb_to_ycbcr``. The result is not clipped to [0, 1]."""
    matrix, offset = _ycbcr_matrix(full_range)
    return (_channels(image) - offset) @ np.linalg.inv(matrix).T


def rgb_to_lab(image):
    """CIELAB with the D65 white: L in [0, 100], a and b about -128 to 127.

    The CIE 1976 recommendation; Robertson (1977), "The CIE 1976
    color-difference formulae". The white point is the one of scikit-image,
    (0.95047, 1, 1.08883), so a neutral gray has a and b up to 0.005 and not 0
    (OpenCV gives 0). Use it when a distance between
    colours must follow what a person sees.
    """
    rgb = _channels(image)
    linear = np.where(rgb > 0.04045, ((np.maximum(rgb, 0) + 0.055) / 1.055) ** 2.4,
                      rgb / 12.92)
    t = linear @ _XYZ.T / _WHITE
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def lab_to_rgb(lab):
    """The inverse of ``rgb_to_lab``, clipped to [0, 1]."""
    lab = np.asarray(lab, float)
    if lab.ndim == 0 or lab.shape[-1] != 3:
        raise ValueError(f"the last axis must hold 3 channels; got shape {lab.shape}")
    y = (lab[..., 0] + 16) / 116
    f = np.stack([y + lab[..., 1] / 500, y, y - lab[..., 2] / 200], axis=-1)
    t = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29))
    linear = np.clip(t * _WHITE @ np.linalg.inv(_XYZ).T, 0, 1)
    rgb = np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055,
                   12.92 * linear)
    return np.clip(rgb, 0, 1)
