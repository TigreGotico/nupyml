"""Classic image feature descriptors: HOG, LBP, GLCM/Haralick, Gabor.

These are the hand-designed descriptors that dominated computer vision before
deep nets -- and they still matter: they are interpretable, need no training,
and work on tiny datasets where a CNN would overfit. Each turns a raw pixel
grid (a 2-D float array) into a vector that is stable under the nuisance the
descriptor is designed to ignore.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _as_gray(image):
    image = np.asarray(image, dtype=float)
    if image.ndim == 3:                       # collapse colour to luminance
        image = image.mean(axis=2)
    return image


def histogram_of_oriented_gradients(image, orientations=9, pixels_per_cell=(8, 8),
                                    cells_per_block=(2, 2)):
    """HOG: describe local shape by the DISTRIBUTION of gradient directions.

    THE IDEA
    --------
    Object appearance is captured well by the directions of intensity edges --
    a pedestrian is a particular arrangement of near-vertical limb edges. HOG
    computes the gradient at every pixel, bins the gradient DIRECTIONS (weighted
    by magnitude) into a histogram over small cells, then normalises those
    histograms over larger overlapping blocks.

    WHY IT WORKS
    ------------
    Binning directions inside a cell makes the descriptor tolerant to small
    shifts and deformations (the exact edge location within the cell does not
    matter, only that an edge of that orientation is present). Block
    normalisation removes the effect of illumination and contrast -- what
    survives is pure local SHAPE. This is the descriptor behind the classic
    Dalal-Triggs pedestrian detector.

    Returns a 1-D feature vector.
    """
    return _hog(_as_gray(image)[None], orientations, pixels_per_cell,
                cells_per_block)[0]


def _hog(images, orientations, pixels_per_cell, cells_per_block):
    """The HOG vector of each image of a ``(n, height, width)`` stack."""
    # gradients (simple centred differences)
    gy, gx = np.gradient(images, axis=(1, 2))
    magnitude = np.hypot(gx, gy)
    # orientation in [0, 180) -- unsigned, since an edge and its reverse are the
    # same edge for shape purposes
    orientation = (np.rad2deg(np.arctan2(gy, gx)) % 180)
    bins = np.minimum((orientation // (180.0 / orientations)).astype(int),
                      orientations - 1)

    n, height, width = images.shape
    cy, cx = pixels_per_cell
    rows, cols = height // cy, width // cx
    # (n, cell row, pixel row, cell column, pixel column)
    cells = (n, rows, cy, cols, cx)
    magnitude = magnitude[:, :rows * cy, :cols * cx].reshape(cells)
    bins = bins[:, :rows * cy, :cols * cx].reshape(cells)
    # magnitude-weighted vote into the orientation bin
    cell_hist = np.stack([np.where(bins == k, magnitude, 0.0).sum(axis=(2, 4))
                          for k in range(orientations)], axis=-1)

    by, bx = cells_per_block
    if rows < by or cols < bx:
        return cell_hist.reshape(n, -1)
    # (n, block row, block column, cell row, cell column, orientation)
    blocks = sliding_window_view(cell_hist, (by, bx), axis=(1, 2))
    blocks = blocks.transpose(0, 1, 2, 4, 5, 3)
    # L2 block normalisation -> contrast/illumination invariance
    norm = np.sqrt((blocks ** 2).sum(axis=(3, 4, 5), keepdims=True) + 1e-10)
    return (blocks / norm).reshape(n, -1)


def local_binary_pattern(image, n_points=8, radius=1):
    """LBP: describe texture by comparing each pixel to its ring of neighbours.

    THE IDEA
    --------
    For every pixel, look at ``n_points`` neighbours on a circle of the given
    radius (Ojala et al., 2002). A point that falls between pixels is interpolated
    from the four around it. Each neighbour brighter-than-or-equal-to the centre contributes a 1,
    darker a 0; reading those bits around the circle gives an integer CODE per
    pixel. The image's texture is then the HISTOGRAM of those codes.

    WHY IT WORKS
    ------------
    The comparison is to the CENTRE pixel, so the code does not change when the
    illumination changes by a gain and an offset. (For points that fall on a pixel
    this is true for any monotonic change.) What it captures is the local micro-pattern -- edge,
    spot, flat, corner -- which is exactly what "texture" means. Cheap, powerful,
    and the basis of many face-recognition and texture-classification pipelines.

    Returns the LBP code image (same shape as input, interior valid).
    """
    image = _as_gray(image)
    rows, cols = image.shape
    codes = np.zeros_like(image)
    if min(rows, cols) <= 2 * radius:
        return codes
    # sample points evenly around the circle
    angles = 2 * np.pi * np.arange(n_points) / n_points
    # rounded, so that a point on a pixel reads that pixel only
    dy = np.round(-radius * np.sin(angles), 12)
    dx = np.round(radius * np.cos(angles), 12)

    def shifted(i, j):
        """The interior pixels moved by (i, j)."""
        return image[radius + i:rows - radius + i, radius + j:cols - radius + j]

    centre = shifted(0, 0)
    code = np.zeros(centre.shape, dtype=int)
    for k in range(n_points):
        top, bottom = int(np.floor(dy[k])), int(np.ceil(dy[k]))
        left, right = int(np.floor(dx[k])), int(np.ceil(dx[k]))
        wy, wx = dy[k] - top, dx[k] - left
        # bilinear, as differences: equal pixels give exactly their own value
        upper = shifted(top, left) + wx * (shifted(top, right) - shifted(top, left))
        lower = shifted(bottom, left) + wx * (shifted(bottom, right)
                                              - shifted(bottom, left))
        code |= (upper + wy * (lower - upper) >= centre).astype(int) << k
    codes[radius:rows - radius, radius:cols - radius] = code
    return codes


def graycomatrix(image, distance=1, angle=0.0, levels=8):
    """Gray-Level Co-occurrence Matrix: how often gray-level PAIRS co-occur.

    Quantise the image to ``levels`` gray levels of equal width, then count how often a pixel of
    level ``i`` sits at the given (distance, angle) offset from a pixel of level
    ``j``. The resulting ``levels x levels`` matrix is the joint distribution of
    neighbouring intensities -- the raw material Haralick features summarise. A
    smooth texture concentrates mass on the diagonal (neighbours are similar); a
    busy one spreads it off-diagonal.
    """
    image = _as_gray(image)
    # quantise to a small number of levels so the matrix is dense enough to count
    lo, hi = image.min(), image.max()
    q = np.floor((image - lo) * levels / ((hi - lo) or 1.0)).astype(int)
    q = np.clip(q, 0, levels - 1)                    # the maximum joins the top level
    di = int(round(-distance * np.sin(angle)))
    dj = int(round(distance * np.cos(angle)))
    glcm = np.zeros((levels, levels))
    rows, cols = q.shape
    for i in range(rows):
        for j in range(cols):
            ni, nj = i + di, j + dj
            if 0 <= ni < rows and 0 <= nj < cols:
                glcm[q[i, j], q[ni, nj]] += 1
    return glcm


def haralick_features(glcm):
    """Summarise a GLCM into interpretable texture scalars (Haralick, 1973).

    A full co-occurrence matrix is too big to use directly; Haralick's insight
    was that a handful of scalar summaries capture the texture: contrast (how
    different neighbours are), homogeneity (mass near the diagonal), energy (how
    ordered/repetitive), correlation (linear predictability of a neighbour), and
    entropy (randomness). Returns a dict of these.
    """
    p = glcm / (glcm.sum() + 1e-12)          # normalise to a probability
    levels = p.shape[0]
    i = np.arange(levels)[:, None]
    j = np.arange(levels)[None, :]
    mu_i = (i * p).sum()
    mu_j = (j * p).sum()
    si = np.sqrt(((i - mu_i) ** 2 * p).sum())
    sj = np.sqrt(((j - mu_j) ** 2 * p).sum())
    return {
        "contrast": ((i - j) ** 2 * p).sum(),
        "homogeneity": (p / (1.0 + (i - j) ** 2)).sum(),
        "energy": (p ** 2).sum(),
        "correlation": (((i - mu_i) * (j - mu_j) * p).sum() / (si * sj + 1e-12)),
        "entropy": -(p * np.log(p + 1e-12)).sum(),
    }


def gabor_kernel(frequency, theta=0.0, sigma=None, size=None):
    """A Gabor filter: a sinusoid windowed by a Gaussian -- an oriented edge/bar
    detector at a chosen scale.

    Gabor filters model the receptive fields of early visual cortex: each
    responds strongly to intensity variation at a particular ORIENTATION and
    spatial FREQUENCY, and nowhere else. A bank of them at several orientations
    and scales gives a rich, biologically-motivated texture description. Returns
    the (real-part) kernel; convolve an image with it to get that channel's
    response.
    """
    if sigma is None:
        sigma = 1.0 / frequency
    if size is None:
        size = int(2 * np.ceil(3 * sigma) + 1)
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    # rotate coordinates into the filter's orientation
    xr = x * np.cos(theta) + y * np.sin(theta)
    yr = -x * np.sin(theta) + y * np.cos(theta)
    envelope = np.exp(-(xr ** 2 + yr ** 2) / (2 * sigma ** 2))
    carrier = np.cos(2 * np.pi * frequency * xr)
    kernel = envelope * carrier
    return kernel - kernel.mean()            # zero-mean -> no DC response


def gabor_features(image, frequencies=(0.1, 0.2, 0.4), n_orientations=4):
    """Filter an image with a Gabor bank; return the (mean, std) of each response.

    A texture is described by how strongly it excites filters of each
    orientation and scale -- the summary statistics of the filtered images form a
    compact, rotation-aware texture vector.
    """
    from scipy.signal import fftconvolve
    image = _as_gray(image)
    feats = []
    for f in frequencies:
        for o in range(n_orientations):
            theta = np.pi * o / n_orientations
            k = gabor_kernel(f, theta)
            resp = fftconvolve(image, k, mode="same")
            feats.extend([resp.mean(), resp.std()])
    return np.array(feats)


__all__ = ["histogram_of_oriented_gradients", "local_binary_pattern",
           "graycomatrix", "haralick_features", "gabor_kernel", "gabor_features"]
