"""Scale-invariant keypoints and descriptors (Lowe, 2004)."""
import numpy as np
import scipy.ndimage as ndi
from .vision import _gray


def _sample(images, y, x):
    """Bilinear values at the points (y, x), and 0 outside the image."""
    return [ndi.map_coordinates(im, [y, x], order=1, mode="constant") for im in images]


def _orientation(gy, gx, y, x, scale):
    """The peak of a 36-bin histogram of gradient directions around the keypoint."""
    sigma = 1.5 * scale
    r = int(np.ceil(3 * sigma))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    vy, vx = _sample((gy, gx), y + dy, x + dx)
    weight = np.hypot(vy, vx) * np.exp(-(dy ** 2 + dx ** 2) / (2 * sigma ** 2))
    bins = np.rint(np.arctan2(vy, vx) * 18 / np.pi).astype(int) % 36
    hist = np.bincount(bins.ravel(), weight.ravel(), minlength=36)
    hist = ndi.gaussian_filter1d(hist, 1.0, mode="wrap")
    k = hist.argmax()
    left, right = hist[k - 1], hist[(k + 1) % 36]
    # the vertex of the parabola through the peak and its two neighbours
    shift = 0.5 * (left - right) / (left - 2 * hist[k] + right - 1e-300)
    return (k + shift) * np.pi / 18


def _sift_descriptor(gy, gx, y, x, scale):
    """4 x 4 cells of 8 gradient directions, in the frame of the keypoint.

    ``gy`` and ``gx`` are the gradients of the image smoothed at ``scale``. A cell is
    3 ``scale`` wide and the grid turns with the keypoint, so the same picture gives
    the same numbers after a turn or a change of size.
    """
    theta = _orientation(gy, gx, y, x, scale)
    c, s = np.cos(theta), np.sin(theta)
    v, u = np.mgrid[0:16, 0:16] / 4 - 1.875                 # 4 samples for each cell
    vy, vx = _sample((gy, gx), y + 3 * scale * (u * s + v * c),
                     x + 3 * scale * (u * c - v * s))
    weight = np.hypot(vy, vx) * np.exp(-(u ** 2 + v ** 2) / 8)
    turn = (np.arctan2(vy, vx) - theta) * 4 / np.pi
    # share each sample between the nearest cells and directions (trilinear)
    row, col = v + 2.5, u + 2.5                             # one spare cell around
    hist = np.zeros((6, 6, 8))
    r0, c0, t0 = (np.floor(q).astype(int) for q in (row, col, turn))
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                share = ((1 - np.abs(row - r0 - i)) * (1 - np.abs(col - c0 - j))
                         * (1 - np.abs(turn - t0 - k)))
                np.add.at(hist, (r0 + i, c0 + j, (t0 + k) % 8), weight * share)
    desc = hist[1:5, 1:5].ravel()
    # the cap at 0.2 limits the effect of one strong edge (Lowe, section 6.1)
    desc = np.minimum(desc / (np.linalg.norm(desc) + 1e-8), 0.2)
    return desc / (np.linalg.norm(desc) + 1e-8)


def sift(image, n_octaves=3, n_scales=3, sigma=1.6, contrast_threshold=0.03,
         n_keypoints=100):
    """Scale-invariant keypoints and descriptors (Lowe, 2004).

    A corner detector fires at one scale only, so a zoomed object is missed. SIFT
    searches a Gaussian SCALE-SPACE: it finds extrema of the difference-of-Gaussians
    across both position AND scale (so a feature is detected at whatever size it
    appears), assigns each a dominant ORIENTATION from local gradients, and encodes
    the surrounding gradients as a 128-D histogram descriptor -- normalised so it is
    invariant to scale, rotation, and illumination. Matching those descriptors is
    how images are stitched and objects recognised across viewpoints. Returns
    ``(keypoints, descriptors)`` for the ``n_keypoints`` strongest extrema, strongest
    first. A keypoint is ``(row, col, sigma)``.
    """
    img = _gray(image) if np.asarray(image).ndim == 3 else np.asarray(image, float)
    keypoints, strength = [], []
    for octave in range(n_octaves):
        scaled = img[::2 ** octave, ::2 ** octave]
        if min(scaled.shape) < 8:
            break
        gaussians = [ndi.gaussian_filter(scaled, sigma * 1.6 ** s)
                     for s in range(n_scales + 2)]
        dogs = [gaussians[s + 1] - gaussians[s] for s in range(n_scales + 1)]
        for s in range(1, n_scales):
            prev, cur, nxt = dogs[s - 1], dogs[s], dogs[s + 1]
            H, W = cur.shape
            for y in range(1, H - 1):
                for x in range(1, W - 1):
                    v = cur[y, x]
                    if abs(v) < contrast_threshold:
                        continue
                    patch = np.stack([prev[y - 1:y + 2, x - 1:x + 2],
                                      cur[y - 1:y + 2, x - 1:x + 2],
                                      nxt[y - 1:y + 2, x - 1:x + 2]])
                    if v >= patch.max() or v <= patch.min():   # 26-neighbour extremum
                        keypoints.append((y * 2 ** octave, x * 2 ** octave,
                                          sigma * 1.6 ** s * 2 ** octave))
                        strength.append(abs(v))
    strongest = np.argsort(-np.array(strength), kind="stable")[:n_keypoints]
    keypoints = [keypoints[i] for i in strongest]
    gradients = {sc: np.gradient(ndi.gaussian_filter(img, sc))
                 for sc in {sc for _, _, sc in keypoints}}
    desc = np.array([_sift_descriptor(*gradients[sc], y, x, sc)
                     for (y, x, sc) in keypoints]).reshape(-1, 128)
    return np.array(keypoints), desc


__all__ = ["sift"]
