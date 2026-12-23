"""Oriented FAST + rotated BRIEF: fast BINARY descriptors (Rublee, 2011)."""
import numpy as np
from ..utils import check_random_state
from .vision import harris_corners, corner_peaks, _gray


def orb_descriptors(image, keypoints=None, n_keypoints=50, patch=15, n_bits=256,
                    random_state=0):
    """Oriented FAST + rotated BRIEF: fast BINARY descriptors (Rublee, 2011).

    ORB describes a keypoint by a string of BITS, each the outcome of comparing two
    pixel intensities in its neighbourhood ("is point a brighter than point b?").
    Crucially the comparison pattern is ROTATED to the patch's dominant orientation
    (from the intensity centroid of a disc), so the descriptor is rotation-invariant, and
    matching is a Hamming distance -- an XOR and a bit-count, orders of magnitude
    faster than the float descriptors it replaced. Without ``keypoints``, the
    ``n_keypoints`` strongest Harris corners are used. A keypoint whose turned
    pattern can leave the image is dropped. Returns (keypoints, bit descriptors).
    """
    img = _gray(image) if np.asarray(image).ndim == 3 else np.asarray(image, float)
    rng = check_random_state(random_state)
    if keypoints is None:
        resp = harris_corners(img)
        peaks = corner_peaks(resp, min_distance=5)
        strongest = np.argsort(-resp[peaks[:, 0], peaks[:, 1]], kind="stable")
        keypoints = peaks[strongest[:n_keypoints]]
    half = patch // 2
    reach = int(np.ceil(half * np.sqrt(2)))            # a corner of the turned pattern
    pairs = rng.randint(-half, half + 1, size=(n_bits, 4))   # (ay,ax,by,bx)
    ys, xs = np.mgrid[-half:half + 1, -half:half + 1]
    disc = ys ** 2 + xs ** 2 <= half ** 2              # a square would favour diagonals
    desc, kept = [], []
    H, W = img.shape
    for (y, x) in keypoints:
        if not (reach <= y < H - reach and reach <= x < W - reach):
            continue
        win = img[y - half:y + half + 1, x - half:x + half + 1] * disc
        # orientation from the intensity centroid
        theta = np.arctan2((ys * win).sum(), (xs * win).sum())
        ct, st = np.cos(theta), np.sin(theta)
        # turn the pattern by theta, from the x axis towards the y axis
        rows = np.rint(pairs[:, ::2] * ct + pairs[:, 1::2] * st).astype(int)
        cols = np.rint(pairs[:, 1::2] * ct - pairs[:, ::2] * st).astype(int)
        a, b = img[y + rows, x + cols].T
        desc.append(a < b); kept.append((y, x))
    return np.array(kept), np.array(desc, dtype=np.uint8)


__all__ = ["orb_descriptors"]
