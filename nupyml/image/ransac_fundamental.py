"""Fit the fundamental matrix robustly to outlier correspondences."""
import numpy as np
from ..utils import check_random_state
from .fundamental_matrix import fundamental_matrix


def ransac_fundamental(pts1, pts2, threshold=1.0, n_iter=500, random_state=None):
    """Fit the fundamental matrix robustly to outlier correspondences.

    RANSAC (Fischler & Bolles, 1981) over samples of 8 matches, then a refit on the
    inliers. A match is an inlier when its Sampson distance is below ``threshold``.
    This is the distance, to first order, that the two points must move to satisfy
    ``x2ᵀ F x1 = 0``, so ``threshold`` is in the units of the points (pixels), and
    does not depend on the scale of ``F``. The default is for pixels: for coordinates
    divided by the image width, pass ``1 / width``. Returns ``(F, inlier_mask)``.
    """
    pts1 = np.asarray(pts1, float); pts2 = np.asarray(pts2, float)
    rng = check_random_state(random_state)
    n = len(pts1)
    h1 = np.column_stack([pts1, np.ones(n)])
    h2 = np.column_stack([pts2, np.ones(n)])
    best_F, best_inliers = None, np.zeros(n, bool)
    for _ in range(n_iter):
        idx = rng.choice(n, 8, replace=False)
        try:
            F = fundamental_matrix(pts1[idx], pts2[idx])
        except np.linalg.LinAlgError:
            continue
        line2, line1 = h1 @ F.T, h2 @ F                  # epipolar lines F x1, F^T x2
        gradient = np.sqrt((line2[:, :2] ** 2).sum(axis=1)
                           + (line1[:, :2] ** 2).sum(axis=1))
        err = np.abs(np.sum(h2 * line2, axis=1)) / (gradient + 1e-300)
        inliers = err < threshold
        if inliers.sum() > best_inliers.sum():
            best_inliers, best_F = inliers, F
    if best_inliers.sum() >= 8:
        best_F = fundamental_matrix(pts1[best_inliers], pts2[best_inliers])
    return best_F, best_inliers


__all__ = ["ransac_fundamental"]
