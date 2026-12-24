"""Total-variation (ROF) denoising: remove noise by making the gradient sparse."""
import numpy as np

from .vision import _gray


def total_variation_denoise(image, weight=0.1, n_iter=100, step=0.2):
    """Denoise by making the gradient SPARSE (Rudin-Osher-Fatemi, 1992).

    Total-variation denoising minimises ``0.5 * ||u - f||^2 + weight * TV(u)``, where TV is
    the sum of the gradient magnitudes. Penalising the L1 of the gradient (not the L2)
    is the key: it removes noise -- whose gradient is everywhere -- while ALLOWING the
    few large jumps of true edges, because an L1 penalty tolerates sparse large values.
    The result is piecewise-smooth with crisp edges, the "cartoon" of the image.

    TV has no gradient where the image is flat, so descent on ``u`` never settles.
    Chambolle's dual (2004) has no such points: the solution is ``f + div(p)`` for a
    vector field ``p`` no longer than ``weight`` at each pixel, found by projected
    gradient steps. They converge for ``step`` below 0.25. A ``weight`` above about
    0.2 of the range of the image needs more than the default ``n_iter``.

    ``image`` is ``(H, W)``, or ``(H, W, C)`` with 1, 3 or 4 channels, which are
    averaged. Other shapes, a batch included, raise ``ValueError``.
    """
    shape = np.shape(image)
    if len(shape) != 2 and not (len(shape) == 3 and shape[2] in (1, 3, 4)):
        raise ValueError(f"one image (H, W) or (H, W, C) is needed, got shape {shape}")
    img = _gray(image)
    u = img
    px = np.zeros_like(img); py = np.zeros_like(img)
    for _ in range(n_iter):
        px += step * np.diff(u, axis=1, append=u[:, -1:])
        py += step * np.diff(u, axis=0, append=u[-1:, :])
        # project each vector back to length <= weight
        shrink = np.minimum(1.0, weight / np.maximum(np.hypot(px, py), 1e-300))
        px *= shrink; py *= shrink
        u = img + np.diff(px, axis=1, prepend=0) + np.diff(py, axis=0, prepend=0)
    return u


__all__ = ["total_variation_denoise"]
