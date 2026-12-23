"""Anisotropic diffusion (Perona-Malik): diffusion that stops at edges."""
import numpy as np

from .vision import _gray


def anisotropic_diffusion(image, n_iter=20, kappa=0.1, gamma=0.2):
    """Diffusion that STOPS at edges (Perona & Malik, 1990).

    Ordinary (isotropic) diffusion is exactly Gaussian blur -- it smooths everywhere,
    edges included. Perona-Malik makes the diffusion CONDUCTANCE depend on the local
    gradient: heat flows freely within smooth regions but is BLOCKED where the gradient
    is large (an edge). So noise diffuses away inside regions while edges are preserved
    and even sharpened. ``kappa`` sets the gradient scale at which diffusion stops;
    ``gamma`` is the time step; keep it at 0.25 or below. No heat crosses the image
    border, so the mean of the image does not change.
    """
    img = _gray(image) if np.asarray(image).ndim == 3 else np.asarray(image, float)
    u = img.copy()
    for _ in range(n_iter):
        dy, dx = np.diff(u, axis=0), np.diff(u, axis=1)
        # heat flow between neighbours, with the edge-stopping conductance
        # exp(-(grad/kappa)^2), small at strong edges
        fy = dy * np.exp(-(dy / kappa) ** 2)
        fx = dx * np.exp(-(dx / kappa) ** 2)
        u = u + gamma * (np.diff(fy, axis=0, prepend=0, append=0)
                         + np.diff(fx, axis=1, prepend=0, append=0))
    return u


__all__ = ["anisotropic_diffusion"]
