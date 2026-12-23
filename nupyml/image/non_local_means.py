"""Non-local means: denoise by averaging similar patches from across the image."""
import numpy as np
import scipy.ndimage as ndi

from .vision import _gray, _window_pairs


def non_local_means(image, patch_radius=2, search_radius=5, h=0.1):
    """Denoise by averaging SIMILAR PATCHES from across the image (Buades, 2005).

    Most denoisers use only nearby pixels; non-local means uses SELF-SIMILARITY. To
    restore a pixel it compares the small PATCH around it to the patches in a search
    window (``search_radius``, inside the image)
    and averages their centres, weighted by patch similarity -- so the many repetitions
    of texture and structure in a natural image reinforce each other and cancel the
    (independent) noise. It set the standard for denoising quality before deep methods.
    ``h`` controls how quickly the weight falls off with patch distance.
    """
    img = _gray(image) if np.asarray(image).ndim == 3 else np.asarray(image, float)
    pad = patch_radius
    padded = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img); wsum = np.zeros_like(img)

    def patches(region):
        """The pixels of ``region`` with the ``pad`` border around them."""
        return padded[tuple(slice(s.start, s.stop + 2 * pad) for s in region)]

    for _, _, here, there in _window_pairs(img.shape, search_radius):
        # mean squared patch difference: a box filter of the squared pixel difference
        diff2 = (patches(here) - patches(there)) ** 2
        rows, cols = diff2.shape
        dist = ndi.uniform_filter(diff2, 2 * pad + 1)[pad:rows - pad, pad:cols - pad]
        w = np.exp(-dist / (h ** 2))
        out[here] += w * img[there]; wsum[here] += w
    return out / wsum


__all__ = ["non_local_means"]
