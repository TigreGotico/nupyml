"""Optimise for perceived STRUCTURE, not per-pixel error (Wang et al., 2004)."""
import numpy as np

from ..autograd import Tensor
from .module import Module


def _gaussian_windows(side, dtype):
    """One row for each position of the window on ``side`` pixels, with its weights."""
    width = min(11, side)
    at = np.arange(width) - (width - 1) / 2
    g = np.exp(-at ** 2 / (2 * 1.5 ** 2))
    windows = np.zeros((side - width + 1, side), dtype)
    for k, row in enumerate(windows):
        row[k:k + width] = g / g.sum()
    return windows


class SSIMLoss(Module):
    """Optimise for perceived STRUCTURE, not per-pixel error (Wang et al., 2004).

    Two images can have identical MSE while one looks fine and the other is
    visibly wrong, because MSE is blind to structure. The structural similarity
    index compares LUMINANCE, CONTRAST and STRUCTURE (via local means, variances
    and covariance), matching human judgement far better -- which is why it is the
    standard image-quality metric and a common training loss for super-resolution
    and denoising. ``1 - SSIM`` so that identical images give zero loss.

    The statistics are LOCAL: one set for each position of an 11 x 11 Gaussian
    window (sigma 1.5) that lies inside the image, then the mean over all
    positions. The two images have one shape. Its last two axes are the image; batch
    and channel axes come before them. A side below 11 pixels makes the window smaller. The default constants
    are for images in [0, 1].
    """

    def __init__(self, c1=0.01 ** 2, c2=0.03 ** 2):
        super().__init__()
        self.c1, self.c2 = c1, c2

    def forward(self, pred, target):
        x = Tensor._wrap(pred); y = Tensor._wrap(target)
        if x.shape != y.shape:
            raise ValueError(f"SSIM compares images of one shape, got {x.shape} and {y.shape}")
        H, W = x.shape[-2:]
        # the Gaussian is separable: one matrix for the rows, one for the columns
        down = Tensor(_gaussian_windows(H, x.dtype))
        across = Tensor(_gaussian_windows(W, x.dtype).T)

        def local_mean(image):
            return down @ image @ across

        mx, my = local_mean(x), local_mean(y)
        vx = local_mean(x * x) - mx * mx
        vy = local_mean(y * y) - my * my
        cov = local_mean(x * y) - mx * my
        ssim = ((2 * mx * my + self.c1) * (2 * cov + self.c2)) / \
               ((mx * mx + my * my + self.c1) * (vx + vy + self.c2))
        return 1.0 - ssim.mean()


__all__ = ["SSIMLoss"]
