"""Optimise for perceived STRUCTURE, not per-pixel error (Wang et al., 2004)."""
import numpy as np

from ..autograd import Tensor
from ..autograd.functional import conv2d
from .module import Module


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
    positions. The last two axes are the image; batch and channel axes come before
    them. A side below 11 pixels makes the window smaller. The default constants
    are for images in [0, 1].
    """

    def __init__(self, c1=0.01 ** 2, c2=0.03 ** 2):
        super().__init__()
        self.c1, self.c2 = c1, c2

    def forward(self, pred, target):
        x = Tensor._wrap(pred); y = Tensor._wrap(target)
        *_, H, W = x.shape
        x = x.reshape(-1, 1, H, W); y = y.reshape(-1, 1, H, W)

        def gaussian(side):
            at = np.arange(side) - (side - 1) / 2
            g = np.exp(-at ** 2 / (2 * 1.5 ** 2))
            return (g / g.sum()).astype(x.dtype)

        column = gaussian(min(11, H)).reshape(1, 1, -1, 1)
        row = gaussian(min(11, W)).reshape(1, 1, 1, -1)

        def local_mean(image):
            return conv2d(conv2d(image, column), row)

        mx, my = local_mean(x), local_mean(y)
        vx = local_mean(x * x) - mx * mx
        vy = local_mean(y * y) - my * my
        cov = local_mean(x * y) - mx * my
        ssim = ((2 * mx * my + self.c1) * (2 * cov + self.c2)) / \
               ((mx * mx + my * my + self.c1) * (vx + vy + self.c2))
        return 1.0 - ssim.mean()


__all__ = ["SSIMLoss"]
