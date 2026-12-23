"""Let the network WARP its own input before reading it (Jaderberg, 2015)."""
import numpy as np
from ..autograd import Tensor
from ..utils import check_random_state
from .module import Module, Parameter
from .layers import Linear


def _affine_sample(images, theta):
    """Bilinear values of each image at the grid that its ``theta`` (2, 3) maps.

    ``images`` is (N, H, W). Coordinates go from -1 to 1 over the pixel centres, and
    the image is 0 outside its border. Differentiable in both arguments.
    """
    N, H, W = images.shape
    ys, xs = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    grid = np.stack([xs.ravel(), ys.ravel(), np.ones(H * W)]).astype(theta.dtype)
    source = theta @ grid                               # (N, 2, HW) in [-1, 1]
    sx = (source[:, 0] + 1) * ((W - 1) / 2)             # to pixel coordinates
    sy = (source[:, 1] + 1) * ((H - 1) / 2)
    x0, y0 = np.floor(sx.data), np.floor(sy.data)
    wx, wy = sx - x0, sy - y0
    padded = images.pad(((0, 0), (1, 1), (1, 1)))       # one border of zeros
    n = np.arange(N)[:, None]

    def pixel(y, x):
        # +1 for the border, where every point outside the image ends
        return padded[n, np.clip(y + 1, 0, H + 1).astype(int),
                      np.clip(x + 1, 0, W + 1).astype(int)]

    upper = pixel(y0, x0) * (1 - wx) + pixel(y0, x0 + 1) * wx
    lower = pixel(y0 + 1, x0) * (1 - wx) + pixel(y0 + 1, x0 + 1) * wx
    return (upper * (1 - wy) + lower * wy).reshape(N, H, W)


class SpatialTransformer(Module):
    """Let the network WARP its own input before reading it (Jaderberg, 2015).

    CNNs are only locally translation-invariant; they struggle when the object is
    rotated, scaled, or shifted. A spatial transformer inserts a small module that
    LOOKS at the input, predicts an affine transform ``theta`` (a localisation
    net), builds the corresponding sampling GRID, and bilinearly SAMPLES the input
    onto it -- actively de-rotating or centring the object so the downstream net
    sees a canonical view. The whole warp is differentiable through the bilinear
    sampler, so the loss of the downstream net trains the localisation layer.
    Calling the module on a batch of ``(H, W)`` images warps each with its own
    predicted theta. ``localize`` and ``transform`` give plain arrays.
    """

    def __init__(self, in_h, in_w, rng=None):
        super().__init__()
        r = check_random_state(rng)
        self.in_h, self.in_w = in_h, in_w
        self.loc = Linear(in_h * in_w, 6, rng=r)
        # bias the localisation to the IDENTITY transform at init
        self.loc.weight.data[...] *= 0.01
        self.loc.bias.data[...] = np.array([1., 0., 0., 0., 1., 0.])

    def _theta(self, images):
        return self.loc(images.reshape(len(images), -1)).reshape(-1, 2, 3)

    def forward(self, images):
        images = Tensor._wrap(images)
        return _affine_sample(images, self._theta(images))

    def localize(self, images):
        """The predicted (2, 3) transform of each image."""
        return self._theta(Tensor._wrap(images)).data

    def transform(self, images, theta=None):
        """Warp each image with ``theta``, or with the predicted transform."""
        images = Tensor._wrap(images)
        theta = self._theta(images) if theta is None else Tensor._wrap(theta)
        return _affine_sample(images, theta).data


__all__ = ["SpatialTransformer"]
