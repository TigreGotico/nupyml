"""LeNet-5: the convolutional network that read handwritten digits."""
import numpy as np

from ..autograd import Tensor
from ..autograd import functional as F
from ..utils import check_random_state
from .module import Module, Parameter
from .layers import Conv2d, Linear

# Table I of the paper: the S2 maps that each of the 16 C3 maps reads.
_C3_INPUTS = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 0), (5, 0, 1),
    (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 0), (4, 5, 0, 1), (5, 0, 1, 2),
    (0, 1, 3, 4), (1, 2, 4, 5), (0, 2, 3, 5),
    (0, 1, 2, 3, 4, 5),
)
_C3_MASK = np.array([[[[s in maps]] for s in range(6)] for maps in _C3_INPUTS], dtype=float)


def _squash(a):
    """``A tanh(S a)`` with A = 1.7159 and S = 2/3, so that f(1) = 1."""
    return (a * (2.0 / 3.0)).tanh() * 1.7159


class _Subsampling(Module):
    """The sum of each 2x2 block, times one weight and plus one bias per map."""

    def __init__(self, channels, rng):
        super().__init__()
        self.weight = Parameter(rng.uniform(-2.4 / 4, 2.4 / 4, size=(1, channels, 1, 1)))
        self.bias = Parameter(np.zeros((1, channels, 1, 1)))

    def forward(self, x):
        return _squash(F.avg_pool2d(x, 2) * 4.0 * self.weight + self.bias)


class LeNet5(Module):
    """LeNet-5 (LeCun, Bottou, Bengio and Haffner, 1998, "Gradient-based
    learning applied to document recognition").

    A small image classifier with about 61 000 trainable numbers, for one
    centred character in a 32x32 gray picture: a digit of a meter or a clock.
    Two convolutions, each followed by a trainable subsampling, feed three
    dense layers. The first of the three is C5 of the paper, a 5x5 convolution
    over 5x5 maps. The maps of the second convolution read only the subsets of
    the first maps that Table I of the paper gives. The weights of the other
    pairs are in ``c3.weight``, but the forward pass does not use them.

    The input is ``(batch, 32, 32)`` or ``(batch, 1, 32, 32)``. The output is
    ``(batch, n_classes)`` logits, for :class:`CrossEntropyLoss`. The paper
    scales the background to -0.1 and the ink to 1.175. The weights start
    uniform in +-2.4 / fan-in, as in the paper, and the biases start at zero.

    Differences from the paper: the output layer is a dense layer and not
    Euclidean distances to fixed 84-bit codes of the characters, the loss is
    the choice of the caller, and the paper trains with a diagonal
    Levenberg-Marquardt method that is not here.
    """

    def __init__(self, n_classes=10, rng=None):
        super().__init__()
        r = check_random_state(rng)
        self.c1 = Conv2d(1, 6, 5, rng=r)
        self.s2 = _Subsampling(6, r)
        self.c3 = Conv2d(6, 16, 5, rng=r)
        self.s4 = _Subsampling(16, r)
        self.c5 = Conv2d(16, 120, 5, rng=r)
        self.f6 = Linear(120, 84, rng=r)
        self.output = Linear(84, n_classes, rng=r)
        c3_fan_in = 25 * _C3_MASK.sum(axis=1, keepdims=True)
        for layer, fan_in in ((self.c1, 25), (self.c3, c3_fan_in), (self.c5, 400),
                              (self.f6, 120), (self.output, 84)):
            layer.weight.data = r.uniform(-2.4, 2.4, size=layer.weight.shape) / fan_in
        self.c3.weight.data *= _C3_MASK

    def forward(self, images):
        x = Tensor._wrap(images)
        shape = x.shape
        if x.data.ndim == 3:
            x = x.reshape(x.shape[0], 1, *x.shape[1:])
        if x.data.ndim != 4 or x.shape[1:] != (1, 32, 32) or x.shape[0] == 0:
            raise ValueError("LeNet5 needs images of shape (batch, 32, 32) or "
                             f"(batch, 1, 32, 32) with batch >= 1, got {shape}")
        if not np.isfinite(x.data).all():
            raise ValueError("LeNet5 got NaN or infinite pixels")
        x = self.s2(_squash(self.c1(x)))
        weight = self.c3.weight * Tensor(_C3_MASK.astype(self.c3.weight.data.dtype))
        x = self.s4(_squash(F.conv2d(x, weight, self.c3.bias)))
        x = _squash(self.c5(x)).reshape(x.shape[0], 120)
        return self.output(_squash(self.f6(x)))


__all__ = ["LeNet5"]
