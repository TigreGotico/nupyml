"""Activations, gates and weight normalisations."""
import numpy as np

from ..autograd import Tensor
from ..autograd.functional import softmax
from ..utils import check_random_state
from .layers import Conv2d, Linear
from .module import Module, Parameter


class PReLU(Module):
    """``max(0, x) + a * min(0, x)`` with a learned slope ``a``.

    Use it as a ReLU that learns how much of the negative side to keep.
    ``num_parameters`` is 1, or the number of channels (axis 1 of the input).
    With more than one slope the input needs a sample axis: an input of shape
    ``(n,)`` gives ``(1, n)``.

    He, K., Zhang, X., Ren, S. and Sun, J. (2015), "Delving deep into
    rectifiers".
    """

    def __init__(self, num_parameters=1, init=0.25):
        super().__init__()
        self.weight = Parameter(np.full(num_parameters, float(init)))

    def forward(self, x):
        x = Tensor._wrap(x)
        a = self.weight
        if a.data.size > 1:
            a = a.reshape(1, -1, *[1] * (x.ndim - 2))
        positive = x.relu()
        return positive + a * (x - positive)


class Maxout(Module):
    """Each output is the largest of ``pieces`` affine functions of the input.

    It learns a convex piecewise-linear activation in place of a fixed one, at
    ``pieces`` times the weights of a linear layer.

    Goodfellow, I., Warde-Farley, D., Mirza, M., Courville, A. and Bengio, Y.
    (2013), "Maxout networks".
    """

    def __init__(self, in_features, out_features, pieces=2, rng=None):
        super().__init__()
        self.pieces = pieces
        self.linear = Linear(in_features, out_features * pieces, rng=check_random_state(rng))

    def forward(self, x):
        h = self.linear(x)
        return h.reshape(*h.shape[:-1], -1, self.pieces).max(axis=-1)


def gumbel_softmax(logits, tau=1.0, hard=False, axis=-1, rng=None):
    """A differentiable sample of a categorical variable.

    Returns ``softmax((logits + g) / tau)`` with standard Gumbel noise ``g``. As
    ``tau`` goes to 0 the sample approaches a one-hot vector. With
    ``hard=True`` the value is that one-hot vector and the gradient is that of
    the soft sample (the straight-through estimator).

    Jang, E., Gu, S. and Poole, B. (2017), "Categorical reparameterization with
    Gumbel-softmax"; Maddison, C. J., Mnih, A. and Teh, Y. W. (2017), "The
    concrete distribution".
    """
    logits = Tensor._wrap(logits)
    noise = check_random_state(rng).gumbel(size=logits.shape).astype(logits.dtype)
    soft = softmax((logits + noise) * (1.0 / tau), axis=axis)
    if not hard:
        return soft
    one_hot = _one_hot_max(soft.data, axis)
    return soft + (one_hot - soft.data)


def _one_hot_max(values, axis):
    one_hot = np.zeros_like(values)
    np.put_along_axis(one_hot, np.expand_dims(values.argmax(axis=axis), axis), 1.0, axis=axis)
    return one_hot


class GumbelSoftmax(Module):
    """:func:`gumbel_softmax` as a layer with its own noise generator.

    In training mode it samples. In evaluation mode it has no noise and returns
    the one-hot vector of the largest logit.
    """

    def __init__(self, tau=1.0, hard=False, axis=-1, rng=None):
        super().__init__()
        self.tau = tau
        self.hard = hard
        self.axis = axis
        self.rng = check_random_state(rng)

    def forward(self, logits):
        if not self.training:
            return Tensor(_one_hot_max(Tensor._wrap(logits).data, self.axis))
        return gumbel_softmax(logits, self.tau, self.hard, self.axis, self.rng)


class FiLM(Module):
    """Scale and shift each feature map by amounts that another input gives.

    ``y = (1 + g(c)) * x + b(c)`` with linear maps ``g`` and ``b`` of the
    condition ``c``. ``x`` is ``(batch, features, ...)``. Use it to let a
    question, a speaker or a time step steer a network. As in the paper, the
    net gives the change of the scale, ``gamma = 1 + g(c)``, so small weights
    start near the identity.

    Perez, E., Strub, F., de Vries, H., Dumoulin, V. and Courville, A. (2018),
    "FiLM: visual reasoning with a general conditioning layer".
    """

    def __init__(self, condition_features, num_features, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        self.gamma = Linear(condition_features, num_features, rng=rng)
        self.beta = Linear(condition_features, num_features, rng=rng)

    def forward(self, x, condition):
        x = Tensor._wrap(x)
        gamma, beta = self.gamma(condition), self.beta(condition)
        shape = (*gamma.shape, *[1] * (x.ndim - 2))
        return (gamma.reshape(shape) + 1.0) * x + beta.reshape(shape)


class ReZero(Module):
    """A residual connection ``x + a * layer(x)`` with ``a`` starting at 0.

    The block is the identity at the start, so deep stacks train with no
    normalisation layers.

    Bachlechner, T., Majumder, B. P., Mao, H., Cottrell, G. and McAuley, J.
    (2020), "ReZero is all you need: fast convergence at large depth".
    """

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.alpha = Parameter(np.zeros(1))

    def forward(self, x):
        x = Tensor._wrap(x)
        return x + self.alpha * self.layer(x)


class ScaleNorm(Module):
    """``g * x / |x|`` along the last axis, with one learned length ``g``.

    A cheaper replacement for layer normalisation in transformers. ``g`` starts
    at ``sqrt(dim)``; ``eps`` bounds the norm from below.

    Nguyen, T. Q. and Salazar, J. (2019), "Transformers without tears:
    improving the normalization of self-attention".
    """

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = Parameter(np.array([np.sqrt(dim)]))

    def forward(self, x):
        x = Tensor._wrap(x)
        norm = (x * x).sum(axis=-1, keepdims=True).clip(self.eps ** 2, np.inf) ** 0.5
        return self.g * x / norm


def _output_axis(layer, dim):
    if not isinstance(layer.weight, Parameter):
        raise ValueError("the weight of this layer is already normalised")
    if dim is not None:
        return dim
    if isinstance(layer, Linear):
        return 1        # Linear keeps (in_features, out_features)
    if isinstance(layer, Conv2d):
        return 0        # Conv2d keeps (out_channels, in_channels, h, w)
    raise ValueError("give dim, the output axis of the weight")


class WeightNorm(Module):
    """Write the weight of a layer as a length ``g`` times a direction ``v``.

    ``w = g * v / |v|``, one length for each output unit, so the optimiser
    changes the length and the direction separately. The wrapped layer keeps
    its other parameters. ``g`` and ``v`` start so that ``w`` is the old weight;
    the data-dependent start of the paper is not done.

    Salimans, T. and Kingma, D. P. (2016), "Weight normalization: a simple
    reparameterization to accelerate training of deep neural networks".
    """

    def __init__(self, layer, dim=None):
        super().__init__()
        dim = _output_axis(layer, dim)
        v = layer.weight.data
        self.axes = tuple(i for i in range(v.ndim) if i != dim % v.ndim)
        self.layer = layer
        self.v = layer.weight
        self.g = Parameter(np.sqrt((v ** 2).sum(axis=self.axes, keepdims=True)))
        layer.weight = self._weight().detach()

    def _weight(self):
        return self.g * self.v / (self.v * self.v).sum(axis=self.axes, keepdims=True) ** 0.5

    def forward(self, x):
        self.layer.weight = self._weight()
        out = self.layer(x)
        # a stored tape cannot be pickled and keeps the graph alive
        self.layer.weight = self.layer.weight.detach()
        return out


class SpectralNorm(Module):
    """Divide the weight of a layer by its largest singular value.

    It bounds the Lipschitz constant of a linear layer by 1, which keeps the
    critic of a GAN stable. The value is estimated by power iteration on the
    buffers ``u`` and ``v``: 15 steps at the start (as PyTorch does), then
    ``n_power_iterations`` in each training call and none in evaluation. The
    weight is read as a matrix with the output axis first; for a convolution
    this is not the norm of the convolution operator, as in the paper.

    Miyato, T., Kataoka, T., Koyama, M. and Yoshida, Y. (2018), "Spectral
    normalization for generative adversarial networks".
    """

    buffers = ("u", "v")

    def __init__(self, layer, n_power_iterations=1, dim=None, eps=1e-12, rng=None):
        super().__init__()
        self.layer = layer
        self.n_power_iterations = n_power_iterations
        self.dim = _output_axis(layer, dim)
        self.eps = eps
        self.weight = layer.weight
        matrix = self._matrix(self.weight.data)
        rng = check_random_state(rng)
        self.u = self._unit(rng.normal(size=matrix.shape[0]).astype(matrix.dtype))
        self.v = self._unit(rng.normal(size=matrix.shape[1]).astype(matrix.dtype))
        self._iterate(matrix, 15)
        layer.weight = self._normalised().detach()

    def _matrix(self, weight):
        return np.moveaxis(weight, self.dim, 0).reshape(weight.shape[self.dim], -1)

    def _unit(self, x):
        return x / max(np.linalg.norm(x), self.eps)

    def _iterate(self, matrix, steps):
        for _ in range(steps):
            self.v[...] = self._unit(matrix.T @ self.u)
            self.u[...] = self._unit(matrix @ self.v)

    def _normalised(self):
        # u and v are constants for the gradient: sigma = u.T W v
        outer = np.outer(self.u, self.v)
        shape = np.moveaxis(self.weight.data, self.dim, 0).shape
        outer = np.moveaxis(outer.reshape(shape), 0, self.dim)
        return self.weight / (self.weight * outer).sum()

    def forward(self, x):
        if self.training:
            self._iterate(self._matrix(self.weight.data), self.n_power_iterations)
        self.layer.weight = self._normalised()
        out = self.layer(x)
        self.layer.weight = self.layer.weight.detach()
        return out


__all__ = ["PReLU", "Maxout", "gumbel_softmax", "GumbelSoftmax", "FiLM", "ReZero",
           "ScaleNorm", "WeightNorm", "SpectralNorm"]
