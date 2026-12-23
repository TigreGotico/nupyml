"""A network that GENERATES another network's weights (Ha et al., 2017)."""
from ..autograd import Tensor
from ..utils import check_random_state
from .module import Module, Parameter
from .layers import Linear


class HyperNetwork(Module):
    """A network that GENERATES another network's weights (Ha et al., 2017).

    Instead of learning a target layer's weights directly, learn a small
    HYPERNETWORK that OUTPUTS them from a context/embedding. This shares parameters
    across many target layers (one hypernet generates all of them), enables
    conditioning (different context -> different weights, e.g. per-task or
    per-timestep), and can compress a large model into a small generator. Here the
    hypernet maps a context vector to the flattened weight matrix of a linear
    target layer, which is then applied to the input.

    The generator is linear with two layers, as in the paper. ``hidden`` is the size
    between them: a small one keeps the generator small.
    """

    _two_layers = False         # for objects saved with one layer from context to weight

    def __init__(self, context_dim, in_dim, out_dim, hidden=16, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        self.in_dim, self.out_dim = in_dim, out_dim
        self.ctx_hidden = Linear(context_dim, hidden, rng=rng)
        self.gen = Linear(hidden, in_dim * out_dim, rng=rng)
        self._two_layers = True

    def generate_weight(self, context):
        h = Tensor._wrap(context)
        if self._two_layers:
            h = self.ctx_hidden(h)
        w = self.gen(h)                                  # (batch, in*out)
        return w.reshape(-1, self.in_dim, self.out_dim)

    def forward(self, context, x):
        W = self.generate_weight(context)                # per-sample weight matrix
        x = Tensor._wrap(x)
        # apply each sample's generated weight to its input
        return (x.reshape(x.shape[0], 1, self.in_dim) @ W).reshape(x.shape[0], self.out_dim)


__all__ = ["HyperNetwork"]
