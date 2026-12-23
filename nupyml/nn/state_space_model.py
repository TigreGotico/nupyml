"""A trainable linear state-space (diagonal SSM) for long sequences"""
import numpy as np
from ..autograd import Tensor
from ..utils import check_random_state
from .module import Module
from .layers import Linear, LayerNorm, ReLU, GELU


class StateSpaceModel(Module):
    """A trainable linear state-space (diagonal SSM) for long sequences

    An RNN mixes memory and nonlinearity and is slow and forgetful over long
    ranges. A linear STATE-SPACE model keeps a linear recurrence
    ``x_t = A x_{t-1} + B u_t``, ``y_t = C x_t`` with a DIAGONAL ``A`` -- so each
    hidden dimension is an independent leaky integrator with its own decay rate.
    A decay close to 1 carries information across many steps. ``A`` is the sigmoid
    of a learned vector, so each decay stays in (0, 1) and the recurrence is stable.
    Input ``(batch, T, in_dim)`` -> ``(batch, T, out_dim)``.

    The decays are real numbers, so a state fades but cannot oscillate. S4 and
    Mamba use the same recurrence and are more than this layer: it has no HiPPO
    initial state matrix, no complex states, no step size, and no decays or inputs
    that depend on the data. The recurrence runs one step at a time.
    """

    def __init__(self, in_dim, state_dim=16, out_dim=1, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        self.encode = Linear(in_dim, state_dim, rng=rng)
        self.decode = Linear(state_dim, out_dim, rng=rng)
        # log-decay -> A = sigmoid(a) in (0,1), a stable per-dim decay
        self.a = Linear(1, state_dim, rng=rng)
        # one state in four starts with a memory of 30 to 1000 steps
        slow = state_dim // 4
        tau = np.geomspace(1000, 30, slow)
        self.a.weight.data[0, state_dim - slow:] = 0.0
        self.a.bias.data[state_dim - slow:] = np.log(tau - 1)
        # a slow state sums about tau inputs, so its output starts 1/tau smaller
        self.decode.weight.data[state_dim - slow:] /= tau[:, None]
        self.state_dim = state_dim

    def forward(self, u):
        u = Tensor._wrap(u)
        b, T, _ = u.shape
        Bu = self.encode(u)                            # (b, T, state) = B u_t
        decay = self.a(Tensor(np.ones((1, 1)), dtype=Bu.dtype)).sigmoid()   # (1, state), in (0,1)
        outs = []
        x = Tensor(np.zeros((b, self.state_dim)), dtype=Bu.dtype)
        for t in range(T):
            x = x * decay + Bu[:, t]                    # x_t = A x_{t-1} + B u_t
            outs.append(self.decode(x))
        return Tensor.stack(outs, axis=1)              # (b, T, out_dim)


__all__ = ["StateSpaceModel"]
