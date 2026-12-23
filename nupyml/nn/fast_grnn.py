"""FastGRNN, a small gated recurrent cell (Kusupati et al., 2018)."""
import numpy as np

from ..autograd import Tensor
from ..utils import check_random_state
from .module import Module, Parameter
from .recurrent import _RecurrentBase


def _check_sizes(x, name, shape):
    """``ValueError`` unless ``x`` is finite and has ``shape``; ``None`` is any size."""
    if x.ndim != len(shape) or any(s is not None and s != n for s, n in zip(shape, x.shape)):
        wanted = ", ".join("n" if s is None else str(s) for s in shape)
        raise ValueError(f"{name} must have shape ({wanted}), got {x.shape}")
    if not np.isfinite(x.data).all():
        raise ValueError(f"{name} must not hold NaN or infinity")


class FastGRNNCell(Module):
    """One time step of FastGRNN, a gated recurrent cell with one gate.

    Kusupati, Singh, Bhatia, Kumar, Jain and Varma (2018), *FastGRNN: A Fast,
    Accurate, Stable and Tiny Kilobyte Sized Gated Recurrent Neural Network*,
    equations 6 and 7::

        z      = sigmoid(x @ W + h @ U + b_z)              # the gate
        cand   = tanh(x @ W + h @ U + b_h)
        h_new  = (s(zeta) * (1 - z) + s(nu)) * cand + z * h

    ``s`` is the logistic function, so the two trained numbers ``zeta`` and
    ``nu`` act in (0, 1). The gate and the candidate read the same ``W`` and
    ``U``. A cell thus has about one third of the parameters of a GRU of the
    same size. Use it when the model must be very small, for example a wake-word
    detector on a microcontroller.

    ``w_rank`` and ``u_rank`` replace ``W`` by ``W1 @ W2`` and ``U`` by
    ``U1 @ U2``, which pass through ``w_rank`` and ``u_rank`` numbers.

    Differences from the paper: the gate is always the logistic function (the
    paper also uses tanh), and the cell has no sparse training and no byte
    quantisation. The paper gives no initial values; they are those of the
    authors' EdgeML code: weights ``0.1 * N(0, 1)``, biases 1, ``zeta = 1`` and
    ``nu = -4`` before the logistic function.

    ``forward(x, h=None)`` takes ``(n, input_size)`` and ``(n, hidden_size)``
    and returns the next state ``(n, hidden_size)``. ``h=None`` is a zero state.
    """

    def __init__(self, input_size, hidden_size, w_rank=None, u_rank=None, rng=None):
        super().__init__()
        for name, rank in (("w_rank", w_rank), ("u_rank", u_rank)):
            if rank is not None and rank < 1:
                raise ValueError(f"{name} must be at least 1, got {rank}")
        rng = check_random_state(rng)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w_rank = w_rank
        self.u_rank = u_rank

        def weight(*shape):
            return Parameter(0.1 * rng.standard_normal(shape))

        if w_rank is None:
            self.W = weight(input_size, hidden_size)
        else:
            self.W1 = weight(input_size, w_rank)
            self.W2 = weight(w_rank, hidden_size)
        if u_rank is None:
            self.U = weight(hidden_size, hidden_size)
        else:
            self.U1 = weight(hidden_size, u_rank)
            self.U2 = weight(u_rank, hidden_size)
        self.b_z = Parameter(np.ones(hidden_size))
        self.b_h = Parameter(np.ones(hidden_size))
        self.zeta = Parameter(np.full(1, 1.0))
        self.nu = Parameter(np.full(1, -4.0))

    def forward(self, x, h=None):
        x = Tensor._wrap(x)
        _check_sizes(x, "x", (None, self.input_size))
        if h is None:
            h = Tensor.batch_zeros(x, self.hidden_size)
        else:
            h = Tensor._wrap(h)
            _check_sizes(h, "h", (len(x.data), self.hidden_size))
        return self._step(x, h)

    def _step(self, x, h):
        wx = x @ self.W if self.w_rank is None else (x @ self.W1) @ self.W2
        uh = h @ self.U if self.u_rank is None else (h @ self.U1) @ self.U2
        shared = wx + uh
        z = (shared + self.b_z).sigmoid()
        candidate = (shared + self.b_h).tanh()
        return (self.zeta.sigmoid() * (1.0 - z) + self.nu.sigmoid()) * candidate + z * h


class FastGRNN(_RecurrentBase):
    """FastGRNN over a sequence: a :class:`FastGRNNCell` at each time step.

    Kusupati et al. (2018). ``forward(x, h0=None, lengths=None, reverse=False)``
    takes ``(n, n_steps, input_size)`` and returns all states
    ``(n, n_steps, hidden_size)`` and the final state ``(n, hidden_size)``, with
    ``lengths`` and ``reverse`` as for :class:`~nupyml.nn.GRU`. The arguments
    and the limits are those of :class:`FastGRNNCell`, which is ``self.cell``.
    """

    def __init__(self, input_size, hidden_size, w_rank=None, u_rank=None, rng=None):
        # Not the base constructor: the weights belong to the cell.
        Module.__init__(self)
        self.hidden_size = hidden_size
        self.cell = FastGRNNCell(input_size, hidden_size, w_rank=w_rank, u_rank=u_rank, rng=rng)

    def _masked(self, x, lengths):
        x, live = super()._masked(x, lengths)
        # After the mask, so the values of the padded steps are not read.
        if not np.isfinite(x.data).all():
            raise ValueError("x must not hold NaN or infinity")
        return x, live

    def forward(self, x, h0=None, lengths=None, reverse=False):
        x = Tensor._wrap(x)
        # Before len(x.data) and before the mask, which both need this shape.
        if x.ndim != 3 or x.shape[1] == 0 or x.shape[2] != self.cell.input_size:
            raise ValueError(f"x must have shape (n, n_steps >= 1, {self.cell.input_size}), "
                             f"got {x.shape}")
        if h0 is not None:
            h0 = Tensor._wrap(h0)
            _check_sizes(h0, "h0", (len(x.data), self.hidden_size))
        return super().forward(x, h0, lengths, reverse)

    def _step(self, x, h, t, live):
        new = self.cell._step(x[:, t, :], h)
        return new if live is None else Tensor.where(live[:, None], new, h)


__all__ = ["FastGRNNCell", "FastGRNN"]
