"""Recurrent layers: carrying state along a sequence.

THE IDEA
--------
Process a sequence one step at a time, keeping a hidden state that summarises
everything seen so far::

    h_t = f(x_t, h_{t-1})

The SAME weights are applied at every step -- the recurrent analogue of a
convolution's weight sharing across space. So an RNN handles any sequence
length with a fixed parameter count.

THE VANISHING GRADIENT, AND WHY GATES EXIST
-------------------------------------------
Backpropagating through T steps multiplies by the recurrent matrix T times. Any
repeated multiplication is exponential: factors below 1 vanish, above 1 explode.
A plain ``RNN`` therefore cannot learn dependencies more than ~10 steps apart --
the gradient from step 100 reaches step 1 as approximately zero. Exploding
gradients are the loud failure and are fixed by ``clip_grad_norm``; vanishing
gradients are the silent one, and no clipping helps.

``LSTM`` and ``GRU`` solve it by making the state's default behaviour PERSIST
rather than transform. The LSTM's cell state is updated by ADDITION, not
multiplication by a weight matrix, so there is a path along which the gradient
flows unchanged -- exactly the trick a residual connection uses. Gates then
learn when to write to that path, when to erase it, and when to read from it.

WHEN TO USE THESE AT ALL
------------------------
Attention (``nupyml.nn.attention``) connects distant positions in one hop and
parallelises across the sequence, which is why transformers replaced RNNs for
most tasks. RNNs keep two advantages: cost linear rather than quadratic in
length, and O(1) state for streaming -- a transformer must re-read its whole
context.
"""
import numpy as np

from ..autograd import Tensor
from ..utils import check_random_state, sigmoid
from .module import Module, Parameter
from . import init


def length_mask(lengths, n_sequences, n_steps):
    """Bool ``(n_sequences, n_steps)``: True at the real steps; ``None`` means no padding."""
    if lengths is None:
        return np.ones((n_sequences, n_steps), dtype=bool)
    lengths = np.asarray(lengths)
    if (lengths.shape != (n_sequences,) or lengths.dtype.kind not in "iu"
            or lengths.min() < 1 or lengths.max() > n_steps):
        raise ValueError(f"lengths must hold {n_sequences} integers from 1 to {n_steps}")
    return np.arange(n_steps) < lengths[:, None]


def _or_zero(live, x):
    """``x`` with zeros at the padded steps."""
    return Tensor.where(live[:, :, None], x, np.zeros((), dtype=x.dtype))


class _RecurrentBase(Module):
    """Processes (N, T, D) input, returns (all hidden states, final state).

    ``forward(x, state, lengths, reverse)``: ``lengths`` gives the number of
    real steps of each sequence in a batch padded on the right. The outputs of
    the padded steps are 0, and the final state is the state at the last real
    step. ``reverse=True`` reads from the last real step to the first; the
    outputs keep the order of the input.
    """

    def __init__(self, input_size, hidden_size, n_gates, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        g = n_gates
        self.hidden_size = hidden_size
        self.W_ih = Parameter(init.xavier_uniform((input_size, g * hidden_size), rng))
        self.W_hh = Parameter(init.xavier_uniform((hidden_size, g * hidden_size), rng))
        self.b = Parameter(np.zeros(g * hidden_size))

    def _masked(self, x, lengths):
        """The input with zeros at the padded steps, and the mask of the real steps."""
        x = Tensor._wrap(x)
        if lengths is None:
            return x, None
        live = length_mask(lengths, *x.shape[:2])
        return _or_zero(live, x), live

    def _unroll(self, x, state, live, reverse):
        """All states ``(N, T, S)`` and the final state; a padded step keeps the state."""
        n_steps = x.shape[1]
        states = [None] * n_steps
        for t in range(n_steps - 1, -1, -1) if reverse else range(n_steps):
            state = self._step(x, state, t, None if live is None else live[:, t])
            states[t] = state
        return Tensor.stack(states, axis=1), state

    def forward(self, x, h0=None, lengths=None, reverse=False):
        x, live = self._masked(x, lengths)
        # The tape sees the batch size, not the values of x.
        h = h0 if h0 is not None else Tensor.batch_zeros(x, self.hidden_size)
        out, h = self._unroll(x, h, live, reverse)
        return out if live is None else _or_zero(live, out), h


class RNN(_RecurrentBase):
    """The plain recurrent layer: ``h = tanh(x @ W_ih + h @ W_hh + b)``.

    The simplest thing that could work, and instructive precisely because of how
    it fails. The state is REPLACED at every step by a matrix product squashed
    through tanh, so information must survive repeated multiplication to persist
    -- and tanh's derivative is at most 1, usually much less, which makes the
    decay through time essentially inevitable.

    Fine for short sequences. For anything longer, use ``GRU`` or ``LSTM``.
    """

    def __init__(self, input_size, hidden_size, rng=None):
        super().__init__(input_size, hidden_size, n_gates=1, rng=rng)

    def _step(self, x, h, t, live):
        new = (x[:, t, :] @ self.W_ih + h @ self.W_hh + self.b).tanh()
        return new if live is None else Tensor.where(live[:, None], new, h)


class GRU(_RecurrentBase):
    """Gated Recurrent Unit: the LSTM's idea with two gates instead of three.

    * **update gate** ``z`` -- how much of the old state to keep versus replace.
      This is the key one: the new state is ``(1-z)*candidate + z*h_old``, an
      interpolation. With ``z`` near 1 the state is copied through unchanged and
      the gradient passes intact, which is how long-range memory survives.
    * **reset gate** ``r`` -- how much of the old state the candidate is even
      allowed to see, letting the unit drop context that has become irrelevant.

    No separate cell state: the GRU keeps one vector where the LSTM keeps two,
    so it has fewer parameters and trains faster. In practice the two perform
    comparably, and which wins is task-dependent.
    """

    def __init__(self, input_size, hidden_size, rng=None):
        super().__init__(input_size, hidden_size, n_gates=3, rng=rng)

    def _step(self, x, h, t, live):
        H = self.hidden_size
        gi = x[:, t, :] @ self.W_ih + self.b
        gh = h @ self.W_hh
        r = (gi[:, :H] + gh[:, :H]).sigmoid()
        z = (gi[:, H:2 * H] + gh[:, H:2 * H]).sigmoid()
        nout = (gi[:, 2 * H:] + r * gh[:, 2 * H:]).tanh()
        new = (1.0 - z) * nout + z * h
        return new if live is None else Tensor.where(live[:, None], new, h)


def _lstm_step(drive, state, weight, t, live):
    """One LSTM time step as one tape node: ``[h, c]`` before to ``[h, c]`` after.

    ``drive`` is ``(N, T, 4H)``, the part of the gate inputs that comes from
    ``x``. It must be a tensor that only these steps read, because the VJP adds
    the gradient of step ``t`` in place. A new array for each step would make
    the backward pass quadratic in the sequence length.
    """
    H = weight.data.shape[0]
    h, c = state.data[:, :H], state.data[:, H:]
    gates = drive.data[:, t] + h @ weight.data
    i, f, o = (sigmoid(gates[:, k * H:(k + 1) * H]) for k in (0, 1, 3))
    g = np.tanh(gates[:, 2 * H:3 * H])
    cell = f * c + i * g
    squashed = np.tanh(cell)
    out = np.concatenate([o * squashed, cell], axis=1)
    if live is not None:
        live = live[:, None]
        out = np.where(live, out, state.data)

    def backward(grad):
        d_out = grad if live is None else grad * live
        dh = d_out[:, :H]
        dc = d_out[:, H:] + dh * o * (1 - squashed ** 2)
        d_gates = np.concatenate([dc * g * i * (1 - i), dc * c * f * (1 - f),
                                  dc * i * (1 - g ** 2), dh * squashed * o * (1 - o)], axis=1)
        if drive.requires_grad:
            if drive.grad is None:
                drive.grad = np.zeros_like(drive.data)
            # One sequence against a batch of states is one row of ``drive``.
            drive.grad[:, t] += d_gates if len(drive.data) == len(d_gates) else d_gates.sum(axis=0)
        if weight.requires_grad:
            weight._accumulate(h.T @ d_gates)
        if state.requires_grad:
            d_state = np.concatenate([d_gates @ weight.data.T, dc * f], axis=1)
            state._accumulate(d_state if live is None else d_state + grad * ~live)

    return Tensor._make(out, (drive, state, weight), backward, "lstm_step",
                        {"step": t, "live": live})


class LSTM(_RecurrentBase):
    """Long Short-Term Memory: a protected cell state, controlled by gates.

    Two states are carried, and the split is the whole design:

    * ``c`` -- the CELL state, long-term memory. Updated only by
      ``c = f*c + i*g``: scaling and addition, never a matrix multiply. That
      makes it a near-uninterrupted highway along which gradients flow without
      the repeated multiplication that kills a plain RNN.
    * ``h`` -- the HIDDEN state, what the outside world sees, read out of ``c``
      through a gate.

    Three gates decide the traffic on that highway, each a sigmoid in [0, 1]:

    * **forget** ``f`` -- how much of the cell to erase. With ``f`` near 1 a
      memory persists indefinitely; near 0 it is wiped.
    * **input** ``i`` -- how much of the new candidate to write.
    * **output** ``o`` -- how much of the cell to expose as ``h``. The cell can
      hold something without acting on it yet.

    All four gate pre-activations are computed in ONE matmul and then sliced,
    which is why ``n_gates=4`` sizes the weights: one large matrix product is far
    faster than four small ones.

    One time step is one node on the tape, with a hand-written VJP
    (``_lstm_step``). The same step from ``Tensor`` operations is about 20 nodes.
    """

    def __init__(self, input_size, hidden_size, rng=None):
        super().__init__(input_size, hidden_size, n_gates=4, rng=rng)

    def _step(self, drive, state, t, live):
        return _lstm_step(drive, state, self.W_hh, t, live)

    def forward(self, x, state=None, lengths=None, reverse=False):
        H = self.hidden_size
        x, live = self._masked(x, lengths)
        start = (Tensor.batch_zeros(x, 2 * H) if state is None
                 else Tensor.concatenate([Tensor.batch_zeros(x, H) + s for s in state], axis=1))
        states, last = self._unroll(x @ self.W_ih + self.b, start, live, reverse)
        out = states[:, :, :H]
        return out if live is None else _or_zero(live, out), (last[:, :H], last[:, H:])


__all__ = ["RNN", "GRU", "LSTM"]
