"""The NTM's successor: memory it can ALLOCATE and free (Graves et al., 2016)."""
import numpy as np
from ..autograd import Tensor
from ..autograd import functional as F
from ..utils import check_random_state
from .module import Module
from .autoregressive import _softplus
from .layers import Linear


def _allocation(usage):
    """Write weights (B, n_slots) that fill the free slots, the least used one first.

    With the slots in the order of their usage, a slot gets the part of the write that
    the slots before it had no room for: ``(1 - u[j]) * u[0] * ... * u[j - 1]``.
    """
    rows = np.arange(usage.shape[0])[:, None]
    order = np.argsort(usage.data, axis=1, kind="stable")
    u = 1e-6 + (1 - 1e-6) * usage[rows, order]           # log needs a value above 0
    before = np.triu(np.ones((usage.shape[1],) * 2, dtype=usage.dtype), 1)
    allocated = (1 - u) * (u.log() @ Tensor(before)).exp()
    return allocated[rows, np.argsort(order, axis=1)]


class DifferentiableNeuralComputer(Module):
    """The NTM's successor: memory it can ALLOCATE and free (Graves et al., 2016).

    The Neural Turing Machine could read and write an external memory but had no
    principled way to find FREE space or track the order it wrote things. At each
    step the controller of the Differentiable Neural Computer decides:

    * WRITE. The write gate says how much to write, and can be 0. The allocation gate
      chooses between a free slot and the slot whose content is like the write key.
    * FREE. ``usage`` grows where a slot is written. The free gate lowers it where the
      last step read, so that a slot that is done can be written again.
    * READ. Three read modes choose between the slot whose content is like the read
      key, the slot written just AFTER the one read last, and the one written just
      BEFORE it. The last two follow the temporal link matrix, ``link[i, j]``: the
      degree to which slot ``i`` was written right after slot ``j``.

    Every part is differentiable, so the network learns when to store, find, replay
    and forget. This one has a feed-forward controller, one write head and one read
    head.

    ``addressing="ring"`` has none of these decisions: each step writes, to the slots
    in turn, and reads by content only. A weights file without ``control`` and
    ``write_key`` loads only into a network with this setting.
    """

    addressing = "ring"       # for a pickle that was made before the parameter existed

    def __init__(self, n_slots=16, slot_dim=8, input_dim=8, controller_dim=64,
                 rng=None, addressing="dynamic"):
        super().__init__()
        if addressing not in ("dynamic", "ring"):
            raise ValueError(f"addressing must be 'dynamic' or 'ring', not {addressing!r}")
        r = check_random_state(rng)
        self.n_slots, self.slot_dim = n_slots, slot_dim
        self.addressing = addressing
        self.controller = Linear(input_dim + slot_dim, controller_dim, rng=r)
        self.key = Linear(controller_dim, slot_dim, rng=r)
        self.write = Linear(controller_dim, slot_dim, rng=r)
        self.erase = Linear(controller_dim, slot_dim, rng=r)
        self.out = Linear(controller_dim + slot_dim, input_dim, rng=r)
        if addressing == "dynamic":
            self.write_key = Linear(controller_dim, slot_dim, rng=r)
            # read and write strength; free, allocation and write gate; 3 read modes
            self.control = Linear(controller_dim, 8, rng=r)

    def load_state_dict(self, state):
        if self.addressing == "dynamic" and "control.weight" not in state:
            raise KeyError("these weights have no gates and no write key, so they belong to "
                           "addressing='ring': create the module with addressing='ring'")
        super().load_state_dict(state)

    def forward(self, sequence):
        """Run over a list of inputs (B, input_dim). Returns the list of outputs."""
        sequence = [Tensor._wrap(x) for x in sequence]
        step = self._dynamic_step if self.addressing == "dynamic" else self._ring_step
        read = Tensor(np.zeros((sequence[0].shape[0], self.slot_dim), sequence[0].dtype))
        state, outputs = None, []
        for x in sequence:
            h = self.controller(Tensor.concatenate([x, read], axis=1)).tanh()
            read, state = step(h, state)
            outputs.append(self.out(Tensor.concatenate([h, read], axis=1)))
        return outputs

    def _dynamic_step(self, h, state):
        B, N, D = h.shape[0], self.n_slots, self.slot_dim
        if state is None:
            memory = Tensor(np.full((B, N, D), 1e-3, h.dtype))
            link = Tensor(np.zeros((B, N, N), h.dtype))
            usage, precedence, w_write, w_read = (
                Tensor(np.zeros((B, N), h.dtype)) for _ in range(4))
        else:
            memory, link, usage, precedence, w_write, w_read = state

        control = self.control(h)
        strengths = 1 + _softplus(control[:, 0:2])
        gates = control[:, 2:5].sigmoid()
        free, allocate, write = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]
        modes = F.softmax(control[:, 5:8], axis=1)

        usage = (usage + w_write - usage * w_write) * (1 - free * w_read)
        by_content = F.softmax(strengths[:, 1:2] * F.pairwise_cosine(
            self.write_key(h).reshape(B, 1, D), memory).reshape(B, N), axis=1)
        w_write = write * (allocate * _allocation(usage) + (1 - allocate) * by_content)

        column, row = w_write.reshape(B, N, 1), w_write.reshape(B, 1, N)
        memory = memory * (1 - column * self.erase(h).sigmoid().reshape(B, 1, D)) \
            + column * self.write(h).reshape(B, 1, D)
        link = (1 - column - row) * link + column * precedence.reshape(B, 1, N)
        link = link * Tensor(1 - np.eye(N, dtype=h.dtype))       # no slot follows itself
        precedence = (1 - w_write.sum(axis=1, keepdims=True)) * precedence + w_write

        by_content = F.softmax(strengths[:, 0:1] * F.pairwise_cosine(
            self.key(h).reshape(B, 1, D), memory).reshape(B, N), axis=1)
        last = w_read.reshape(B, 1, N)
        backward = (last @ link).reshape(B, N)
        forward = (last @ link.transpose(0, 2, 1)).reshape(B, N)
        w_read = modes[:, 0:1] * backward + modes[:, 1:2] * by_content + modes[:, 2:3] * forward
        read = (w_read.reshape(B, 1, N) @ memory).reshape(B, D)
        return read, (memory, link, usage, precedence, w_write, w_read)

    def _ring_step(self, h, state):
        B, N, D = h.shape[0], self.n_slots, self.slot_dim
        memory, slot = state or (Tensor(np.full((B, N, D), 1e-3, h.dtype)), 0)
        w_write = np.zeros((1, N, 1), h.dtype)
        w_write[0, slot] = 1
        w_write = Tensor(w_write)
        memory = memory * (1 - w_write * self.erase(h).sigmoid().reshape(B, 1, D)) \
            + w_write * self.write(h).tanh().reshape(B, 1, D)
        w_read = F.softmax(F.pairwise_cosine(
            self.key(h).reshape(B, 1, D), memory), axis=2)
        return (w_read @ memory).reshape(B, D), (memory, (slot + 1) % N)


__all__ = ["DifferentiableNeuralComputer"]
