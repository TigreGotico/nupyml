"""Read a sequence BOTH ways and combine (Schuster & Paliwal, 1997)."""
from ..autograd import Tensor
from ..utils import check_random_state
from .module import Module
from .recurrent import LSTM, GRU, RNN


class Bidirectional(Module):
    """Read a sequence BOTH ways and combine (Schuster & Paliwal, 1997).

    A plain LSTM only knows the past when it labels a token -- but for tagging,
    named-entity recognition or any task where later words disambiguate earlier
    ones, the FUTURE matters too. A bidirectional wrapper runs one recurrent cell
    left-to-right and an independent copy right-to-left, then concatenates their
    per-step outputs, so every position's representation summarises the whole
    sequence around it. This is the ``BiLSTM`` (or BiGRU) at the heart of most
    pre-transformer sequence models. Wraps any cell; output width is ``2 *
    hidden_size``. ``lengths`` gives the real steps of each sequence in a batch
    padded on the right, so that the right-to-left cell starts at the last real
    step.
    """

    def __init__(self, input_size, hidden_size, cell="lstm", rng=None):
        super().__init__()
        r = check_random_state(rng)
        cls = {"lstm": LSTM, "gru": GRU, "rnn": RNN}[cell]
        self.fwd = cls(input_size, hidden_size, rng=r)
        self.bwd = cls(input_size, hidden_size, rng=r)
        self.hidden_size = hidden_size

    def forward(self, x, lengths=None):
        left_to_right, _ = self.fwd(x, lengths=lengths)
        right_to_left, _ = self.bwd(x, lengths=lengths, reverse=True)
        return Tensor.concatenate([left_to_right, right_to_left], axis=2)


__all__ = ["Bidirectional"]
