"""A linear-chain CRF as a layer (Lafferty et al., 2001; Lample et al., 2016)."""
import numpy as np

from ..autograd import Tensor
from ..sequence import _chain
from ..sequence.crf import negative_log_likelihood
from .module import Module, Parameter
from .recurrent import length_mask


class CRF(Module):
    """Scores whole label paths on top of the emissions of a network.

    A softmax at each token picks each label alone, so it can give a pair of
    neighbours that never occurs. The CRF adds a score for each pair and
    normalises over all paths of the sentence. The score of a path is
    ``start[y_0] + sum(emissions) + sum(transitions[y_t, y_t+1]) + end[y_last]``.

    ``forward(emissions, labels, lengths)`` is the negative log-likelihood of
    the label paths: the mean over the sentences, or their sum with
    ``reduction="sum"``. ``emissions`` is ``(N, T, num_labels)`` and ``labels``
    is ``(N, T)``. ``lengths`` gives the real tokens of each sentence in a batch
    padded on the right; padded emissions and labels are not read.
    ``decode(emissions, lengths)`` gives the best path of each sentence.

    The gradient is the expected minus the observed counts, from the
    forward-backward pass of ``nupyml.sequence``. It is one node on the tape.
    """

    def __init__(self, num_labels, reduction="mean"):
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', not {reduction!r}")
        self.reduction = reduction
        self.transitions = Parameter(np.zeros((num_labels, num_labels)))  # row = label before
        self.start = Parameter(np.zeros(num_labels))
        self.end = Parameter(np.zeros(num_labels))

    def _chain_input(self, emissions, lengths):
        """The mask of the real tokens, the lengths and the float64 scores."""
        live = length_mask(lengths, *emissions.shape[:2])
        chain = [p.data.astype(np.float64) for p in (self.transitions, self.start, self.end)]
        return live, live.sum(axis=1), emissions.data[live].astype(np.float64), chain

    def forward(self, emissions, labels, lengths=None):
        emissions = Tensor._wrap(emissions)
        live, lengths, scores, chain = self._chain_input(emissions, lengths)
        labels = np.asarray(labels)[live]
        n_labels = self.start.shape[0]
        if labels.min() < 0 or labels.max() >= n_labels:
            raise ValueError(f"each label must be from 0 to {n_labels - 1}")
        weight = np.full(len(lengths), 1.0 / len(lengths) if self.reduction == "mean" else 1.0)
        loss, d_scores, *d_chain = negative_log_likelihood(
            scores, lengths, labels, np.repeat(weight, lengths), weight, *chain)
        parents = (emissions, self.transitions, self.start, self.end)

        def backward(g):
            d_emissions = np.zeros_like(emissions.data)
            d_emissions[live] = d_scores
            for parent, gradient in zip(parents, (d_emissions, *d_chain)):
                if parent.requires_grad:
                    parent._accumulate(g * gradient)

        return Tensor._make(np.asarray(loss, dtype=emissions.dtype), parents, backward, "crf")

    def decode(self, emissions, lengths=None):
        """The best label path of each sentence: a list of int arrays."""
        _, lengths, scores, chain = self._chain_input(Tensor._wrap(emissions), lengths)
        return _chain.viterbi(scores, lengths, *chain)


__all__ = ["CRF"]
