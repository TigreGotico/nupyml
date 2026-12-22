"""BiLSTM-CRF tagger with a character CNN (Lample et al., 2016; Ma and Hovy, 2016)."""
import numpy as np

from ..autograd import Tensor, functional as F, no_grad
from ..utils import check_random_state
from .bidirectional import Bidirectional
from .crf import CRF
from .layers import Dropout, Embedding, Linear
from .losses import CrossEntropyLoss
from .module import Module, ModuleList
from .recurrent import length_mask


class SequenceTagger(Module):
    """One label for each token: embedding, BiLSTM or BiGRU stack, linear, CRF.

    Parameters
    ----------
    num_words, num_labels : size of the word table and of the label set.
    embed_dim : width of the word embedding.
    hidden_size : width of each direction of each recurrent layer.
    num_layers : number of bidirectional layers.
    cell : ``"lstm"``, ``"gru"`` or ``"rnn"``.
    num_chars : size of the character table; ``None`` builds no character CNN.
    char_dim, char_filters, char_kernel : width of the character embedding,
        number of filters, and characters that one filter reads (odd).
    dropout : rate on the embeddings and on the output of each layer.
    crf : decode whole sentences with a ``CRF``; False takes the best label of
        each token.

    A batch is padded on the right. ``words`` is ``(N, T)`` ids, ``chars`` is
    ``(N, T, C)`` ids with 0 after the last character of a word, and
    ``lengths`` gives the number of tokens of each sentence.

    ``forward`` gives the emissions ``(N, T, num_labels)``, ``loss`` a scalar to
    train on, and ``predict`` a list with one label array for each sentence.
    """

    def __init__(self, num_words, num_labels, embed_dim=64, hidden_size=64, num_layers=1,
                 cell="lstm", num_chars=None, char_dim=16, char_filters=32, char_kernel=3,
                 dropout=0.0, crf=True, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        self.embedding = Embedding(num_words, embed_dim, rng=rng)
        width = embed_dim
        self.char_embedding = None
        if num_chars is not None:
            if char_kernel % 2 == 0:
                raise ValueError(f"char_kernel must be odd, not {char_kernel}")
            self.char_kernel = char_kernel
            self.char_embedding = Embedding(num_chars, char_dim, rng=rng)
            self.char_conv = Linear(char_kernel * char_dim, char_filters, rng=rng)
            width += char_filters
        self.layers = ModuleList([
            Bidirectional(width if i == 0 else 2 * hidden_size, hidden_size, cell=cell, rng=rng)
            for i in range(num_layers)])
        self.dropout = Dropout(dropout, rng=rng)
        self.output = Linear(2 * hidden_size, num_labels, rng=rng)
        self.crf = CRF(num_labels) if crf else None

    def char_features(self, chars):
        """``(N, T, char_filters)``: the largest response of each filter in each word.

        A convolution is a linear layer on each window of characters. The mask
        is a table lookup, so that the export can trace it, and it makes the
        features of a word equal for any amount of padding.
        """
        is_real = np.ones((self.char_embedding.weight.shape[0], 1),
                          dtype=self.char_embedding.weight.dtype)
        is_real[0] = 0.0
        # requires_grad puts the lookup on the tape; the table is not a parameter.
        real = F.embedding(chars, Tensor(is_real, requires_grad=True))
        side = self.char_kernel // 2
        n_chars = real.shape[2]
        x = (self.char_embedding(chars) * real).pad([(0, 0), (0, 0), (side, side), (0, 0)])
        windows = Tensor.concatenate([x[:, :, k:k + n_chars] for k in range(self.char_kernel)],
                                     axis=3)
        return (self.char_conv(windows).relu() * real).max(axis=2)

    def forward(self, words, chars=None, lengths=None):
        if (chars is None) != (self.char_embedding is None):
            raise ValueError("give chars when, and only when, num_chars is set")
        ids, size = np.asarray(words), len(self.embedding.weight.data)
        outside = ids[(ids < 0) | (ids >= size)]
        if outside.size:
            raise ValueError(f"word id {outside[0]} is not from 0 to {size - 1}")
        x = self.embedding(words)
        if chars is not None:
            x = Tensor.concatenate([x, self.char_features(chars)], axis=2)
        x = self.dropout(x)
        for layer in self.layers:
            x = self.dropout(layer(x, lengths=lengths))
        return self.output(x)

    def loss(self, words, labels, chars=None, lengths=None):
        """CRF negative log-likelihood, the mean over the sentences.

        Without a CRF it is the cross-entropy, the mean over the tokens.
        """
        emissions = self.forward(words, chars, lengths)
        if self.crf is not None:
            return self.crf(emissions, labels, lengths)
        live = length_mask(lengths, *emissions.shape[:2])
        return CrossEntropyLoss()(emissions[live], np.asarray(labels)[live])

    def predict(self, words, chars=None, lengths=None):
        """The labels of each sentence. Call ``eval()`` first when ``dropout`` is set."""
        with no_grad():
            emissions = self.forward(words, chars, lengths)
        if self.crf is not None:
            return self.crf.decode(emissions, lengths)
        live = length_mask(lengths, *emissions.shape[:2])
        return [scores[real].argmax(axis=1) for scores, real in zip(emissions.data, live)]


__all__ = ["SequenceTagger"]
