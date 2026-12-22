"""The torch layers behind ``to_torch``. Only ``to_torch`` imports this module."""
import numpy as np
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .. import nn
from ..base import check_is_fitted
from ..sequence import HMMTagger
from ..sequence._base import ChainTagger, SequenceTagger as LinearTagger
from .linear_table import check_finite, to_linear_table

_EXACT_MAX = 2 ** 24  # float32 holds each integer up to here


def _set(parameter, value):
    with torch.no_grad():
        parameter.copy_(torch.from_numpy(np.array(value, dtype=np.float32)))


def _add_chain(twin, transitions, start, end):
    for name, value in (("transitions", transitions), ("start", start), ("end", end)):
        setattr(twin, name, torch.nn.Parameter(torch.tensor(np.asarray(value, np.float32))))


class TableTagger(torch.nn.Module):
    """A sum of one table row for each slot, plus the bias.

    The last row of the table is zero. ``-1`` and each id outside the table
    go to it.
    """

    def __init__(self, weights, bias):
        super().__init__()
        self.n_features, n_labels = weights.shape
        self.table = torch.nn.Embedding(self.n_features + 1, n_labels,
                                        padding_idx=self.n_features)
        _set(self.table.weight, np.vstack([weights, np.zeros((1, n_labels))]))
        self.bias = torch.nn.Parameter(torch.tensor(np.asarray(bias, np.float32)))

    def forward(self, ids):
        ids = torch.where((ids >= 0) & (ids < self.n_features), ids, self.n_features)
        return self.table(ids).sum(dim=-2) + self.bias


def _linear_tagger(tagger, exact):
    if exact:
        blob, row = to_linear_table(tagger)
        if row.get("local"):
            raise ValueError("a locally normalised chain has no integer form")
        if max(map(abs, row["bias"])) >= _EXACT_MAX:
            raise ValueError("a bias is 2^24 or more at the scale of the table, "
                             "and float32 does not hold it")
        weights = np.frombuffer(blob, "<i2").reshape(row["n_features"], row["n_labels"])
        bias = row["bias"]
        chain = [row[k] for k in ("transitions", "start", "end") if k in row]
    else:
        check_is_fitted(tagger, "n_labels_")
        check_finite(tagger)
        weights, bias = tagger.weights_, tagger.bias_
        chain = ([tagger.transitions_, tagger.start_, tagger.end_]
                 if isinstance(tagger, ChainTagger) else [])
    twin = TableTagger(weights, bias)
    if chain:
        _add_chain(twin, *chain)
        twin.local = tagger.local
    return twin


def _linear(layer):
    n_in, n_out = layer.weight.shape
    twin = torch.nn.Linear(n_in, n_out, bias=layer.bias is not None)
    _set(twin.weight, layer.weight.data.T)
    if layer.bias is not None:
        _set(twin.bias, layer.bias.data)
    return twin


def _embedding(layer):
    twin = torch.nn.Embedding(*layer.weight.shape)
    _set(twin.weight, layer.weight.data)
    return twin


def _conv2d(layer):
    n_out, n_in, *kernel = layer.weight.shape
    twin = torch.nn.Conv2d(n_in, n_out, tuple(kernel), stride=layer.stride,
                           padding=layer.padding, bias=layer.bias is not None)
    _set(twin.weight, layer.weight.data)
    if layer.bias is not None:
        _set(twin.bias, layer.bias.data)
    return twin


def _batch_norm(cls, layer):
    twin = cls(len(layer.running_mean), eps=layer.eps, momentum=layer.momentum)
    _set(twin.weight, layer.weight.data)
    _set(twin.bias, layer.bias.data)
    _set(twin.running_mean, layer.running_mean)
    _set(twin.running_var, layer.running_var)
    return twin


def _layer_norm(layer):
    twin = torch.nn.LayerNorm(layer.weight.shape, eps=layer.eps)
    _set(twin.weight, layer.weight.data)
    _set(twin.bias, layer.bias.data)
    return twin


# Keyed by the exact class: a subclass can have another forward.
_LAYERS = {
    nn.Sequential: lambda m: torch.nn.Sequential(*map(_feed_forward, m.layers)),
    nn.Linear: _linear,
    nn.Embedding: _embedding,
    nn.Conv2d: _conv2d,
    nn.BatchNorm1d: lambda m: _batch_norm(torch.nn.BatchNorm1d, m),
    nn.BatchNorm2d: lambda m: _batch_norm(torch.nn.BatchNorm2d, m),
    nn.LayerNorm: _layer_norm,
    nn.MaxPool2d: lambda m: torch.nn.MaxPool2d(m.kernel_size, m.stride),
    nn.AvgPool2d: lambda m: torch.nn.AvgPool2d(m.kernel_size, m.stride),
    nn.Dropout: lambda m: torch.nn.Dropout(m.p),
    nn.Flatten: lambda m: torch.nn.Flatten(),
    nn.ReLU: lambda m: torch.nn.ReLU(),
    nn.LeakyReLU: lambda m: torch.nn.LeakyReLU(m.negative_slope),
    nn.GELU: lambda m: torch.nn.GELU(approximate="tanh"),
    nn.Tanh: lambda m: torch.nn.Tanh(),
    nn.Sigmoid: lambda m: torch.nn.Sigmoid(),
    nn.Softmax: lambda m: torch.nn.Softmax(dim=m.axis),
    nn.SiLU: lambda m: torch.nn.SiLU(),
    nn.Mish: lambda m: torch.nn.Mish(),
    nn.ELU: lambda m: torch.nn.ELU(m.alpha),
    nn.SELU: lambda m: torch.nn.SELU(),
    nn.Softplus: lambda m: torch.nn.Softplus(),
}


def _feed_forward(layer):
    if type(layer) not in _LAYERS:
        raise TypeError(f"to_torch has no twin for {type(layer).__name__}")
    return _LAYERS[type(layer)](layer)


def _recurrent(layer):
    """One ``Bidirectional`` layer as a bidirectional torch cell.

    The gate order of the nupyml weights is the order of torch. nupyml has one
    bias for each gate, so the second bias of torch stays zero.
    """
    cls = {nn.LSTM: torch.nn.LSTM, nn.GRU: torch.nn.GRU, nn.RNN: torch.nn.RNN}[type(layer.fwd)]
    twin = cls(layer.fwd.W_ih.shape[0], layer.hidden_size, batch_first=True, bidirectional=True)
    for cell, suffix in ((layer.fwd, "l0"), (layer.bwd, "l0_reverse")):
        _set(getattr(twin, f"weight_ih_{suffix}"), cell.W_ih.data.T)
        _set(getattr(twin, f"weight_hh_{suffix}"), cell.W_hh.data.T)
        _set(getattr(twin, f"bias_ih_{suffix}"), cell.b.data)
        hidden_bias = getattr(twin, f"bias_hh_{suffix}")
        _set(hidden_bias, np.zeros(hidden_bias.shape))
        hidden_bias.requires_grad_(False)
    return twin


class NeuralTagger(torch.nn.Module):
    """The twin of ``nupyml.nn.SequenceTagger``; ``forward`` gives the emissions."""

    def __init__(self, source):
        super().__init__()
        self.embedding = _embedding(source.embedding)
        self.char_embedding = None
        if source.char_embedding is not None:
            self.char_kernel = source.char_kernel
            self.char_embedding = _embedding(source.char_embedding)
            self.char_conv = _linear(source.char_conv)
        self.layers = torch.nn.ModuleList(map(_recurrent, source.layers))
        self.dropout = torch.nn.Dropout(source.dropout.p)
        self.output = _linear(source.output)
        if source.crf is not None:
            _add_chain(self, source.crf.transitions.data, source.crf.start.data,
                       source.crf.end.data)

    def char_features(self, chars):
        real = (chars != 0).unsqueeze(-1).to(self.char_conv.weight.dtype)
        side = self.char_kernel // 2
        x = torch.nn.functional.pad(self.char_embedding(chars) * real, (0, 0, side, side))
        n_chars = chars.shape[2]
        windows = torch.cat([x[:, :, k:k + n_chars] for k in range(self.char_kernel)], dim=3)
        return (torch.relu(self.char_conv(windows)) * real).amax(dim=2)

    def forward(self, words, chars=None, lengths=None):
        x = self.embedding(words)
        if chars is not None:
            x = torch.cat([x, self.char_features(chars)], dim=2)
        x = self.dropout(x)
        for layer in self.layers:
            if lengths is None:
                x = layer(x)[0]
            else:
                packed = pack_padded_sequence(x, torch.as_tensor(lengths).cpu(),
                                              batch_first=True, enforce_sorted=False)
                x = pad_packed_sequence(layer(packed)[0], batch_first=True,
                                        total_length=words.shape[1])[0]
            x = self.dropout(x)
        return self.output(x)


def build(obj, exact):
    if isinstance(obj, HMMTagger):
        raise TypeError("to_torch has no twin for HMMTagger: its emission is not a sum of rows")
    if isinstance(obj, LinearTagger):
        return _linear_tagger(obj, exact)
    if exact:
        raise TypeError(f"exact=True is for a linear tagger, not {type(obj).__name__}")
    if isinstance(obj, nn.SequenceTagger):
        return NeuralTagger(obj)
    return _feed_forward(obj)
