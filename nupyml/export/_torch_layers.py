"""The torch layers behind ``to_torch``. Only ``to_torch`` imports this module."""
import numpy as np
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .. import nn
from ..base import check_is_fitted
from ..sequence import MEMM, HashedLinearTagger, LinearChainCRF, StructuredPerceptron
from ..sequence._base import ChainTagger
from .linear_table import check_finite, to_linear_table

_EXACT_MAX = 2 ** 24  # float32 holds each integer up to here
_LINEAR_TAGGERS = (HashedLinearTagger, StructuredPerceptron, LinearChainCRF, MEMM)


def _no_twin(obj, detail=""):
    return TypeError(f"to_torch has no twin for {type(obj).__name__}{detail}")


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
        chain = [row[k] for k in ("transitions", "start", "end") if k in row]
        if any(np.abs(part).max() >= _EXACT_MAX for part in [row["bias"], *chain]):
            raise ValueError("a bias or chain value is 2^24 or more at the scale of the "
                             "table, and float32 does not hold it")
        weights = np.frombuffer(blob, "<i2").reshape(row["n_features"], row["n_labels"])
        bias = row["bias"]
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


class _BatchNorm(torch.nn.Module):
    """Batch normalisation as nupyml computes it, in train and in eval mode.

    ``torch.nn.BatchNorm1d`` keeps the unbiased variance in ``running_var``
    and takes axis 1 for the channels. nupyml keeps the biased variance, and
    ``BatchNorm1d`` takes the last axis.
    """

    def __init__(self, layer, axes, view):
        super().__init__()
        self.eps, self.momentum = layer.eps, layer.momentum
        self.axes, self.view = axes, view
        for name in ("weight", "bias"):
            value = np.array(getattr(layer, name).data, np.float32)
            setattr(self, name, torch.nn.Parameter(torch.from_numpy(value)))
        for name in layer.buffers:
            self.register_buffer(name, torch.from_numpy(np.array(getattr(layer, name), np.float32)))

    def forward(self, x):
        if self.training:
            mean = x.mean(self.axes)
            var = x.var(self.axes, correction=0)
            keep = 1 - self.momentum
            self.running_mean = keep * self.running_mean + self.momentum * mean.detach()
            self.running_var = keep * self.running_var + self.momentum * var.detach()
        else:
            mean, var = self.running_mean, self.running_var
        if self.view:
            mean, var, weight, bias = (part.reshape(self.view) for part in
                                       (mean, var, self.weight, self.bias))
        else:
            weight, bias = self.weight, self.bias
        return (x - mean) / torch.sqrt(var + self.eps) * weight + bias


def _layer_norm(layer):
    twin = torch.nn.LayerNorm(layer.weight.shape, eps=layer.eps)
    _set(twin.weight, layer.weight.data)
    _set(twin.bias, layer.bias.data)
    return twin


def _softmax(layer):
    if not isinstance(layer.axis, (int, np.integer)):
        raise _no_twin(layer, f" with axis={layer.axis}")
    return torch.nn.Softmax(dim=int(layer.axis))


# Keyed by the exact class: a subclass can have another forward.
_LAYERS = {
    nn.Linear: _linear,
    nn.Embedding: _embedding,
    nn.Conv2d: _conv2d,
    nn.BatchNorm1d: lambda m: _BatchNorm(m, 0, None),
    nn.BatchNorm2d: lambda m: _BatchNorm(m, (0, 2, 3), (1, -1, 1, 1)),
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
    nn.Softmax: _softmax,
    nn.SiLU: lambda m: torch.nn.SiLU(),
    nn.Mish: lambda m: torch.nn.Mish(),
    nn.ELU: lambda m: torch.nn.ELU(m.alpha),
    nn.SELU: lambda m: torch.nn.SELU(),
    nn.Softplus: lambda m: torch.nn.Softplus(),
}


def _feed_forward(layer, twins):
    """The twin of a layer; ``twins`` keeps a layer that occurs twice as one."""
    if id(layer) not in twins:
        if type(layer) is nn.Sequential:
            twins[id(layer)] = torch.nn.Sequential(
                *(_feed_forward(child, twins) for child in layer.layers))
        elif type(layer) in _LAYERS:
            twins[id(layer)] = _LAYERS[type(layer)](layer)
        else:
            raise _no_twin(layer)
    return twins[id(layer)]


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
        parts = [(source.embedding, nn.Embedding), (source.dropout, nn.Dropout),
                 (source.output, nn.Linear)]
        if source.char_embedding is not None:
            parts += [(source.char_embedding, nn.Embedding), (source.char_conv, nn.Linear)]
        if source.crf is not None:
            parts.append((source.crf, nn.CRF))
        for layer in source.layers:
            parts.append((layer, nn.Bidirectional))
            cell = type(layer.fwd) if type(layer.fwd) in (nn.LSTM, nn.GRU, nn.RNN) else None
            parts += [(layer.fwd, cell), (layer.bwd, cell)]
        for part, cls in parts:
            if type(part) is not cls:
                raise _no_twin(part)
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
    if type(obj) in _LINEAR_TAGGERS:
        return _linear_tagger(obj, exact)
    if type(obj) not in (nn.SequenceTagger, nn.Sequential, *_LAYERS):
        raise _no_twin(obj)
    if exact:
        raise TypeError(f"exact=True is for a linear tagger, not {type(obj).__name__}")
    if type(obj) is nn.SequenceTagger:
        return NeuralTagger(obj)
    return _feed_forward(obj, {})
