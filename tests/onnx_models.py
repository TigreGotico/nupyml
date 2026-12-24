"""Models for the ONNX export tests and the support table, with onnxruntime as the oracle."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import onnxruntime

from nupyml import nn
from nupyml.autograd import Tensor, no_grad
from nupyml.export import to_onnx

BATCH = {"input_0": {0: "batch"}}


@dataclass
class Row:
    name: str
    build: Callable          # () -> Module
    make: Callable           # (rng, batch) -> tuple of input arrays
    dynamic: dict = None     # dynamic axes of the export, or None
    float64: bool = True     # False when onnxruntime has no float64 kernel for the model


def floats(*shape_after_batch):
    return lambda rng, n: (rng.standard_normal((n, *shape_after_batch)),)


def ids(high, *shape_after_batch):
    return lambda rng, n: (rng.integers(0, high, size=(n, *shape_after_batch)),)


def _bn1d():
    bn = nn.BatchNorm1d(6)
    bn.train()
    rng = np.random.default_rng(5)
    for _ in range(4):
        bn(Tensor(rng.standard_normal((32, 6)) * 2.0 + 1.5))
    return bn


def _lenet5():
    model = nn.LeNet5(n_classes=4, rng=0)
    # the start weights give logits near 1e-4, the limit of the test
    for p in model.parameters():
        p.data = p.data * 10
    return model


def _bn2d():
    bn = nn.BatchNorm2d(3)
    bn.train()
    rng = np.random.default_rng(6)
    for _ in range(4):
        bn(Tensor(rng.standard_normal((8, 3, 4, 4)) * 2.0 - 1.0))
    return bn


class EmbeddingLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 5, rng=0)
        self.linear = nn.Linear(5, 3, rng=1)

    def forward(self, ids):
        return self.linear(self.embed(ids))


class CausalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(8, 2, ff_dim=16, rng=0)
        self.mask = nn.causal_mask(5)

    def forward(self, x):
        return self.layer(x, mask=self.mask)


class LoopOverModuleList(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 6, rng=0), nn.ReLU(), nn.Linear(6, 2, rng=1)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TextbookELU(nn.Module):
    def forward(self, x):
        return Tensor.where(x > 0, x, 1.3 * (x.exp() - 1.0))


class InsideTheBand(nn.Module):
    def forward(self, x):
        return Tensor.where((x >= -0.5) & (x <= 0.5), x, 0.0)


class LearnedThreshold(nn.Module):
    def __init__(self):
        super().__init__()
        self.threshold = nn.Parameter(np.array([-0.4, 0.0, 0.3, 0.8]))

    def forward(self, x):
        return x * (x >= self.threshold)


class Method(nn.Module):
    """Exports one method of ``model`` as the forward pass."""

    def __init__(self, model, method):
        super().__init__()
        self.model = model
        self.method = method

    def forward(self, x):
        return getattr(self.model, self.method)(x)


def _activation(cls, features=6, **kwargs):
    return lambda: nn.Sequential(nn.Linear(features, features, rng=0), cls(**kwargs))


ROWS = [
    Row("Linear", lambda: nn.Linear(4, 3, rng=0), floats(4), BATCH),
    Row("MLP", lambda: nn.Sequential(nn.Linear(4, 8, rng=0), nn.ReLU(), nn.Linear(8, 3, rng=1)),
        floats(4), BATCH),
    Row("ConvNet", lambda: nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1, rng=0), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(4, 2, 3, padding=1, rng=1), nn.AvgPool2d(2), nn.Flatten(),
        nn.Linear(2 * 2 * 2, 3, rng=2)), floats(3, 8, 8), BATCH, float64=False),
    Row("TransformerEncoderLayer", lambda: nn.TransformerEncoderLayer(12, 3, ff_dim=24, rng=0),
        floats(5, 12), {"input_0": {0: "batch", 1: "seq"}}),
    Row("MultiHeadAttention", lambda: nn.MultiHeadAttention(8, 2, rng=0), floats(4, 8), BATCH),
    Row("RNN", lambda: nn.RNN(5, 7, rng=0), floats(4, 5), BATCH),
    Row("GRU", lambda: nn.GRU(4, 5, rng=0), floats(3, 4), BATCH),
    Row("LSTM", lambda: nn.LSTM(4, 5, rng=0), floats(3, 4), BATCH),
    Row("FastGRNN", lambda: nn.FastGRNN(4, 5, rng=0), floats(3, 4), BATCH),
    Row("FastGRNNCell", lambda: nn.FastGRNNCell(4, 5, rng=0), floats(4), BATCH),
    Row("Bidirectional", lambda: nn.Bidirectional(3, 4, rng=0), floats(5, 3), BATCH),
    Row("SequenceTagger", lambda: nn.SequenceTagger(
        11, 3, embed_dim=4, hidden_size=5, num_chars=9, char_dim=4, char_filters=6, rng=0),
        lambda rng, n: (rng.integers(0, 11, size=(n, 5)), rng.integers(0, 9, size=(n, 5, 6))),
        {"input_0": {0: "batch"}, "input_1": {0: "batch"}}),
    Row("GELUNet", lambda: nn.Sequential(nn.Linear(6, 7, rng=0), nn.GELU(), nn.Linear(7, 3, rng=1)),
        floats(6), BATCH),
    Row("KAN", lambda: nn.KAN(4, 3, n_basis=6, rng=0), floats(4), BATCH),
    Row("PointNet", lambda: nn.PointNet(point_dim=3, n_classes=2, hidden=8, rng=0),
        floats(10, 3), BATCH),
    Row("VisionTransformer", lambda: nn.VisionTransformer(
        img_size=8, patch_size=2, n_classes=3, embed_dim=8, depth=2, n_heads=2, rng=0),
        floats(8, 8), BATCH),
    Row("LeNet5", _lenet5, floats(32, 32), BATCH, float64=False),
    Row("BatchNorm1d", _bn1d, floats(6), BATCH),
    Row("BatchNorm2d", _bn2d, floats(3, 4, 4), BATCH),
    Row("LayerNorm", lambda: nn.Sequential(nn.Linear(8, 8, rng=0), nn.LayerNorm(8)),
        floats(8), BATCH),
    Row("RMSNorm", lambda: nn.RMSNorm(6), floats(6), BATCH),
    Row("GroupNorm", lambda: nn.GroupNorm(2, 4), floats(4, 3, 3), BATCH),
    Row("InstanceNorm", lambda: nn.InstanceNorm(3), floats(3, 4, 4), BATCH),
    Row("EmbeddingLinear", EmbeddingLinear, ids(11, 4), {"input_0": {0: "batch", 1: "seq"}}),
    Row("Embedding", lambda: nn.Embedding(11, 5, rng=0), ids(11, 4), BATCH),
    Row("DropoutEval", lambda: nn.Sequential(nn.Linear(4, 4, rng=0), nn.Dropout(0.5)),
        floats(4), BATCH),
    Row("ReLU", lambda: nn.ReLU(), floats(5), BATCH),
    Row("LeakyReLU", lambda: nn.LeakyReLU(0.25), floats(5), BATCH),
    Row("GELU", lambda: nn.GELU(), floats(5), BATCH),
    Row("Tanh", lambda: nn.Tanh(), floats(5), BATCH),
    Row("Sigmoid", lambda: nn.Sigmoid(), floats(5), BATCH),
    Row("Softmax", lambda: nn.Softmax(axis=-1), floats(5), BATCH),
    Row("Flatten", lambda: nn.Flatten(), floats(2, 3), BATCH),
    Row("SiLU", lambda: nn.SiLU(), floats(5), BATCH),
    Row("Mish", lambda: nn.Mish(), floats(5), BATCH),
    Row("ELU", lambda: nn.ELU(1.3), floats(5), BATCH),
    Row("SELU", lambda: nn.SELU(), floats(5), BATCH),
    Row("Softplus", lambda: nn.Softplus(), floats(5), BATCH),
    Row("GLU", lambda: nn.GLU(), floats(6), BATCH),
    Row("SwiGLU", lambda: nn.SwiGLU(6, 9, rng=0), floats(6), BATCH),
    Row("ResidualBlock", lambda: nn.ResidualBlock(6, rng=0), floats(6), BATCH),
    Row("HighwayNetwork", lambda: nn.HighwayNetwork(6, rng=0), floats(6), BATCH),
    Row("DeepSets", lambda: nn.DeepSets(3, rng=0), floats(5, 3), BATCH),
    Row("AttentionMILPooling", lambda: nn.AttentionMILPooling(3, 4, rng=0), floats(5, 3),
        {"input_0": {0: "batch", 1: "instances"}}),
    Row("AttentionMILPooling gated", lambda: nn.AttentionMILPooling(3, 4, gated=True, rng=0),
        floats(5, 3), {"input_0": {0: "batch", 1: "instances"}}),
    Row("AutoEncoder", lambda: nn.AutoEncoder(6, 3, rng=0), floats(6), BATCH),
    Row("MADE", lambda: nn.MADE(5, rng=0), floats(5), BATCH),
    Row("MaskedLinear", lambda: nn.MaskedLinear(4, 3, rng=0), floats(4), BATCH),
    Row("LinearAttention", lambda: nn.LinearAttention(8, rng=0), floats(4, 8), BATCH),
    Row("MixtureDensityNetwork", lambda: nn.MixtureDensityNetwork(3, rng=0), floats(3), BATCH),
    Row("TransformerDecoderLayer", lambda: nn.TransformerDecoderLayer(8, 2, rng=0),
        floats(4, 8), BATCH),
    Row("PositionalEncoding", lambda: nn.PositionalEncoding(8), floats(4, 8), BATCH),
    Row("Discriminator", lambda: nn.Discriminator(5, rng=0), floats(5), BATCH),
    Row("StochasticDepth", lambda: nn.StochasticDepth(nn.Linear(4, 4, rng=0), rng=0),
        floats(4), BATCH),
    Row("SqueezeExcitation", lambda: nn.SqueezeExcitation(4, rng=0), floats(4), BATCH),
    Row("HyperNetwork", lambda: nn.HyperNetwork(3, 4, 2, rng=0),
        lambda rng, n: (rng.standard_normal((n, 3)), rng.standard_normal((n, 4))),
        {"input_0": {0: "batch"}, "input_1": {0: "batch"}}),
    Row("TransformerEncoderLayerCausalMask", CausalTransformer, floats(5, 8), BATCH),
    Row("ModuleListLoop", LoopOverModuleList, floats(4), BATCH),
    Row("VAE", lambda: nn.VAE(6, 2, hidden=(4,), rng=0), floats(6), BATCH),
    Row("VAEEncode", lambda: Method(nn.VAE(8, 3, hidden=(6,), rng=0), "encode"), floats(8), BATCH),
    Row("VAEDecode", lambda: Method(nn.VAE(8, 3, hidden=(6,), rng=0), "decode"), floats(3), BATCH),
    Row("SiameseNetwork", lambda: nn.SiameseNetwork(nn.Sequential(
        nn.Linear(5, 6, rng=0), nn.ReLU(), nn.Linear(6, 4, rng=1))),
        lambda rng, n: (rng.standard_normal((n, 5)), rng.standard_normal((n, 5))),
        {"input_0": {0: "batch"}, "input_1": {0: "batch"}}),
    Row("MatryoshkaEncoder", lambda: nn.MatryoshkaEncoder(nn.Linear(5, 8, rng=0), 4),
        floats(5), BATCH),
    Row("SimSiamEncode", lambda: Method(nn.SimSiam(in_dim=4, hidden=8, proj_dim=4, rng=0), "encode"),
        floats(4), BATCH),
    Row("Sequential", lambda: nn.Sequential(nn.Linear(3, 3, rng=0), nn.Tanh()), floats(3), BATCH),
    Row("TextbookELU", TextbookELU, floats(4), BATCH),
    Row("InsideTheBand", InsideTheBand, floats(4), BATCH),
    Row("LearnedThreshold", LearnedThreshold, floats(4), BATCH),
]

# Models that the exporter refuses: the error text goes into the support table.
UNSUPPORTED = [
    Row("SetTransformer", lambda: nn.SetTransformer(3, rng=0), floats(5, 3), BATCH),
    Row("StateSpaceModel", lambda: nn.StateSpaceModel(3, rng=0), floats(5, 3), BATCH),
    Row("CausalLanguageModel", lambda: nn.CausalLanguageModel(20, 8, 2, 1, 16, rng=0),
        ids(20, 5), BATCH),
    Row("RelativePositionAttention", lambda: nn.RelativePositionAttention(8, rng=0),
        floats(4, 8), BATCH),
    Row("CausalConv1d", lambda: nn.CausalConv1d(3, 4, 3, rng=0), floats(8, 3), BATCH),
    Row("TemporalConvNet", lambda: nn.TemporalConvNet(3, rng=0), floats(8, 3), BATCH),
]
EXPORT_EXAMPLE_BATCH = 3


def _flat(value):
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _flat(item)]
    return [value.data if isinstance(value, Tensor) else np.asarray(value)]


def reference(model, inputs):
    """nupyml outputs for ``inputs`` in eval mode, as a flat list of arrays."""
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        with no_grad():
            args = [Tensor(a) if a.dtype.kind == "f" else a for a in inputs]
            return _flat(model(*args))
    finally:
        for m, mode in modes:
            m.training = mode


def session(proto):
    options = onnxruntime.SessionOptions()
    if proto_float64(proto):
        # onnxruntime before 1.31 has no float64 kernel for the nodes that its
        # own optimizer fuses (QuickGelu, FusedMatMul)
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return onnxruntime.InferenceSession(proto.SerializeToString(), options,
                                        providers=["CPUExecutionProvider"])


def run(proto, inputs):
    sess = session(proto)
    feed = {i.name: a.astype(np.float64 if a.dtype.kind == "f" and proto_float64(proto)
                             else a.dtype if a.dtype.kind != "f" else np.float32)
            for i, a in zip(sess.get_inputs(), inputs)}
    return sess.run(None, feed)


def proto_float64(proto):
    return proto.graph.input[0].type.tensor_type.elem_type == 11


def export(row, dtype, batch=EXPORT_EXAMPLE_BATCH, **kwargs):
    model = row.build()
    example = row.make(np.random.default_rng(1), batch)
    return model, to_onnx(model, example, dynamic_axes=row.dynamic, dtype=dtype, **kwargs)


def max_difference(row, dtype, seed=100, batch=5):
    """Largest absolute difference between onnxruntime and nupyml on a fresh input."""
    model, proto = export(row, dtype)
    fresh = row.make(np.random.default_rng(seed), batch)
    got = run(proto, fresh)
    want = reference(model, fresh)
    assert len(got) == len(want), (row.name, len(got), len(want))
    return max(float(np.abs(g - w).max()) for g, w in zip(got, want))
