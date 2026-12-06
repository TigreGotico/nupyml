"""ONNX export: onnxruntime is the oracle, run on inputs that differ from the example."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck
from nupyml.export import to_onnx, trace

import onnx_models as M
from onnx_models import ROWS, Row, floats

ROW_IDS = [r.name for r in ROWS]


def _outputs(model, inputs):
    return M.reference(model, inputs)


def _ort(proto, inputs):
    return M.run(proto, inputs)


# ----------------------------------------------------------------------------
# every model: checker, float64 and float32 against onnxruntime
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("row", ROWS, ids=ROW_IDS)
def test_float32_matches_onnxruntime(row):
    _, proto = M.export(row, np.float32)
    onnx.checker.check_model(proto, full_check=True)
    assert M.max_difference(row, np.float32) < 1e-4


@pytest.mark.parametrize("row", ROWS, ids=ROW_IDS)
def test_float64_matches_onnxruntime(row):
    if not row.float64:
        pytest.skip("onnxruntime has no float64 kernel for Conv")
    assert M.max_difference(row, np.float64) < 1e-9


@pytest.mark.parametrize("row", [r for r in ROWS if r.dynamic], ids=lambda r: r.name)
def test_dynamic_batch(row):
    model, proto = M.export(row, np.float32, batch=3)
    for batch in (7, 1):
        fresh = row.make(np.random.default_rng(200 + batch), batch)
        got, want = _ort(proto, fresh), _outputs(model, fresh)
        assert [g.shape for g in got] == [w.shape for w in want]
        assert max(np.abs(g - w).max() for g, w in zip(got, want)) < 1e-4


def test_dynamic_sequence_axis_of_transformer():
    row = next(r for r in ROWS if r.name == "TransformerEncoderLayer")
    model, proto = M.export(row, np.float32)
    rng = np.random.default_rng(3)
    for batch, seq in ((2, 9), (4, 2)):
        x = rng.standard_normal((batch, seq, 12))
        (got,), (want,) = _ort(proto, (x,)), _outputs(model, (x,))
        assert got.shape == want.shape == (batch, seq, 12)
        assert np.abs(got - want).max() < 1e-4


def test_dynamic_sequence_axis_of_embedding():
    row = next(r for r in ROWS if r.name == "EmbeddingLinear")
    model, proto = M.export(row, np.float32)
    ids = np.random.default_rng(4).integers(0, 11, size=(5, 7))
    (got,), (want,) = _ort(proto, (ids,)), _outputs(model, (ids,))
    assert got.shape == want.shape == (5, 7, 3)
    assert np.abs(got - want).max() < 1e-4


def test_output_axes_are_dynamic_too():
    row = next(r for r in ROWS if r.name == "MLP")
    _, proto = M.export(row, np.float32)
    dims = proto.graph.output[0].type.tensor_type.shape.dim
    assert dims[0].dim_param and dims[1].dim_value == 3


# ----------------------------------------------------------------------------
# values that the tape cannot see
# ----------------------------------------------------------------------------

class MaskFromData(nn.Module):
    def forward(self, x):
        x = Tensor._wrap(x)
        return x * (x.data > 0)


class BranchOnData(nn.Module):
    def forward(self, x):
        x = Tensor._wrap(x)
        return x.relu() if x.data.mean() > 1.0 else x.tanh()


class IgnoresSecond(nn.Module):
    def forward(self, a, b):
        return a * 2.0


def test_mask_computed_outside_the_tape_raises():
    x = np.random.default_rng(1).standard_normal((3, 4))
    with pytest.raises(ValueError, match="operation mul in MaskFromData uses a value "
                                         "computed from the input outside the tape"):
        to_onnx(MaskFromData(), x)


def test_branch_on_data_raises():
    x = np.full((4, 4), 5.0)
    with pytest.raises(ValueError, match="the graph structure depends on the input"):
        to_onnx(BranchOnData(), x)


def test_unrolled_recurrence_with_dynamic_sequence_raises():
    x = np.random.default_rng(1).standard_normal((3, 4, 5))
    with pytest.raises(ValueError, match=r"graph structure depends on the input.*'seq'"):
        to_onnx(nn.RNN(5, 6, rng=0), x, dynamic_axes={"input_0": {0: "batch", 1: "seq"}})


def test_unused_input_raises_with_its_name():
    a, b = np.ones((2, 3)), np.ones((2, 3))
    with pytest.raises(ValueError, match="input 'input_1' is not used"):
        to_onnx(IgnoresSecond(), (a, b))


def test_dynamic_axis_needs_two_rows():
    with pytest.raises(ValueError, match="needs a size of 2 or more"):
        to_onnx(nn.Linear(3, 2, rng=0), np.ones((1, 3)), dynamic_axes={"input_0": {0: "b"}})


def test_unknown_operation_names_the_operation_and_the_module():
    class Unknown(nn.Module):
        def forward(self, x):
            return Tensor._make(x.data, (x,), lambda g: None, "frobnicate")

    with pytest.raises(NotImplementedError, match="'frobnicate' in Unknown"):
        to_onnx(Unknown(), np.ones((2, 2)))


# ----------------------------------------------------------------------------
# training mode is restored
# ----------------------------------------------------------------------------

def _mixed_model():
    model = nn.Sequential(nn.Linear(4, 4, rng=0), nn.Dropout(0.3), nn.BatchNorm1d(4),
                          nn.Sequential(nn.Dropout(0.2), nn.Linear(4, 2, rng=1)))
    model.train()
    model.layers[3].eval()
    return model


def test_modes_survive_a_successful_export():
    model = _mixed_model()
    before = [m.training for m in model.modules()]
    to_onnx(model, np.random.default_rng(0).standard_normal((3, 4)))
    assert [m.training for m in model.modules()] == before
    assert True in before and False in before


def test_modes_survive_a_failed_export():
    model = nn.Sequential(nn.Linear(4, 4, rng=0), nn.Dropout(0.3), MaskFromData())
    model.train()
    model.layers[1].eval()
    before = [m.training for m in model.modules()]
    with pytest.raises(ValueError):
        to_onnx(model, np.random.default_rng(0).standard_normal((3, 4)))
    assert [m.training for m in model.modules()] == before


def test_forward_is_not_left_patched():
    model = nn.Sequential(nn.Linear(4, 4, rng=0), nn.ReLU())
    to_onnx(model, np.ones((2, 4)))
    assert all("forward" not in vars(m) for m in model.modules())


# ----------------------------------------------------------------------------
# names in the file
# ----------------------------------------------------------------------------

def _float_initializers(proto):
    return {i.name for i in proto.graph.initializer if i.data_type in (1, 11)}


@pytest.mark.parametrize("name", ["MLP", "TransformerEncoderLayer"])
def test_parameter_names_match_named_parameters(name):
    row = next(r for r in ROWS if r.name == name)
    model, proto = M.export(row, np.float32)
    in_file = {n for n in _float_initializers(proto) if not n.startswith("const_")}
    assert in_file == set(dict(model.named_parameters()))


@pytest.mark.parametrize("name", ["BatchNorm1d", "BatchNorm2d"])
def test_batchnorm_statistics_use_buffer_names(name):
    row = next(r for r in ROWS if r.name == name)
    model, proto = M.export(row, np.float32)
    in_file = {i.name: onnx.numpy_helper.to_array(i) for i in proto.graph.initializer}
    buffers = dict(model.named_buffers())
    assert set(buffers) == {"running_mean", "running_var"}
    for name, value in buffers.items():
        assert np.allclose(in_file[name], value, atol=1e-6)
    assert not np.allclose(buffers["running_mean"], 0.0)


def test_producer_and_file_round_trip(tmp_path):
    model = nn.Sequential(nn.Linear(4, 3, rng=0), nn.Tanh())
    path = tmp_path / "m.onnx"
    proto = to_onnx(model, np.ones((2, 4)), path, dynamic_axes={"input_0": {0: "n"}})
    assert proto.producer_name == "nupyml"
    x = np.random.default_rng(9).standard_normal((5, 4))
    sess = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (got,) = sess.run(None, {"input_0": x.astype(np.float32)})
    assert np.abs(got - model(Tensor(x)).data).max() < 1e-5
    assert [p.name for p in tmp_path.iterdir()] == ["m.onnx"]


def test_trace_returns_a_graph_without_onnx_types():
    graph = trace(nn.Linear(4, 3, rng=0), np.ones((2, 4)), dynamic_axes={"input_0": {0: "n"}})
    assert graph.inputs == [("input_0", np.dtype(np.float64), ("n", 4))]
    assert [n[0] for n in graph.nodes] == ["MatMul", "Add"]
    assert set(graph.initializers) == {"weight", "bias"}


# ----------------------------------------------------------------------------
# activations that were written with values outside the tape
# ----------------------------------------------------------------------------

_X = np.array([[-2.0, -0.5, 0.3, 1.7], [0.9, -1.1, 2.5, -0.2]])


def _elu(x, alpha):
    return np.where(x > 0, x, alpha * (np.exp(np.minimum(x, 0)) - 1))


@pytest.mark.parametrize("alpha", [1.0, 1.3])
def test_elu_value_and_gradient(alpha):
    act = nn.ELU(alpha)
    assert np.allclose(act(Tensor(_X)).data, _elu(_X, alpha), atol=1e-14)
    assert gradcheck(lambda a: act(a), [Tensor(_X.copy(), requires_grad=True)])


def test_selu_value_and_gradient():
    act = nn.SELU()
    assert np.allclose(act(Tensor(_X)).data, 1.0507009873554805 * _elu(_X, 1.6732632423543772),
                       atol=1e-14)
    assert gradcheck(lambda a: act(a), [Tensor(_X.copy(), requires_grad=True)])


def test_elu_does_not_overflow_for_large_inputs():
    out = nn.ELU()(Tensor(np.array([1000.0, -1000.0]))).data
    assert np.array_equal(out, [1000.0, -1.0])


def test_groupnorm_and_instancenorm_value_and_gradient():
    x = np.random.default_rng(2).standard_normal((2, 4, 3, 3))
    group = nn.GroupNorm(2, 4)
    grouped = x.reshape(2, 2, -1)
    want = ((grouped - grouped.mean(-1, keepdims=True))
            / np.sqrt(grouped.var(-1, keepdims=True) + 1e-5)).reshape(x.shape)
    assert np.allclose(group(Tensor(x)).data, want, atol=1e-12)
    inst = nn.InstanceNorm(4)
    flat = x.reshape(2, 4, -1)
    want = ((flat - flat.mean(-1, keepdims=True))
            / np.sqrt(flat.var(-1, keepdims=True) + 1e-5)).reshape(x.shape)
    assert np.allclose(inst(Tensor(x)).data, want, atol=1e-12)
    for layer in (group, inst):
        w = np.random.default_rng(3).standard_normal(x.shape)
        assert gradcheck(lambda a: layer(a) * Tensor(w), [Tensor(x.copy(), requires_grad=True)],
                         rtol=1e-3, atol=1e-5)


def test_vision_transformer_trains_its_class_token():
    vit = nn.VisionTransformer(img_size=8, patch_size=2, n_classes=3, embed_dim=8, depth=1,
                               n_heads=2, rng=0)
    images = np.random.default_rng(0).standard_normal((2, 8, 8))
    vit(Tensor(images)).sum().backward()
    assert np.abs(vit.cls_token.grad).sum() > 0


def test_patches_follow_the_grid_order():
    vit = nn.VisionTransformer(img_size=4, patch_size=2, n_classes=2, embed_dim=4, depth=1,
                               n_heads=1, rng=0)
    image = np.arange(16.0).reshape(1, 4, 4)
    patches = vit._patchify(Tensor(image)).data
    assert patches[0].tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]


def test_every_row_is_exported_in_the_committed_support_table():
    table = json.loads((Path(__file__).parent.parent / "benchmarks" / "results"
                        / "onnx_support.json").read_text())
    assert {r.name for r in ROWS} == set(table["rows"])
    assert [n for n, r in table["rows"].items() if r["status"] != "exported"] == []
