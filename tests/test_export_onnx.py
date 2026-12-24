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
from onnx_models import ROWS, InsideTheBand, LearnedThreshold, TextbookELU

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


@pytest.mark.parametrize("name", ["AttentionMILPooling", "AttentionMILPooling gated"])
def test_dynamic_bag_length_of_attention_mil_pooling(name):
    row = next(r for r in ROWS if r.name == name)
    model, proto = M.export(row, np.float32)
    rng = np.random.default_rng(5)
    for bags, instances in ((2, 9), (4, 1)):
        x = rng.standard_normal((bags, instances, 3))
        got, want = _ort(proto, (x,)), _outputs(model, (x,))
        assert [g.shape for g in got] == [w.shape for w in want] == [(bags, 3), (bags, instances)]
        assert max(np.abs(g - w).max() for g, w in zip(got, want)) < 1e-4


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


class Loop(nn.Module):
    def forward(self, x):
        total = x[:, 0, :]
        for t in range(1, x.shape[1]):
            total = total.tanh() + x[:, t, :]
        return total


def test_unrolled_loop_with_dynamic_sequence_raises():
    x = np.random.default_rng(1).standard_normal((3, 4, 5))
    with pytest.raises(ValueError, match=r"graph structure depends on the input.*'seq'"):
        to_onnx(Loop(), x, dynamic_axes={"input_0": {0: "batch", 1: "seq"}})


def test_unknown_keywords_of_a_module_export_raise():
    model, x = nn.Linear(3, 2, rng=0), np.ones((4, 3))
    with pytest.raises(TypeError, match="dynamic_axis.*opsett|opsett.*dynamic_axis"):
        to_onnx(model, x, dynamic_axis={0: "batch"}, opsett=17)
    with pytest.raises(TypeError, match="decode"):
        to_onnx(model, x, decode=True)


@pytest.mark.parametrize("shape", [(2, 3), (1,)])
def test_all_zero_integer_example_exports(shape):
    model = nn.Embedding(11, 5, rng=0)
    proto = to_onnx(model, np.zeros(shape, dtype=np.int64))
    ids = np.random.default_rng(3).integers(1, 11, size=shape)
    np.testing.assert_allclose(_ort(proto, (ids,))[0], model.weight.data[ids], atol=1e-6)


def test_example_with_no_elements_raises_with_its_name():
    with pytest.raises(ValueError, match="input_0"):
        to_onnx(nn.Linear(3, 2, rng=0), np.zeros((0, 3)))


def test_dynamic_axes_with_an_unknown_name_raise():
    with pytest.raises(ValueError, match=r"'x'.*input_0.*output_0"):
        to_onnx(nn.Linear(3, 2, rng=0), np.ones((4, 3)), dynamic_axes={"x": {0: "batch"}})


class ReturnsTwice(nn.Module):
    def forward(self, x):
        y = x * 2.0
        return y, y


def test_one_tensor_returned_twice_exports():
    x = np.random.default_rng(1).standard_normal((2, 3))
    proto = to_onnx(ReturnsTwice(), x)
    onnx.checker.check_model(proto, full_check=True)
    first, second = _ort(proto, (x,))
    np.testing.assert_allclose(first, x * 2.0, atol=1e-5)
    np.testing.assert_array_equal(first, second)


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


def test_instance_forward_of_the_caller_survives_a_trace():
    lin = nn.Linear(3, 2, rng=0)
    custom = lambda x: nn.Linear.forward(lin, x) * 2.0
    lin.forward = custom
    x = np.random.default_rng(1).standard_normal((4, 3))
    proto = to_onnx(lin, x)
    assert vars(lin).get("forward") is custom
    np.testing.assert_allclose(_ort(proto, (x,))[0], custom(Tensor(x)).data, atol=1e-5)


class PropertyForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(3, 2, rng=0)

    @property
    def forward(self):
        return self.inner.forward


def test_failed_patching_leaves_no_forward_behind():
    outer = nn.Sequential(nn.Linear(3, 3, rng=0), PropertyForward())
    with pytest.raises(AttributeError):
        to_onnx(outer, np.ones((2, 3)))
    assert [type(m).__name__ for m in outer.modules() if "forward" in vars(m)] == []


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


# ----------------------------------------------------------------------------
# emitters that no row of the table reaches
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [nn.RNN, nn.GRU, nn.LSTM])
def test_recurrent_zero_state_does_not_read_the_input_values(cls):
    x = np.random.default_rng(0).standard_normal((2, 3, 4))
    x[0, 0, 0] = np.inf
    out = cls(4, 5, rng=0)(Tensor(x))[0].data
    assert not np.isnan(out).any()
    proto = to_onnx(cls(4, 5, rng=0), np.ones((2, 3, 4)), dynamic_axes={"input_0": {0: "batch"}})
    assert proto.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"
    assert not np.isnan(_ort(proto, (x,))[0]).any()


class PadTwoAxes(nn.Module):
    def forward(self, x):
        return Tensor._wrap(x).pad([(1, 2), (0, 3)], 0.5)


class ClipBounds(nn.Module):
    def forward(self, x):
        return Tensor._wrap(x).clip(-0.5, 0.8)


class DropFirstStep(nn.Module):
    def forward(self, x):
        x = Tensor._wrap(x)
        return x[:, 1:x.shape[1]] * 2.0


class WhereOnData(nn.Module):
    def forward(self, x):
        x = Tensor._wrap(x)
        return Tensor.where(x.data > 0, x, 0.0)


def _compared(model, example, fresh, dynamic=None):
    """Largest difference to the module of onnxruntime on ``fresh``, and the output shapes."""
    proto = to_onnx(model, example, dynamic_axes=dynamic)
    (got,), (want,) = _ort(proto, (fresh,)), _outputs(model, (fresh,))
    assert got.shape == want.shape
    return np.abs(got - want).max()


def test_conv_with_stride_two():
    rng = np.random.default_rng(1)
    conv = nn.Conv2d(2, 3, 3, stride=2, padding=1, rng=0)
    x = rng.standard_normal((2, 2, 7, 7))
    assert _compared(conv, x, rng.standard_normal((2, 2, 7, 7))) < 1e-4
    assert conv(Tensor(x)).data.shape == (2, 3, 4, 4)


def test_pad_on_two_axes_with_unequal_sides():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 4))
    assert _compared(PadTwoAxes(), x, rng.standard_normal((3, 4))) < 1e-6
    loaded = load_onnx(to_onnx(PadTwoAxes(), x, dtype=np.float64))
    np.testing.assert_array_equal(loaded(Tensor(x)).data, PadTwoAxes()(Tensor(x)).data)


def test_clip_bounds():
    x = np.random.default_rng(1).standard_normal((3, 4)) * 2.0
    assert _compared(ClipBounds(), x, x * 1.5) < 1e-6


def test_slice_to_the_end_of_a_dynamic_axis():
    rng = np.random.default_rng(1)
    diff = _compared(DropFirstStep(), rng.standard_normal((3, 5)),
                     rng.standard_normal((2, 8)), {"input_0": {0: "n", 1: "t"}})
    assert diff < 1e-6


def test_where_on_a_mask_that_depends_on_the_input_raises():
    x = np.random.default_rng(1).standard_normal((3, 4))
    with pytest.raises(ValueError, match="computed from the input outside the tape"):
        to_onnx(WhereOnData(), x)


# ----------------------------------------------------------------------------
# load_onnx
# ----------------------------------------------------------------------------

from nupyml.export import load_onnx  # noqa: E402
from nupyml.nn.module import Parameter  # noqa: E402


@pytest.mark.parametrize("row", ROWS, ids=ROW_IDS)
def test_load_onnx_reproduces_the_exported_module(row):
    model, proto = M.export(row, np.float64)
    loaded = load_onnx(proto)
    fresh = row.make(np.random.default_rng(300), 5)
    got = _outputs(loaded, fresh)
    want = _outputs(model, fresh)
    assert len(got) == len(want)
    assert max(np.abs(g - w).max() for g, w in zip(got, want)) < 1e-6


# ----------------------------------------------------------------------------
# masks from a comparison of tensors
# ----------------------------------------------------------------------------

class MaskTimesInput(nn.Module):
    def forward(self, x):
        return x * (x > 0) + (1.0 - (x > 0)) * 0.25


class SignFromMask(nn.Module):
    """No branch of ``where`` holds the input: only the mask depends on it."""

    def forward(self, x):
        return Tensor.where(x > 0, 1.0, -1.0)


class OutsideTheBand(nn.Module):
    def forward(self, x):
        return Tensor.where((x < -0.5) | ~(x <= 0.5), x, 0.0)


class AboveTheRowMean(nn.Module):
    def forward(self, x):
        return Tensor.where(x > x.mean(axis=1, keepdims=True), x, 0.0)


def _row_mean_mask(x):
    return x > x.mean(axis=1, keepdims=True)


DATA_MASKS = [
    (TextbookELU, lambda x: np.where(x > 0, x, 1.3 * np.expm1(x))),
    (MaskTimesInput, lambda x: np.where(x > 0, x, 0.25)),
    (SignFromMask, lambda x: np.where(x > 0, 1.0, -1.0)),
    (InsideTheBand, lambda x: np.where(np.abs(x) <= 0.5, x, 0.0)),
    (OutsideTheBand, lambda x: np.where(np.abs(x) > 0.5, x, 0.0)),
    (AboveTheRowMean, lambda x: np.where(_row_mean_mask(x), x, 0.0)),
    (LearnedThreshold, lambda x: np.where(x >= np.array([-0.4, 0.0, 0.3, 0.8]), x, 0.0)),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cls, closed_form", DATA_MASKS, ids=lambda v: getattr(v, "__name__", ""))
def test_a_mask_from_a_tensor_comparison_exports(cls, closed_form, dtype):
    example = np.random.default_rng(1).standard_normal((3, 4))
    proto = to_onnx(cls(), example, dtype=dtype, dynamic_axes={"input_0": {0: "batch"}})
    fresh = np.random.default_rng(2).standard_normal((6, 4))
    fresh[0] = -np.abs(fresh[0])
    fresh[1] = np.abs(fresh[1])
    want = closed_form(fresh)
    (got,) = _ort(proto, (fresh,))
    np.testing.assert_allclose(got, want, atol=1e-6 if dtype is np.float32 else 1e-12)
    loaded = load_onnx(proto)
    np.testing.assert_allclose(loaded(Tensor(fresh)).data, want, atol=1e-6)
    (again,) = _ort(to_onnx(loaded, example, dtype=dtype), (fresh[:3],))
    np.testing.assert_allclose(again, want[:3], atol=1e-6)


def test_a_fixed_numpy_mask_still_exports():
    fixed = np.array([True, False, False, True])

    class FixedMask(nn.Module):
        def forward(self, x):
            return Tensor.where(fixed, x, -x)

    x = np.random.default_rng(2).standard_normal((5, 4))
    proto = to_onnx(FixedMask(), x[:3], dynamic_axes={"input_0": {0: "batch"}})
    np.testing.assert_allclose(_ort(proto, (x,))[0], np.where(fixed, x, -x), atol=1e-6)
    np.testing.assert_allclose(load_onnx(proto)(Tensor(x)).data, np.where(fixed, x, -x), atol=1e-6)


def test_load_onnx_refuses_a_cast_to_another_type_than_bool():
    from onnx import helper, TensorProto

    graph = helper.make_graph([helper.make_node("Cast", ["x"], ["y"], to=TensorProto.INT64)], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info("y", TensorProto.INT64, [1])])
    with pytest.raises(NotImplementedError, match="Cast"):
        load_onnx(helper.make_model(graph))(Tensor([1.5]))


@pytest.mark.parametrize("compare, numpy_compare", [
    (lambda x: x > 0.5, np.greater), (lambda x: x >= 0.5, np.greater_equal),
    (lambda x: x < 0.5, np.less), (lambda x: x <= 0.5, np.less_equal),
    (lambda x: x == 0.5, np.equal),
    (lambda x: x != 0.5, np.not_equal),
], ids=["gt", "ge", "lt", "le", "eq", "ne"])
def test_each_comparison_exports_its_value_at_the_threshold_and_at_nan(compare, numpy_compare):
    class Compare(nn.Module):
        def forward(self, x):
            return compare(x)

    proto = to_onnx(Compare(), np.random.default_rng(1).standard_normal((2, 4)))
    x = np.array([[0.25, 0.5, 0.75, np.nan], [np.inf, -np.inf, 0.0, 0.5]])
    np.testing.assert_array_equal(_ort(proto, (x,))[0], numpy_compare(x, 0.5))
    np.testing.assert_array_equal(load_onnx(proto)(Tensor(x)).data, numpy_compare(x, 0.5))


def test_loaded_parameter_names_equal_the_original_names(tmp_path):
    model = nn.Sequential(nn.Linear(4, 6, rng=0), nn.ReLU(), nn.Linear(6, 2, rng=1))
    to_onnx(model, np.ones((2, 4)), tmp_path / "m.onnx", dtype=np.float64)
    loaded = load_onnx(tmp_path / "m.onnx")
    assert [n for n, _ in loaded.named_parameters()] == [n for n, _ in model.named_parameters()]
    for (_, a), (_, b) in zip(loaded.named_parameters(), model.named_parameters()):
        assert np.array_equal(a.data, b.data)
        assert isinstance(a, Parameter)


def test_loaded_module_trains():
    from nupyml.nn.optim import SGD

    model = nn.Sequential(nn.Linear(3, 5, rng=0), nn.Tanh(), nn.Linear(5, 1, rng=1))
    loaded = load_onnx(to_onnx(model, np.ones((2, 3)), dtype=np.float64,
                               dynamic_axes={"input_0": {0: "n"}}))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 3))
    y = x[:, :1] * 2.0
    optimiser = SGD(loaded.parameters(), lr=0.1)

    def loss():
        return ((loaded(Tensor(x)) - Tensor(y)) ** 2).mean()

    before = loss().item()
    optimiser.zero_grad()
    loss().backward()
    optimiser.step()
    assert loss().item() < before


def test_integer_constants_are_not_parameters():
    model = nn.Sequential(nn.Linear(4, 4, rng=0), nn.Flatten())
    proto = to_onnx(model, np.ones((2, 4)), dynamic_axes={"input_0": {0: "n"}})
    assert any(i.data_type == 7 for i in proto.graph.initializer)
    loaded = load_onnx(proto)
    assert {n for n, _ in loaded.named_parameters()} == {"layers.0.weight", "layers.0.bias"}
    int_names = {i.name for i in proto.graph.initializer if i.data_type == 7}
    assert int_names.isdisjoint(n for n, _ in loaded.named_parameters())
    assert all(isinstance(loaded._constants[n], np.ndarray) and loaded._constants[n].dtype.kind == "i"
               for n in int_names)


def test_anonymous_float_constants_are_not_trained():
    model = nn.LayerNorm(6)
    loaded = load_onnx(to_onnx(model, np.ones((2, 6)), dtype=np.float64))
    assert {n for n, _ in loaded.named_parameters()} == {"weight", "bias"}


class ConstGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.const_gain = Parameter(np.ones(3))
        self.w = Parameter(np.ones((3, 3)))

    def forward(self, x):
        return (x @ self.w) * self.const_gain * 0.5


def test_a_parameter_named_const_stays_a_parameter():
    model = ConstGain()
    loaded = load_onnx(to_onnx(model, np.ones((2, 3)), dtype=np.float64))
    assert sorted(n for n, _ in loaded.named_parameters()) == ["const_gain", "w"]
    x = np.random.default_rng(1).standard_normal((2, 3))
    np.testing.assert_allclose(loaded(Tensor(x)).data, model(Tensor(x)).data, atol=1e-12)


def test_a_file_without_the_constants_entry_uses_the_const_prefix():
    proto = to_onnx(nn.LayerNorm(6), np.ones((2, 6)), dtype=np.float64)
    del proto.metadata_props[:]
    assert {n for n, _ in load_onnx(proto).named_parameters()} == {"weight", "bias"}


def test_unknown_operator_is_named():
    from onnx import helper, TensorProto

    node = helper.make_node("Erf", ["x"], ["y"])
    graph = helper.make_graph([node], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    with pytest.raises(NotImplementedError, match="'Erf'"):
        load_onnx(helper.make_model(graph))


# ----------------------------------------------------------------------------
# file round trips: nupyml -> file -> load_onnx -> nupyml
# ----------------------------------------------------------------------------

def _round_trip(model, tmp_path, example, fresh, atol=1e-6, **kwargs):
    path = tmp_path / "model.onnx"
    to_onnx(model, example, path, dtype=np.float64, **kwargs)
    onnx.checker.check_model(onnx.load(str(path)))
    loaded = load_onnx(path)
    (want,), (got,) = _outputs(model, (fresh,)), _outputs(loaded, (fresh,))
    assert want.shape == got.shape
    assert np.abs(want - got).max() < atol


def _data(seed, *shape):
    return np.random.default_rng(seed).standard_normal(shape)


def test_round_trip_validates_and_mlp_matches(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16, rng=0), nn.ReLU(), nn.Linear(16, 8, rng=1), nn.Tanh(),
                          nn.Linear(8, 3, rng=2), nn.Sigmoid())
    _round_trip(model, tmp_path, _data(0, 3, 8), _data(1, 5, 8))


def test_round_trip_gelu(tmp_path):
    model = nn.Sequential(nn.Linear(6, 7, rng=0), nn.GELU(), nn.Linear(7, 2, rng=1))
    _round_trip(model, tmp_path, _data(0, 4, 6), _data(1, 4, 6) * 1.7)


def test_round_trip_conv(tmp_path):
    model = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1, rng=0), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(6, 4, 3, padding=1, rng=1), nn.AvgPool2d(2))
    _round_trip(model, tmp_path, _data(0, 2, 3, 16, 16), _data(1, 2, 3, 16, 16), atol=1e-10)


def test_round_trip_layernorm(tmp_path):
    model = nn.Sequential(nn.Linear(8, 8, rng=0), nn.LayerNorm(8), nn.Linear(8, 4, rng=1))
    _round_trip(model, tmp_path, _data(0, 3, 8), _data(1, 3, 8), atol=1e-7)


def test_round_trip_dynamic_batch(tmp_path):
    model = nn.Sequential(nn.Linear(4, 6, rng=0), nn.ReLU(), nn.Linear(6, 2, rng=1))
    _round_trip(model, tmp_path, _data(0, 2, 4), _data(7, 7, 4),
                dynamic_axes={"input_0": {0: "batch"}})


def test_round_trip_softmax_and_leaky_relu(tmp_path):
    model = nn.Sequential(nn.Linear(5, 6, rng=0), nn.LeakyReLU(0.2), nn.Linear(6, 3, rng=1),
                          nn.Softmax(axis=-1))
    _round_trip(model, tmp_path, _data(0, 4, 5), _data(1, 4, 5), atol=1e-8)


def test_dropout_in_eval_writes_no_dropout_node():
    model = nn.Sequential(nn.Linear(4, 8, rng=0), nn.Dropout(0.5), nn.Linear(8, 2, rng=1))
    proto = to_onnx(model, _data(0, 3, 4))
    assert "Dropout" not in {n.op_type for n in proto.graph.node}


def test_train_mode_model_exports_as_eval_and_stays_in_train_mode():
    model = nn.Sequential(nn.Linear(4, 4, rng=0), nn.Dropout(0.5), nn.Linear(4, 2, rng=1))
    model.train()
    proto = to_onnx(model, _data(0, 2, 4))
    assert "Dropout" not in {n.op_type for n in proto.graph.node}
    assert all(m.training for m in model.modules())


def test_round_trip_integer_index_on_axis_zero(tmp_path):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(4, 8, rng=0), nn.ReLU())
            self.head = nn.Linear(8, 2, rng=1)

        def forward(self, x):
            return self.head(self.body(x)[0])

    _round_trip(Head(), tmp_path, _data(0, 3, 4), _data(1, 3, 4))


def test_round_trip_parameters_match(tmp_path):
    model = nn.Sequential(nn.Linear(4, 6, rng=0), nn.ReLU(), nn.Linear(6, 2, rng=1))
    to_onnx(model, _data(0, 2, 4), tmp_path / "p.onnx", dtype=np.float64)
    loaded = dict(load_onnx(tmp_path / "p.onnx").named_parameters())
    for name, p in model.named_parameters():
        assert np.array_equal(loaded[name].data, p.data)


class NamedLikeAConstant(nn.Module):
    """Every parameter has a name that the exporter would give to a constant or a node."""

    def __init__(self):
        super().__init__()
        for name in ("const_1", "const_2", "const_3", "mul_1", "matmul_1", "ints_1"):
            setattr(self, name, Parameter(np.random.default_rng(len(name)).standard_normal(3)))
        self.w = Parameter(np.ones((3, 3)))

    def forward(self, x):
        y = (x @ self.w) * self.const_1 * 0.5 + self.const_2 * 2.0
        return (y * self.mul_1 + self.const_3 * 3.0 + self.matmul_1 + self.ints_1).sum(axis=1)


def test_a_parameter_with_the_name_of_an_exporter_constant_keeps_its_value():
    model = NamedLikeAConstant()
    proto = to_onnx(model, np.ones((2, 3)), dtype=np.float64)
    x = np.random.default_rng(1).standard_normal((2, 3))
    np.testing.assert_allclose(_ort(proto, (x,))[0], model(Tensor(x)).data, atol=1e-12)
    loaded = load_onnx(proto)
    assert sorted(n for n, _ in loaded.named_parameters()) == sorted(model.state_dict())


def test_an_output_with_the_name_of_a_generated_node_keeps_its_value():
    model = nn.Sequential(nn.Linear(3, 4, rng=0), nn.ReLU(), nn.Linear(4, 2, rng=1))
    generated = [node.output[0] for node in to_onnx(model, np.ones((2, 3))).graph.node]
    x = np.random.default_rng(2).standard_normal((2, 3))
    for name in generated[:-1]:
        proto = to_onnx(model, np.ones((2, 3)), output_names=[name], dtype=np.float64)
        assert [o.name for o in proto.graph.output] == [name]
        np.testing.assert_allclose(_ort(proto, (x,))[0], model(Tensor(x)).data, atol=1e-12)


# ----------------------------------------------------------------------------
# properties that no row states
# ----------------------------------------------------------------------------

def test_batchnorm_statistics_are_frozen_at_export():
    row = next(r for r in ROWS if r.name == "BatchNorm1d")
    model, proto = M.export(row, np.float64)
    loaded = load_onnx(proto)
    fresh = row.make(np.random.default_rng(7), 5)
    want = _outputs(model, fresh)[0]
    model.running_mean += 99.0
    assert not np.allclose(_outputs(model, fresh)[0], want)
    np.testing.assert_allclose(_outputs(loaded, fresh)[0], want, atol=1e-12)
    np.testing.assert_allclose(_ort(proto, fresh)[0], want, atol=1e-12)


def test_shared_weights_are_in_the_file_once():
    row = next(r for r in ROWS if r.name == "SiameseNetwork")
    model, proto = M.export(row, np.float64)
    assert sorted(i.name for i in proto.graph.initializer) == sorted(model.state_dict())
    assert len(model.state_dict()) == 4


def test_input_and_output_names_are_in_the_file():
    lstm = nn.LSTM(4, 5, rng=0)
    x = np.random.default_rng(1).standard_normal((3, 6, 4))
    proto = to_onnx(lstm, x, input_names=["tokens"], output_names=["seq", "h", "c"],
                    dtype=np.float64)
    assert [i.name for i in proto.graph.input] == ["tokens"]
    assert [o.name for o in proto.graph.output] == ["seq", "h", "c"]
    fresh = np.random.default_rng(2).standard_normal((3, 6, 4))
    got, want = _ort(proto, (fresh,)), _outputs(lstm, (fresh,))
    assert [g.shape for g in got] == [(3, 6, 5), (3, 5), (3, 5)]
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, atol=1e-12)


def test_advanced_indexing_names_the_operation():
    class Fancy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(5, 3, rng=0)

        def forward(self, x):
            return self.w(x[[0, 2, 3]])

    with pytest.raises(NotImplementedError, match="getitem with an index of type list"):
        to_onnx(Fancy(), _data(0, 4, 5))


def test_trained_mlp_classifier_network_matches_predict():
    from nupyml.nn import MLPClassifier

    rng = np.random.default_rng(0)
    X = rng.standard_normal((90, 4))
    y = np.digitize(X[:, 0] + X[:, 1], [-0.5, 0.5])
    clf = MLPClassifier(hidden_layer_sizes=(8,), max_iter=60, random_state=0).fit(X, y)
    proto = to_onnx(clf.model_, X[:3], dtype=np.float64, dynamic_axes={"input_0": {0: "batch"}})
    test = rng.standard_normal((25, 4))
    (scores,) = _ort(proto, (test,))
    np.testing.assert_array_equal(clf.classes_[scores.argmax(axis=1)], clf.predict(test))
    assert len(np.unique(clf.predict(test))) > 1


@pytest.mark.parametrize("names", [["input_0", "y"], ["y", "y"], ["a.weight", "y"],
                                   ["y", "bn.running_mean"]])
def test_an_output_name_that_is_taken_is_refused(names):
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(3, 2, rng=0)
            self.bn = nn.BatchNorm1d(2)

        def forward(self, x0, x1):
            return self.bn(self.a(x1)), x0 * 2.0

    x = np.ones((2, 3))
    with pytest.raises(ValueError, match="output name .* is also the name"):
        to_onnx(Two(), (x, x), output_names=names)
