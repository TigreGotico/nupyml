"""Each operator that ``load_onnx`` reads is right or refused by name.

The oracles are the node tests of ``onnx`` (a model with its inputs and
expected outputs) and, for the forms that they do not have, onnxruntime or the
formula of the ONNX text.
"""
import math
import warnings

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnx_models as M  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from nupyml.autograd import Tensor, gradcheck  # noqa: E402
from nupyml.export import load_onnx  # noqa: E402
from nupyml.export.onnx import _RUN  # noqa: E402

OPERATORS = sorted({*_RUN, "Scan"})
# the node tests of GRU all use linear_before_reset=0, which is refused
ALL_REFUSED = {"GRU"}
# the node tests of the oldest onnx that nupyml accepts; a new reader needs its count here
NODE_TESTS = {
    "Abs": 1, "Add": 3, "AveragePool": 19, "Cast": 43, "Clip": 11, "Concat": 12, "Conv": 6,
    "Div": 4, "Equal": 4, "Exp": 2, "Expand": 2, "GRU": 4, "Gather": 4, "Greater": 2,
    "GreaterOrEqual": 2, "Identity": 5, "LSTM": 4, "LeakyRelu": 3, "Less": 2, "LessOrEqual": 2,
    "Log": 2, "LogSoftmax": 7, "MatMul": 3, "MaxPool": 19, "Mul": 4, "Neg": 2, "Not": 3,
    "Pad": 6, "Pow": 12, "RNN": 4, "Range": 2, "ReduceMax": 10, "ReduceSum": 12, "Relu": 1,
    "Reshape": 10, "Scan": 2, "Shape": 10, "Sigmoid": 2, "Slice": 8, "Softmax": 7, "Sqrt": 2,
    "Squeeze": 2, "Sub": 4, "Tanh": 2, "Transpose": 7, "Unsqueeze": 7, "Where": 2}


@pytest.fixture(scope="module")
def node_cases():
    from onnx.backend.test.case.node import collect_testcases

    with warnings.catch_warnings():     # the generators of onnx divide by zero on purpose
        warnings.simplefilter("ignore")
        cases = collect_testcases(None)
    found = {}
    for case in cases:
        nodes = case.model.graph.node
        if len(nodes) == 1 and not nodes[0].domain:
            found.setdefault(nodes[0].op_type, []).append(case)
    return found


def arrays(values):
    return [numpy_helper.to_array(v) if isinstance(v, TensorProto) else np.asarray(v)
            for v in values]


def as_declared(model, inputs):
    """False for data of bfloat16 and such types that an older ``onnx`` gives as integers."""
    return all(a.dtype.kind not in "iu" or "int" in str(helper.tensor_dtype_to_np_dtype(
        v.type.tensor_type.elem_type)) for v, a in zip(model.graph.input, inputs)
        if v.type.HasField("tensor_type"))


def assert_same(got, expected):
    got = got if isinstance(got, tuple) else (got,)
    assert len(got) >= len(expected)
    for g, e in zip(got, expected):
        g = g.data if isinstance(g, Tensor) else np.asarray(g)
        assert g.shape == e.shape
        if e.dtype.kind == "f":
            np.testing.assert_allclose(g.astype(float), e.astype(float), rtol=1e-3, atol=1e-6)
        else:
            np.testing.assert_array_equal(g, e)


@pytest.mark.parametrize("op", OPERATORS)
def test_the_node_tests_of_onnx(node_cases, op):
    ran, right, wrong = 0, 0, []
    for case in node_cases.get(op, []):
        try:
            for inputs, outputs in case.data_sets:
                if not as_declared(case.model, arrays(inputs)):
                    break
                assert_same(load_onnx(case.model)(*arrays(inputs)), arrays(outputs))
            else:
                ran, right = ran + 1, right + 1
        except NotImplementedError as error:
            ran += 1
            if op not in str(error):
                wrong.append(f"{case.name}: {error}")
        except Exception as error:
            wrong.append(f"{case.name}: {type(error).__name__}: {error}")
    assert not wrong, "\n".join(wrong)
    assert ran >= NODE_TESTS[op]
    assert right or op in ALL_REFUSED


def model(op, inputs, opset=17, **attributes):
    """One node; ``inputs`` are arrays, and ``None`` is an optional input left out."""
    names = ["" if a is None else f"x{i}" for i, a in enumerate(inputs)]
    node = helper.make_node(op, names, ["y"], **attributes)
    given = [helper.make_tensor_value_info(n, helper.np_dtype_to_tensor_dtype(a.dtype), a.shape)
             for n, a in zip(names, inputs) if a is not None]
    graph = helper.make_graph([node], "g", given, [helper.make_empty_tensor_value_info("y")])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=9)


X = np.random.default_rng(0).standard_normal((2, 3, 4)).astype(np.float32)
P = np.random.default_rng(1).standard_normal((1, 2, 4, 4)).astype(np.float32)
I = np.array([[7, -7, 8], [-9, 5, -5]], dtype=np.int64)
D = np.array([[2, 2, -3], [4, -2, 3]], dtype=np.int64)


def ints(*values):
    return np.array(values, dtype=np.int64)


CASES = {
    "int-div": ("Div", [I, D], {}),
    "int-div-int32": ("Div", [I.astype(np.int32), D.astype(np.int32)], {}),
    "int-mul-broadcast": ("Mul", [I, D[:1]], {}),
    "int-reduce-sum": ("ReduceSum", [I, ints(1)], {}),
    "int-matmul": ("MatMul", [I, D.T], {}),
    "bool-where": ("Where", [I > 0, I, D], {}),
    "gather-scalar-negative-axis": ("Gather", [X, np.array(1)], dict(axis=-1)),
    "gather-scalar-negative-index": ("Gather", [X, np.array(-1)], dict(axis=-2)),
    "gather-array-negative-axis": ("Gather", [X, ints(2, -1, 0)], dict(axis=-1)),
    "gather-matrix-axis-1": ("Gather", [X, I % 3], dict(axis=1)),
    "gather-ints": ("Gather", [I, np.array(1)], dict(axis=-1)),
    "softmax-11": ("Softmax", [X], dict(opset=11)),
    "softmax-11-axis-1": ("Softmax", [X], dict(opset=11, axis=1)),
    "softmax-11-last-axis": ("Softmax", [X], dict(opset=11, axis=-1)),
    "logsoftmax-11-axis-1": ("LogSoftmax", [X], dict(opset=11, axis=1)),
    "softmax-13": ("Softmax", [X], dict(opset=13, axis=1)),
    "clip-no-min": ("Clip", [X, None, np.array(0.5, np.float32)], {}),
    "clip-10": ("Clip", [X], dict(opset=10, min=-0.5)),
    "slice-9": ("Slice", [X], dict(opset=9, starts=[1], ends=[3], axes=[2])),
    "slice-backwards-from-before-the-start": (
        "Slice", [X, ints(-100), ints(-100), ints(2), ints(-1)], {}),
    "slice-backwards-to-the-start": (
        "Slice", [X, ints(100), ints(-100), ints(-1), ints(-2)], {}),
    "pad-9": ("Pad", [X], dict(opset=9, pads=[0, 1, 0, 0, 1, 0])),
    "pad-negative": ("Pad", [X, ints(0, -1, 1, 0, 0, -1)], {}),
    "reduce-max-no-axes": ("ReduceMax", [X], dict(keepdims=0)),
    "reduce-max-11": ("ReduceMax", [X], dict(opset=11, axes=[-1])),
    "reduce-sum-11": ("ReduceSum", [X], dict(opset=11, axes=[0, 2], keepdims=0)),
    "reduce-sum-rank-0": ("ReduceSum", [np.array(2.0, np.float32)], {}),
    "reduce-sum-empty": ("ReduceSum", [np.zeros((0, 3), np.float32), ints(0)], {}),
    "unsqueeze-11": ("Unsqueeze", [X], dict(opset=11, axes=[0, -1])),
    "squeeze-no-axes": ("Squeeze", [X[:1, :1]], {}),
    "transpose-no-perm": ("Transpose", [X], {}),
    "leaky-relu-default": ("LeakyRelu", [X], {}),
    "pow-negative-base": ("Pow", [X, np.array(2.0, np.float32)], {}),
    "pow-one-element-exponent": ("Pow", [np.array(3.0, np.float32), np.float32([2])], {}),
    "int-pow-int": ("Pow", [D, ints(2)], {}),
    "shape-negative-start": ("Shape", [X], dict(start=-2)),
    "cast-to-int64": ("Cast", [X * 3], dict(to=TensorProto.INT64)),
    "cast-int-to-float": ("Cast", [I], dict(to=TensorProto.FLOAT)),
    "cast-bool-to-float": ("Cast", [I > 0], dict(to=TensorProto.FLOAT)),
    "cast-float-to-float": ("Cast", [X], dict(to=TensorProto.FLOAT)),
    "cast-float-to-double": ("Cast", [X], dict(to=TensorProto.DOUBLE)),
    "max-pool-no-strides": ("MaxPool", [P], dict(kernel_shape=[2, 2])),
}


@pytest.mark.parametrize("name", CASES)
def test_a_form_that_the_node_tests_lack(name):
    op, inputs, options = CASES[name]
    given = [a for a in inputs if a is not None]
    proto = model(op, inputs, **options)
    assert_same(load_onnx(proto)(*given), M.run(proto, given))


@pytest.mark.parametrize("shape", [(), (1,)], ids=["scalar", "one-element"])
@pytest.mark.parametrize("dtype, start, limit, delta", [
    (np.float32, 0.1, 0.4, 0.1), (np.float32, 0.0, 0.3, 0.1), (np.float64, 1.0, 0.0, -0.3),
    (np.int64, 1, 8, 3), (np.int64, 3, 1, 1)])
def test_range_has_the_elements_of_the_onnx_text(dtype, start, limit, delta, shape):
    """n = max(ceil((limit - start) / delta), 0), counted in double precision for floats.

    onnxruntime 1.20 gives another count for some float32 ranges, so it is not the oracle.
    """
    inputs = [np.full(shape, v, dtype) for v in (start, limit, delta)]
    low, high, step = (v.item() for v in inputs)
    expected = np.array([low + i * step for i in range(max(math.ceil((high - low) / step), 0))],
                        dtype)
    assert_same(load_onnx(model("Range", inputs))(*inputs), [expected])


@pytest.mark.parametrize("op, inputs, options, match", [
    ("Pow", [X, X], {}, "one number"),
    ("Range", [np.float32([0, 1]), np.float32(4), np.float32(1)], {}, "more than one"),
    ("Cast", [X], dict(to=TensorProto.FLOAT16), "round or overflow"),
    ("Cast", [X.astype(float)], dict(to=TensorProto.FLOAT), "round or overflow"),
    ("MaxPool", [X], dict(kernel_shape=[2]), "batch, channels"),
    ("Conv", [P, P], dict(group=2), "group"),
    ("Pad", [X, ints(0, 1, 0, 0, 1, 0)], dict(mode="edge"), "mode"),
    ("Softmax", [X], dict(hardness=1.0), "hardness")])
def test_a_refused_form_names_the_operator(op, inputs, options, match):
    with pytest.raises(NotImplementedError, match=f"ONNX {op} .*{match}"):
        load_onnx(model(op, inputs, **options))(*inputs)


@pytest.mark.parametrize("op, inputs, options", [
    ("Gather", [ints(2, 0)], dict(axis=-1)), ("Pad", [ints(0, -1, 1, 0, 0, 1)], {}),
    ("Softmax", [], dict(opset=11, axis=1)), ("Slice", [ints(2), ints(-4), ints(2), ints(-1)], {}),
    ("Cast", [], dict(to=TensorProto.DOUBLE))],
    ids=["gather", "pad", "softmax-11", "slice", "cast"])
def test_the_gradient_of_a_reader(op, inputs, options):
    loaded = load_onnx(model(op, [X, *inputs], **options))
    x = Tensor(X.astype(float), requires_grad=True)
    assert gradcheck(lambda x: loaded(x, *inputs) * loaded(x, *inputs), [x])
