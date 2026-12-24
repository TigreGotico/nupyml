"""A graph traced at one length gives the values of nupyml at other lengths."""
import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnx_models as M  # noqa: E402
from nupyml import nn  # noqa: E402
from nupyml.autograd import Tensor  # noqa: E402
from nupyml.export import load_onnx, to_onnx  # noqa: E402

LENGTHS = (1, 2, 7, 50)
BATCHES = (1, 5)
TRACED = 4


class WithState(nn.Module):
    """A recurrent layer with a given start state, read in one direction."""

    def __init__(self, layer, reverse):
        super().__init__()
        self.layer, self.reverse = layer, reverse

    def forward(self, x, h, c=None):
        state = h if c is None else (h, c)
        out, last = self.layer(x, state, reverse=self.reverse)
        final = last if c is None else Tensor.concatenate(last, axis=1)
        return out, final


def sequences(width):
    return lambda rng, batch, steps: (rng.standard_normal((batch, steps, width)),)


def with_states(n_states):
    def make(rng, batch, steps):
        return (rng.standard_normal((batch, steps, 3)),
                *(rng.standard_normal((batch, 4)) for _ in range(n_states)))
    return make


def tagger_ids(rng, batch, steps):
    return rng.integers(0, 11, (batch, steps)), rng.integers(0, 9, (batch, steps, 6))


CASES = {
    "RNN": (lambda: nn.RNN(3, 4, rng=0), sequences(3)),
    "GRU": (lambda: nn.GRU(3, 4, rng=0), sequences(3)),
    "LSTM": (lambda: nn.LSTM(3, 4, rng=0), sequences(3)),
    "FastGRNN": (lambda: nn.FastGRNN(3, 4, rng=0), sequences(3)),
    "FastGRNNLowRank": (lambda: nn.FastGRNN(3, 4, w_rank=2, u_rank=2, rng=0), sequences(3)),
    "BidirectionalLSTM": (lambda: nn.Bidirectional(3, 4, rng=0), sequences(3)),
    "BidirectionalGRU": (lambda: nn.Bidirectional(3, 4, cell="gru", rng=0), sequences(3)),
    "SequenceTagger": (lambda: nn.SequenceTagger(
        11, 3, embed_dim=4, hidden_size=5, num_layers=2, num_chars=9, char_dim=4,
        char_filters=6, rng=0), tagger_ids),
    "PointNet": (lambda: nn.PointNet(3, 2, hidden=8, rng=0), sequences(3)),
    "TransformerDecoderLayer": (lambda: nn.TransformerDecoderLayer(8, 2, rng=0), sequences(8)),
    "PositionalEncoding": (lambda: nn.PositionalEncoding(8), sequences(8)),
}
for name, cls, n_states in (("RNN", nn.RNN, 1), ("GRU", nn.GRU, 1), ("LSTM", nn.LSTM, 2),
                            ("FastGRNN", nn.FastGRNN, 1)):
    for reverse in (False, True):
        CASES[f"{name}State{'Reverse' if reverse else ''}"] = (
            lambda cls=cls, reverse=reverse: WithState(cls(3, 4, rng=0), reverse),
            with_states(n_states))


def random_weights(model):
    """All weights differ. A new layer has equal biases, which hide a wrong gate order."""
    rng = np.random.default_rng(6)
    for p in model.parameters():
        p.data = rng.normal(0, 0.6, p.data.shape)
    return model


def export(name, dtype):
    build, make = CASES[name]
    model = random_weights(build())
    model.eval()
    example = make(np.random.default_rng(1), 3, TRACED)
    axes = {}
    for i, x in enumerate(example):
        # a state has no time axis
        is_state = name.split("State")[0] != name and i > 0
        axes[f"input_{i}"] = {0: "batch"} if is_state else {0: "batch", 1: "seq"}
    return model, make, to_onnx(model, example, dynamic_axes=axes, dtype=dtype)


# onnxruntime has RNN, GRU and LSTM for float32 only
SCANNED = [n for n in CASES if n.startswith(("FastGRNN", "PointNet", "Transformer", "Positional"))]


@pytest.mark.parametrize("name, dtype, tolerance",
                         [(n, np.float32, 1e-5) for n in CASES]
                         + [(n, np.float64, 1e-9) for n in SCANNED])
def test_one_graph_serves_every_length(name, dtype, tolerance):
    model, make, proto = export(name, dtype)
    for steps in LENGTHS:
        for batch in BATCHES:
            fresh = make(np.random.default_rng(steps * 10 + batch), batch, steps)
            got, want = M.run(proto, fresh), M.reference(model, fresh)
            assert len(got) == len(want)
            for g, w in zip(got, want):
                assert g.shape == w.shape, (steps, batch)
                assert np.abs(g - w).max() <= tolerance, (steps, batch, np.abs(g - w).max())


@pytest.mark.parametrize("name", CASES)
def test_load_onnx_runs_a_graph_at_another_length(name):
    model, make, proto = export(name, np.float32)
    fresh = make(np.random.default_rng(3), 2, 7)
    got = load_onnx(proto)(*fresh)
    got = got if isinstance(got, tuple) else (got,)
    for g, w in zip(got, M.reference(model, fresh)):
        np.testing.assert_allclose(g.data, w, atol=1e-5)


@pytest.mark.parametrize("name, operator", [("RNN", "RNN"), ("GRU", "GRU"), ("LSTM", "LSTM"),
                                            ("FastGRNN", "Scan")])
def test_a_recurrent_layer_is_one_operator(name, operator):
    _, _, proto = export(name, np.float32)
    ops = [node.op_type for node in proto.graph.node]
    assert ops.count(operator) == 1
    assert len(ops) < 40  # the unrolled graph has some ten nodes for each step


@pytest.mark.parametrize("name", ["RNN", "GRU", "LSTM"])
def test_a_float64_file_keeps_the_unrolled_graph(name):
    with pytest.raises(ValueError, match="use dtype=np.float32"):
        export(name, np.float64)
    build, make = CASES[name]
    model = build()
    example = make(np.random.default_rng(1), 3, TRACED)
    proto = to_onnx(model, example, dtype=np.float64)
    got, want = M.run(proto, example)[0], M.reference(model, example)[0]
    np.testing.assert_allclose(got, want, atol=1e-9)


@pytest.mark.parametrize("axes, rows", [({0: "batch"}, TRACED), ({0: "batch", 1: "seq"}, 5000)])
def test_the_file_holds_the_whole_position_table_only_for_a_dynamic_length(axes, rows):
    model = nn.PositionalEncoding(8)
    x = np.random.default_rng(1).standard_normal((3, TRACED, 8))
    proto = to_onnx(model, x, dynamic_axes={"input_0": axes}, dtype=np.float32)
    assert max(t.dims[1] for t in proto.graph.initializer if len(t.dims) == 3) == rows
    (got,), (want,) = M.run(proto, (x,)), M.reference(model, (x,))
    np.testing.assert_allclose(got, want, atol=1e-5)
    np.testing.assert_allclose(load_onnx(proto)(x).data, want, atol=1e-5)


class Call(nn.Module):
    """``call(layer, x, own)`` with a trained array ``own`` of one row."""

    def __init__(self, layer, call):
        super().__init__()
        self.layer, self.call = layer, call
        self.own = nn.Parameter(np.random.default_rng(4).standard_normal((1, 4)))

    def forward(self, x):
        return self.call(self.layer, x, self.own)


def assert_exports(model, steps=(TRACED,), axes={0: "batch"}, batch=3):
    rng = np.random.default_rng(5)
    proto = to_onnx(model, rng.standard_normal((batch, TRACED, 3)), dynamic_axes={"input_0": axes})
    for n in steps:
        x = (rng.standard_normal((5, n, 3)),)
        for got, want in zip(M.run(proto, x), M.reference(model, x)):
            np.testing.assert_allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("batch", [2, 3])       # the second trace of 2 rows has 1
@pytest.mark.parametrize("layer, call", [
    (nn.RNN, lambda layer, x, own: layer(x, h0=own)),
    (nn.GRU, lambda layer, x, own: layer(x, h0=own)),
    (nn.LSTM, lambda layer, x, own: layer(x, state=(own, own * 2.0)))])
def test_a_trained_start_state_of_one_row(layer, call, batch):
    model = Call(random_weights(layer(3, 4)), call)
    assert_exports(model, LENGTHS, {0: "batch", 1: "seq"}, batch)


@pytest.mark.parametrize("cls", [nn.RNN, nn.GRU, nn.FastGRNN])
def test_the_start_state_by_name(cls):
    model = Call(random_weights(cls(3, 4)),
                 lambda layer, x, own: layer(x, h0=x[:, 0, :1] * own))
    assert_exports(model, LENGTHS, {0: "batch", 1: "seq"})


class Doubled(nn.FastGRNNCell):
    def _step(self, x, h):
        return super()._step(x, h) * 2.0


def test_a_layer_with_other_equations_is_unrolled():
    layer = random_weights(nn.FastGRNN(3, 4))
    layer.cell.__class__ = Doubled
    assert_exports(layer)
    layer = random_weights(nn.GRU(3, 4))
    forward = layer.forward
    layer.forward = lambda x: forward(x * 2.0)
    assert_exports(layer)
    layer = random_weights(nn.RNN(3, 4))
    step = layer._step
    layer._step = lambda *args: step(*args) * 2.0
    assert_exports(layer)
    layer = random_weights(nn.FastGRNN(3, 4))
    cell_step = layer.cell._step
    layer.cell._step = lambda x, h: cell_step(x, h) * 2.0
    assert_exports(layer)


@pytest.mark.parametrize("op, gates, attrs", [
    ("RNN", 1, {"activations": ["Tanh"]}),
    ("GRU", 3, {"activations": ["Sigmoid", "Tanh"], "linear_before_reset": 1}),
    ("LSTM", 4, {"activations": ["Sigmoid", "Tanh", "Tanh"]})])
def test_load_onnx_reads_a_recurrent_operator_of_another_tool(op, gates, attrs):
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 3, 2)).astype(np.float32)
    shapes = {"w": (1, gates * 5, 2), "r": (1, gates * 5, 5), "b": (1, 2 * gates * 5)}

    def model(names, **more):
        weights = [numpy_helper.from_array(rng.standard_normal(shapes[n]).astype(np.float32), n)
                   for n in names]
        node = helper.make_node(op, ["x", *names], ["y"], hidden_size=5, **attrs, **more)
        graph = helper.make_graph(
            [node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, (4, 1, 3, 5))], weights)
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)

    for names in (["w", "r", "b"], ["w", "r"]):
        proto = model(names)
        np.testing.assert_allclose(load_onnx(proto)(x).data, M.run(proto, (x,))[0], atol=1e-5)
    with pytest.raises(NotImplementedError, match=op):
        load_onnx(model(["w", "r"], clip=0.5))(x)


@pytest.mark.parametrize("name", ["RNN", "GRU", "LSTM", "FastGRNN", "FastGRNNLowRank",
                                  "BidirectionalGRU", "LSTMStateReverse", "PointNet"])
def test_a_loaded_file_has_the_gradients_of_the_module(name):
    model, make, proto = export(name, np.float32)
    loaded = load_onnx(proto)
    fresh = make(np.random.default_rng(3), 2, 7)
    for module in (model, loaded):
        outputs = module(*fresh)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        # LSTM gives (out, (h, c)) and its file gives three outputs
        leaves = [t for o in outputs for t in (o if isinstance(o, tuple) else (o,))]
        sum((t * t).sum() for t in leaves).backward()
    trained = dict(loaded.named_parameters())
    for key, parameter in model.named_parameters():
        match = [p for n, p in trained.items() if n.split("weights.")[-1] == key]
        assert len(match) == 1, (key, list(trained))
        assert np.abs(parameter.grad).max() > 0, key
        np.testing.assert_allclose(match[0].grad, parameter.grad, rtol=1e-4, atol=1e-5)


def test_the_gradient_of_pointnet_is_that_of_the_mlp_on_the_flat_points():
    model = nn.PointNet(3, 2, hidden=8, rng=0)
    x = np.random.default_rng(1).standard_normal((3, 5, 3))
    points = Tensor(x, requires_grad=True)
    (model(points) ** 2).sum().backward()
    got = [points.grad] + [p.grad.copy() for p in model.parameters()]
    model.zero_grad()

    flat = Tensor(x.reshape(15, 3), requires_grad=True)
    first, second = model.point_mlp
    head, out = model.head
    pooled = second(first(flat).relu()).reshape(3, 5, -1).max(axis=1)
    (out(head(pooled).relu()) ** 2).sum().backward()
    want = [flat.grad.reshape(x.shape)] + [p.grad for p in model.parameters()]
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12)


class Branch(nn.Module):
    def forward(self, x):
        return x * 2.0 if x.data[0, 0] > 0 else x


def test_another_structure_error_of_a_float64_file_does_not_name_float32():
    with pytest.raises(ValueError, match="graph structure depends on the input") as error:
        to_onnx(Branch(), -np.ones((3, 4)), dtype=np.float64)
    assert "float32" not in str(error.value)


def scan_model(inputs, outputs, inner=False, **more):
    from onnx import TensorProto, helper, numpy_helper

    def value(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    two = [numpy_helper.from_array(np.float32([2.0]), "two")]
    body = helper.make_graph(
        [helper.make_node("Add", ["s", "x"], ["t"]), helper.make_node("Mul", ["t", "two"], ["n"]),
         helper.make_node("Identity", ["n"], ["row"])],
        "body", [value("s", [2]), value("x", [2])], [value("n", [2]), value("row", [2])],
        two if inner else [])
    node = helper.make_node("Scan", ["start", "xs"], ["last", "rows"], body=body, num_scan_inputs=1,
                            scan_input_directions=inputs, scan_output_directions=outputs, **more)
    graph = helper.make_graph([node], "g", [value("start", [2]), value("xs", [None, 2])],
                              [value("last", [2]), value("rows", [None, 2])], [] if inner else two)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


@pytest.mark.parametrize("direction", [0, 1])
def test_load_onnx_reads_a_scan_of_another_tool(direction):
    proto = scan_model([direction], [direction])
    inputs = (np.zeros(2, np.float32), np.arange(6, dtype=np.float32).reshape(3, 2))
    for got, expected in zip(load_onnx(proto)(*inputs), M.run(proto, inputs)):
        np.testing.assert_allclose(got.data, expected, atol=1e-5)
    with pytest.raises(ValueError, match="at least one time step"):
        load_onnx(proto)(inputs[0], inputs[1][:0])


@pytest.mark.parametrize("arguments", [
    dict(inputs=[1], outputs=[0]), dict(inputs=[0], outputs=[1]),
    dict(inputs=[0], outputs=[0], inner=True), dict(inputs=[0], outputs=[0], scan_input_axes=[0])])
def test_load_onnx_refuses_another_form_of_scan(arguments):
    with pytest.raises(NotImplementedError, match="Scan"):
        load_onnx(scan_model(**arguments))


@pytest.mark.parametrize("op, x, arguments", [
    ("Squeeze", np.ones((2, 3, 1), np.float32), [np.int64([-1])]),
    ("Range", np.array(0.5, np.float32), [np.float32(2.0), np.float32(0.5)])])
def test_load_onnx_reads_squeeze_and_range_of_another_tool(op, x, arguments):
    from onnx import TensorProto, helper, numpy_helper
    rest = [numpy_helper.from_array(np.asarray(a), f"a{i}") for i, a in enumerate(arguments)]
    graph = helper.make_graph(
        [helper.make_node(op, ["x", *(r.name for r in rest)], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], rest)
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    expected = M.run(proto, (x,))[0]
    got = load_onnx(proto)(x)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got.data, expected)


@pytest.mark.parametrize("cls", [nn.RNN, nn.GRU, nn.LSTM, nn.FastGRNN])
def test_a_call_with_lengths_keeps_the_mask(cls):
    class Padded(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = random_weights(cls(3, 4, rng=0))

        def forward(self, x):
            return self.layer(x, lengths=np.array([2, 5, 3]))[0]

    model, x = Padded(), np.random.default_rng(5).standard_normal((3, 5, 3))
    got = M.run(to_onnx(model, x), (x.astype(np.float32),))[0]
    np.testing.assert_allclose(got, model(x).data, atol=1e-5)
    assert (got[0, 2:] == 0).all()


def recurrent_model(op, **more):
    """One ``op`` node with random weights."""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(9)
    blocks = {"RNN": 1, "GRU": 3, "LSTM": 4}[op]
    weights = [numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)
               for name, shape in (("w", (1, 4 * blocks, 3)), ("r", (1, 4 * blocks, 4)))]
    if op == "GRU":
        more.setdefault("linear_before_reset", 1)
    node = helper.make_node(op, ["x", "w", "r"], ["y"], **{"hidden_size": 4, **more})
    graph = helper.make_graph(
        [node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], weights)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


@pytest.mark.parametrize("op", ["RNN", "GRU", "LSTM"])
def test_load_onnx_reads_a_recurrent_node_of_another_tool(op):
    proto = recurrent_model(op)
    x = np.random.default_rng(2).standard_normal((5, 2, 3)).astype(np.float32)
    expected = M.run(proto, (x,))[0]
    np.testing.assert_allclose(load_onnx(proto)(x).data, expected, atol=1e-5)
    # ONNX makes hidden_size optional; onnxruntime does not
    without = load_onnx(recurrent_model(op, hidden_size=None))
    np.testing.assert_allclose(without(x).data, expected, atol=1e-5)
    with pytest.raises(ValueError, match="at least one time step"):
        load_onnx(proto)(x[:0])


@pytest.mark.parametrize("op, name", [("RNN", "layout"), ("LSTM", "input_forget")])
def test_load_onnx_reads_a_default_that_is_written_out(op, name):
    proto = recurrent_model(op, **{name: 0})
    x = np.random.default_rng(2).standard_normal((5, 2, 3)).astype(np.float32)
    np.testing.assert_allclose(load_onnx(proto)(x).data, M.run(recurrent_model(op), (x,))[0], atol=1e-5)


@pytest.mark.parametrize("op, name, value", [
    ("RNN", "clip", 0.5), ("GRU", "layout", 1), ("LSTM", "input_forget", 1),
    ("RNN", "activations", ["Relu"]), ("GRU", "linear_before_reset", 0),
    ("LSTM", "direction", "bidirectional")])
def test_load_onnx_refuses_a_recurrent_attribute_by_name(op, name, value):
    proto = recurrent_model(op, **{name: value})
    with pytest.raises(NotImplementedError, match=name):
        load_onnx(proto)(np.zeros((2, 2, 3), np.float32))


def test_load_onnx_reads_squeeze_with_no_axes():
    from onnx import TensorProto, helper
    graph = helper.make_graph(
        [helper.make_node("Squeeze", ["x"], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    assert load_onnx(proto)(np.ones((1, 3, 1), np.float32)).shape == (3,)


def test_pointnet_refuses_one_cloud_without_a_batch_axis():
    with pytest.raises(ValueError, match="batch, n_points, point_dim"):
        nn.PointNet(3, 2, hidden=8, rng=0)(np.ones((8, 3)))


def test_load_onnx_counts_the_steps_of_a_float_range_in_double_precision():
    from onnx import TensorProto, helper
    limits = [np.asarray(v, np.float32) for v in (0.0, 0.3, 0.1)]
    graph = helper.make_graph(
        [helper.make_node("Range", ["start", "limit", "delta"], ["y"])], "g",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, []) for n in ("start", "limit", "delta")],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    expected = M.run(proto, limits)[0]
    assert len(expected) == 4        # 0.3 / 0.1 in float32 is above 3 before it is rounded
    np.testing.assert_allclose(load_onnx(proto)(*limits).data, expected)


@pytest.mark.parametrize("op, name", [("RNN", "sequence_lens"), ("GRU", "sequence_lens"),
                                      ("LSTM", "sequence_lens"), ("LSTM", "P")])
def test_load_onnx_refuses_a_recurrent_input_by_name(op, name):
    from onnx import numpy_helper
    proto = recurrent_model(op)
    given = {"sequence_lens": np.int32([2, 1]), "P": np.ones((1, 12), np.float32)}[name]
    proto.graph.initializer.append(numpy_helper.from_array(given, name))
    proto.graph.node[0].input.extend(["", name] if name == "sequence_lens" else [""] * 4 + [name])
    x = np.ones((2, 2, 3), np.float32)
    assert np.isfinite(M.run(proto, (x,))[0]).all()      # a valid file
    with pytest.raises(NotImplementedError, match=name):
        load_onnx(proto)(x)
