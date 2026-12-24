"""Write a module as an ONNX file. ``onnx`` is imported when a function runs."""
import json

import numpy as np

from ..autograd import Tensor
from ..autograd import functional as F
from ..nn.module import Module, Parameter
from ..sequence._base import SequenceTagger
from ..version import VERSION_STR
from .estimators import estimator_graph
from .graph import Graph
from .recurrent import RUNNERS
from .sequence import sequence_graph
from .trace import TO_BOOL, trace

SUPPORTED_OPSETS = range(13, 18)
CONSTANTS_KEY = "nupyml_constants"


def _element_type(array_dtype, dtype):
    """The ONNX element type of an array: floats take ``dtype``, int16 and int32 stay."""
    if array_dtype.kind == "f":
        return np.dtype(dtype)
    if array_dtype.kind == "b" or array_dtype in (np.int16, np.int32):
        return array_dtype
    return np.dtype(np.int64)


def _initializer(name, array, dtype):
    from onnx import numpy_helper

    return numpy_helper.from_array(array.astype(_element_type(array.dtype, dtype)), name)


def _value_info(entry, dtype):
    from onnx import helper

    name, array_dtype, shape = entry
    return helper.make_tensor_value_info(
        name, helper.np_dtype_to_tensor_dtype(_element_type(array_dtype, dtype)),
        list(shape))


def _check_float_values(graph, dtype):
    """Refuse a value that the float type of the file turns into inf, or a divisor into 0."""
    divisors = {inputs[1] for op, inputs, _, _ in graph.nodes if op == "Div"}
    for name, array in graph.initializers.items():
        if array.dtype.kind != "f":
            continue
        with np.errstate(over="ignore", under="ignore"):
            cast = array.astype(dtype)
        if (np.isfinite(array) & ~np.isfinite(cast)).any():
            raise ValueError(f"a value of the graph is outside the range of {np.dtype(dtype).name}; "
                             "export with dtype=np.float64")
        if name in divisors and ((array != 0) & (cast == 0)).any():
            raise ValueError(f"a divisor of the graph is 0 in {np.dtype(dtype).name}; "
                             "export with dtype=np.float64")


def _graph_proto(graph, name, dtype):
    """A ``GraphProto``; a ``Graph`` in a node attribute becomes a subgraph."""
    from onnx import helper

    nodes = []
    for i, (op, inputs, outputs, attrs) in enumerate(graph.nodes):
        attrs = {key: _graph_proto(value, f"{op}_{i}_{key}", dtype)
                 if isinstance(value, Graph) else value for key, value in attrs.items()}
        nodes.append(helper.make_node(op, inputs, outputs, name=f"{op}_{i}", **attrs))
    return helper.make_graph(
        nodes, name,
        [_value_info(i, dtype) for i in graph.inputs],
        [_value_info(o, dtype) for o in graph.outputs],
        [_initializer(n, a, dtype) for n, a in graph.initializers.items()])


def graph_to_onnx(graph, path=None, *, dtype=np.float32, opset=17, metadata=None):
    """Build a checked ``ModelProto`` from a ``Graph``, and write it when ``path`` is given.

    Float arrays are written in ``dtype``; int16 and int32 arrays keep their
    type; other integers are int64. A ``Graph`` in a node attribute is a
    subgraph (the body of ``Scan``). ``metadata`` is a dict of strings for
    ``metadata_props``.
    """
    import onnx
    from onnx import helper

    if opset not in SUPPORTED_OPSETS:
        raise ValueError(f"opset {opset} is not supported; use one of "
                         f"{SUPPORTED_OPSETS.start} to {SUPPORTED_OPSETS.stop - 1}")
    if np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError("dtype must be np.float32 or np.float64")
    _check_float_values(graph, dtype)
    proto = helper.make_model(
        _graph_proto(graph, "nupyml", dtype),
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="nupyml", producer_version=VERSION_STR)
    proto.ir_version = 9
    metadata = dict(metadata or {})
    if graph.constants is not None:
        metadata[CONSTANTS_KEY] = json.dumps(graph.constants)
    for key, value in metadata.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, str(value)
    onnx.checker.check_model(proto, full_check=True)
    if path is not None:
        onnx.save(proto, str(path))
    return proto


def _reject_module_arguments(what, **given):
    given = [name for name, value in given.items() if value is not None]
    if given:
        raise TypeError(f"{what} takes no {', '.join(given)}: it needs no example input; "
                        "give the file as path=")


def to_onnx(obj, example_inputs=None, path=None, *, input_names=None, output_names=None,
            dynamic_axes=None, dtype=np.float32, opset=17, **options):
    """Export a module, a fitted sequence tagger or a fitted estimator to ONNX.

    Returns the ``ModelProto``. A ``Module`` needs ``example_inputs`` (an array
    or a tuple of arrays); see ``trace`` for ``dynamic_axes`` and for the errors
    that a module can raise. A sequence tagger needs no example input;
    ``options`` go to ``sequence_graph`` (``weights``, ``decode``) and the file
    is float32. An estimator needs no example input and no option; see
    ``estimator_graph`` for the classes and the outputs, and ``dtype`` for the
    float type of the file. Writes the file when ``path`` is given. Any other
    object raises ``TypeError``.
    """
    if isinstance(obj, Module):
        if options:
            raise TypeError(f"unknown keyword arguments for a module: {', '.join(options)}")
        graph = trace(obj, example_inputs, input_names, output_names, dynamic_axes, dtype)
        return graph_to_onnx(graph, path, dtype=dtype, opset=opset)
    arguments = {"example_inputs": example_inputs, "input_names": input_names,
                 "output_names": output_names, "dynamic_axes": dynamic_axes}
    if isinstance(obj, SequenceTagger):
        _reject_module_arguments("a tagger", **arguments)
        graph, metadata = sequence_graph(obj, **options)
        return graph_to_onnx(graph, path, dtype=np.float32, opset=opset, metadata=metadata)
    graph = estimator_graph(obj)
    _reject_module_arguments("an estimator", **arguments)
    if options:
        raise TypeError(f"unknown keyword arguments for an estimator: {', '.join(options)}")
    return graph_to_onnx(graph, path, dtype=dtype, opset=opset)


# ----------------------------------------------------------------------------
# reading a file back
# ----------------------------------------------------------------------------

def _unsqueeze(x, axes):
    rank = x.ndim + len(axes)
    shape = list(x.shape)
    for axis in sorted(a % rank for a in axes):
        shape.insert(axis, 1)
    return x.reshape(shape)


def _reshape(x, shape):
    return x.reshape([x.shape[i] if s == 0 else int(s) for i, s in enumerate(shape)])


def _slice(x, starts, ends, axes, steps):
    index = [slice(None)] * x.ndim
    for start, end, axis, step in zip(starts, ends, axes, steps):
        index[int(axis)] = slice(int(start), int(end), int(step))
    return x[tuple(index)]


def _gather(data, indices, axis):
    if indices.ndim == 0:
        return data[(slice(None),) * axis + (int(indices),)]
    if axis != 0:
        raise NotImplementedError("Gather with an index array on an axis other than 0")
    return F.embedding(indices, data)


def _reduce(method):
    def run(x, axes=None, keepdims=1):
        axis = tuple(int(a) for a in axes) if axes is not None and len(axes) else None
        return getattr(x, method)(axis=axis, keepdims=bool(keepdims))
    return run


def _conv(x, weight, bias=None, strides=(1, 1), pads=(0, 0, 0, 0)):
    if strides[0] != strides[1] or len(set(pads)) != 1:
        raise NotImplementedError("Conv with different strides or pads per axis")
    return F.conv2d(x, weight, bias, stride=int(strides[0]), padding=int(pads[0]))


def _pool(function):
    def run(x, kernel_shape, strides):
        if kernel_shape[0] != kernel_shape[1] or strides[0] != strides[1]:
            raise NotImplementedError("pooling with different sizes per axis")
        return function(x, int(kernel_shape[0]), int(strides[0]))
    return run


def _pad(x, pads, value):
    half = len(pads) // 2
    return x.pad([(int(pads[i]), int(pads[half + i])) for i in range(half)], float(value))


def _clip(x, low=None, high=None):
    return x.clip(None if low is None else float(low), None if high is None else float(high))


def _cast(x, to):
    if to != TO_BOOL:
        raise NotImplementedError("Cast to a type other than bool")
    return Tensor.where(x, 1.0, 0.0)


def _range(start, limit, delta):
    if start.dtype.kind == "f":     # onnxruntime counts the steps in double precision
        start, limit, delta = float(start), float(limit), float(delta)
    return np.arange(start, limit, delta)


# Operators that ``to_onnx`` writes. Each takes the input values (tensors for
# data, arrays for shapes and indices) and the node attributes as keywords.
_RUN = {
    "Add": lambda a, b: a + b, "Sub": lambda a, b: a - b, "Mul": lambda a, b: a * b,
    "Div": lambda a, b: a / b, "Neg": lambda a: -a, "MatMul": lambda a, b: a @ b,
    "Sqrt": lambda a: a.sqrt(), "Pow": lambda a, e: a ** float(e),
    "Exp": lambda a: a.exp(), "Log": lambda a: a.log(), "Tanh": lambda a: a.tanh(),
    "Sigmoid": lambda a: a.sigmoid(), "Relu": lambda a: a.relu(), "Abs": lambda a: a.abs(),
    "Identity": lambda a: a, "Clip": _clip,
    "ReduceSum": _reduce("sum"),
    "ReduceMax": lambda x, keepdims=1, axes=None: _reduce("max")(x, axes, keepdims),
    "Reshape": _reshape, "Transpose": lambda x, perm: x.transpose(*perm),
    "Slice": _slice, "Gather": lambda d, i, axis=0: _gather(d, i, axis), "Pad": _pad,
    "Concat": lambda *xs, axis: Tensor.concatenate(xs, axis=axis),
    "Unsqueeze": lambda x, axes: _unsqueeze(x, [int(a) for a in axes]),
    "Where": lambda cond, a, b: Tensor.where(cond, a, b), "Cast": _cast,
    "Greater": lambda a, b: a > b, "GreaterOrEqual": lambda a, b: a >= b,
    "Less": lambda a, b: a < b, "LessOrEqual": lambda a, b: a <= b,
    "Equal": lambda a, b: a == b, "Not": lambda a: ~a,
    "Softmax": lambda x, axis: F.softmax(x, axis=axis),
    "LogSoftmax": lambda x, axis: F.log_softmax(x, axis=axis),
    "LeakyRelu": lambda x, alpha: F.leaky_relu(x, alpha),
    "Shape": lambda x: np.array(x.shape, dtype=np.int64),
    "Expand": lambda x, shape: x + np.zeros(tuple(int(i) for i in shape)),
    "Conv": _conv, "MaxPool": _pool(F.max_pool2d), "AveragePool": _pool(F.avg_pool2d),
    "Range": _range,
    "Squeeze": lambda x, axes=None: x.reshape(
        [n for i, n in enumerate(x.shape)
         if (n != 1 if axes is None else i not in {int(a) % x.ndim for a in axes})]),
    **RUNNERS,
}
_ARRAY_INPUTS = {"Reshape": (1,), "Slice": (1, 2, 3, 4), "Gather": (1,), "Pad": (1, 2),
                 "Unsqueeze": (1,), "ReduceSum": (1,), "Pow": (1,), "Clip": (1, 2), "Expand": (1,),
                 "Range": (0, 1, 2), "Squeeze": (1,)}


def _array(value):
    return value.data if isinstance(value, Tensor) else np.asarray(value)


_SCAN = {"body", "num_scan_inputs", "scan_input_directions", "scan_output_directions"}


def _scan(values, inputs, body, num_scan_inputs, scan_input_directions,
          scan_output_directions):
    """The ``Scan`` that a recurrent layer writes: scan axis 0, forward or reverse."""
    names, produced, nodes = body
    n_states = len(names) - num_scan_inputs
    states = [Tensor._wrap(values[name]) for name in inputs[:n_states]]
    sequences = [Tensor._wrap(values[name]) for name in inputs[n_states:]]
    if len(sequences[0].data) == 0:
        raise ValueError("a Scan needs at least one time step")
    steps = range(len(sequences[0].data))
    rows = {t: None for t in steps}
    for t in reversed(steps) if scan_input_directions[0] else steps:
        inner = dict(values)
        inner.update(zip(names, states + [sequence[t] for sequence in sequences]))
        _execute(nodes, inner)
        states = [inner[name] for name in produced[:n_states]]
        rows[t] = [inner[name] for name in produced[n_states:]]
    return (*states, *(Tensor.stack(column, axis=0) for column in zip(*rows.values())))


def _execute(nodes, values):
    """Run parsed nodes in order and write their outputs into ``values``."""
    for op_type, ins, outs, attrs in nodes:
        if op_type == "Scan":
            result = _scan(values, ins, **attrs)
        else:
            raw = _ARRAY_INPUTS.get(op_type, ())
            result = _RUN[op_type](*[
                None if not name else
                _array(values[name]) if i in raw else Tensor._wrap(values[name])
                for i, name in enumerate(ins)], **attrs)
        values.update(zip(outs, result if isinstance(result, tuple) else (result,)))


class OnnxModule(Module):
    """The graph of an ONNX file, run with ``Tensor`` operations so that it trains.

    Float initializers are ``Parameter`` s under their file names, except the
    exporter's constants; integer and bool initializers are arrays. ``constants``
    lists the names of the constants; when it is ``None`` (a file with no such
    list), the names that start with ``const_`` are constants.
    """

    def __init__(self, graph_proto, constants=None):
        from onnx import helper, numpy_helper

        super().__init__()
        arrays = {i.name: numpy_helper.to_array(i) for i in graph_proto.initializer}
        if constants is None:
            constants = [n for n in arrays if n.startswith("const_")]
        self.weights = {n: Parameter(a.astype(np.float64)) for n, a in arrays.items()
                        if a.dtype.kind == "f" and n not in constants}
        self._constants = {n: a for n, a in arrays.items() if n not in self.weights}
        self._inputs = [i.name for i in graph_proto.input]
        self._outputs = [o.name for o in graph_proto.output]
        def parse(graph):
            nodes = []
            for n in graph.node:
                attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                if n.op_type == "Scan":
                    body = attrs["body"]
                    directions = [*attrs.get("scan_input_directions", ()),
                                  *attrs.get("scan_output_directions", ())]
                    if attrs.keys() != _SCAN or len(set(directions)) != 1 or body.initializer:
                        raise NotImplementedError(
                            "this form of the ONNX Scan operator is not supported: it needs "
                            "one direction for all inputs and outputs, scan axis 0 and no "
                            "initializer in the body")
                    attrs["body"] = ([i.name for i in body.input],
                                     [o.name for o in body.output], parse(body))
                elif n.op_type not in _RUN:
                    raise NotImplementedError(f"ONNX operator {n.op_type!r} is not supported")
                nodes.append((n.op_type, list(n.input), list(n.output), attrs))
            return nodes

        self._nodes = parse(graph_proto)

    def _members(self):
        yield from self.weights.items()

    def forward(self, *inputs):
        values = dict(self._constants)
        values.update(self.weights)
        for name, value in zip(self._inputs, inputs):
            values[name] = value if np.asarray(value).dtype.kind in "iub" else Tensor._wrap(value)
        _execute(self._nodes, values)
        outputs = [values[name] for name in self._outputs]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def load_onnx(path_or_model):
    """Load an ONNX file or ``ModelProto`` of a ``Module`` export as a trainable ``Module``.

    The file of a linear tagger uses operators (``Or``, for one) outside this set.
    An unsupported operator, or an unsupported form of a recurrent operator or of
    ``Scan``, raises ``NotImplementedError`` that names it.
    """
    import onnx

    model = path_or_model if isinstance(path_or_model, onnx.ModelProto) \
        else onnx.load(str(path_or_model))
    listed = {p.key: p.value for p in model.metadata_props}.get(CONSTANTS_KEY)
    return OnnxModule(model.graph, None if listed is None else json.loads(listed))
