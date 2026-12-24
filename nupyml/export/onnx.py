"""Write a module as an ONNX file. ``onnx`` is imported when a function runs."""
import inspect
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


def _refuse(op, what):
    raise NotImplementedError(f"this form of the ONNX {op} operator is not supported: {what}")


def _reshape(x, shape, allowzero=0):
    return x.reshape([x.shape[i] if n == 0 and not allowzero else int(n)
                      for i, n in enumerate(shape)])


def _slice(x, starts, ends, axes=None, steps=None):
    index = [slice(None)] * x.ndim
    axes = range(len(starts)) if axes is None else axes
    steps = [1] * len(starts) if steps is None else steps
    for start, end, axis, step in zip(starts, ends, axes, steps):
        n, start, end, step = x.shape[int(axis)], int(start), int(end), int(step)
        start, end = start + n * (start < 0), end + n * (end < 0)
        # the bounds of ONNX; -1 is the place before the first element
        low, high = (0, n) if step > 0 else (-1, n - 1)
        start, end = min(max(start, max(low, 0)), high), min(max(end, low), high)
        index[int(axis)] = slice(start, None if end < 0 else end, step)
    return x[tuple(index)]


def _gather(data, indices, axis=0):
    axis = axis + data.ndim if axis < 0 else axis
    if indices.ndim == 0:
        return data[(slice(None),) * axis + (int(indices),)]
    if axis == 0:
        return F.embedding(indices, data)
    return data[(slice(None),) * axis + (indices.astype(np.int64),)]


def _reduce(method):
    def run(x, axes=None, keepdims=1, noop_with_empty_axes=0):
        axis = tuple(int(a) for a in axes) if axes is not None and len(axes) else None
        if axis is None and noop_with_empty_axes:
            return x
        reduced = range(x.ndim) if axis is None else [a % x.ndim for a in axis]
        if method == "max" and any(x.shape[a] == 0 for a in reduced):
            shape = [1 if i in reduced else n for i, n in enumerate(x.shape)
                     if keepdims or i not in reduced]
            return Tensor(np.full(shape, -np.inf))
        return getattr(x, method)(axis=axis, keepdims=bool(keepdims))
    return run


def _window(op, x, strides, pads, dilations, auto_pad):
    """The window attributes that ``F`` cannot run are refused."""
    if x.ndim != 4:
        _refuse(op, "an input that is not (batch, channels, height, width)")
    if auto_pad != b"NOTSET":
        _refuse(op, "auto_pad")
    if dilations is not None and set(dilations) != {1}:
        _refuse(op, "dilations")
    if strides is not None and strides[0] != strides[1]:
        _refuse(op, "strides that differ per axis")
    if pads is not None and len(set(pads)) != 1:
        _refuse(op, "pads that differ per side")


def _conv(x, weight, bias=None, strides=None, pads=None, kernel_shape=None, dilations=None,
          group=1, auto_pad=b"NOTSET"):
    _window("Conv", x, strides, pads, dilations, auto_pad)
    if group != 1:
        _refuse("Conv", "group")
    return F.conv2d(x, weight, bias, stride=1 if strides is None else int(strides[0]),
                    padding=0 if pads is None else int(pads[0]))


def _pool(op, function):
    def run(x, kernel_shape, strides=None, pads=None, dilations=None, auto_pad=b"NOTSET",
            ceil_mode=0, count_include_pad=0, storage_order=0):
        _window(op, x, strides, pads, dilations, auto_pad)
        if pads is not None and any(pads):
            _refuse(op, "pads")
        if ceil_mode:
            _refuse(op, "ceil_mode")
        if kernel_shape[0] != kernel_shape[1]:
            _refuse(op, "a kernel that differs per axis")
        return function(x, int(kernel_shape[0]), 1 if strides is None else int(strides[0]))
    return run


def _pad(x, pads=None, value=None, axes=None, mode=b"constant"):
    if mode != b"constant":
        _refuse("Pad", "mode")
    axes = range(x.ndim) if axes is None else [int(a) % x.ndim for a in axes]
    width = [[0, 0] for _ in range(x.ndim)]
    for side in (0, 1):
        for i, axis in enumerate(axes):
            width[axis][side] = int(pads[side * len(axes) + i])
    # a negative pad cuts
    x = x[tuple(slice(max(-low, 0), n - max(-high, 0)) for n, (low, high) in zip(x.shape, width))]
    return x.pad([(max(low, 0), max(high, 0)) for low, high in width],
                 0.0 if value is None else float(np.asarray(getattr(value, "data", value))))


def _clip(x, low=None, high=None, min=None, max=None):     # attributes before opset 11
    low, high = min if low is None else low, max if high is None else high
    return x.clip(-np.inf if low is None else float(np.asarray(getattr(low, "data", low))),
                  np.inf if high is None else float(np.asarray(getattr(high, "data", high))))


def _pow(x, exponent):
    if exponent.size != 1:
        _refuse("Pow", "an exponent that is not one number")
    out = x ** float(exponent.reshape(()))
    return out.reshape((1,) * (exponent.ndim - out.ndim) + out.shape)


def _softmax(function):
    def run(x, axis=-1, flatten=False):
        if not flatten:
            return function(x, axis=axis)
        # before opset 13 the axes from ``axis`` on are one
        rows = int(np.prod(x.shape[:axis % x.ndim]))
        return function(x.reshape(rows, -1), axis=1).reshape(x.shape)
    return run


def _cast(x, to, source=None, saturate=1):
    """The casts of a float value that keep it; ``source`` is the declared type of ``x``."""
    from onnx import TensorProto as T

    if to == TO_BOOL:
        return Tensor.where(x, 1.0, 0.0)
    # a double to float would need the rounding that nupyml does not do
    if to != T.DOUBLE and not (to == T.FLOAT and source in (T.FLOAT, T.FLOAT16, T.BFLOAT16,
                                                             T.BOOL)):
        _refuse("Cast", "from a float to a type that can round or overflow")
    if to == T.FLOAT or x.data.dtype == np.float64:
        return x

    def backward(g):
        if x.requires_grad:
            x._accumulate(g)
    return Tensor._make(x.data.astype(np.float64), (x,), backward, "astype")


def _range(start, limit, delta):
    if not start.size == limit.size == delta.size == 1:
        _refuse("Range", "an input with more than one number")
    # Python numbers: the steps of floats are counted in double precision
    return np.arange(start.item(), limit.item(), delta.item(), dtype=start.dtype)


# Operators that ``to_onnx`` writes. Each takes the input values (tensors for
# data, arrays for shapes and indices) and the node attributes as keywords.
_RUN = {
    "Add": lambda a, b: a + b, "Sub": lambda a, b: a - b, "Mul": lambda a, b: a * b,
    "Div": lambda a, b: a / b, "Neg": lambda a: -a, "MatMul": lambda a, b: a @ b,
    "Sqrt": lambda a: a.sqrt(), "Pow": _pow,
    "Exp": lambda a: a.exp(), "Log": lambda a: a.log(), "Tanh": lambda a: a.tanh(),
    "Sigmoid": lambda a: a.sigmoid(), "Relu": lambda a: a.relu(), "Abs": lambda a: a.abs(),
    "Identity": lambda a: a, "Clip": _clip,
    "ReduceSum": _reduce("sum"),
    "ReduceMax": _reduce("max"),
    "Reshape": _reshape,
    "Transpose": lambda x, perm=None: x.transpose(*(range(x.ndim)[::-1] if perm is None else perm)),
    "Slice": _slice, "Gather": _gather, "Pad": _pad,
    "Concat": lambda *xs, axis: Tensor.concatenate(xs, axis=axis),
    "Unsqueeze": lambda x, axes: _unsqueeze(x, [int(a) for a in axes]),
    "Where": lambda cond, a, b: Tensor.where(cond, a, b), "Cast": _cast,
    "Greater": lambda a, b: a > b, "GreaterOrEqual": lambda a, b: a >= b,
    "Less": lambda a, b: a < b, "LessOrEqual": lambda a, b: a <= b,
    "Equal": lambda a, b: a == b, "Not": lambda a: ~a,
    "Softmax": _softmax(F.softmax), "LogSoftmax": _softmax(F.log_softmax),
    "LeakyRelu": lambda x, alpha=0.01: F.leaky_relu(x, alpha),
    "Shape": None,      # always exact
    "Expand": lambda x, shape: x + np.zeros(tuple(int(i) for i in shape)),
    "Conv": _conv, "MaxPool": _pool("MaxPool", F.max_pool2d),
    "AveragePool": _pool("AveragePool", F.avg_pool2d),
    "Range": _range,
    "Squeeze": lambda x, axes=None: x.reshape(
        [n for i, n in enumerate(x.shape)
         if (n != 1 if axes is None else i not in {int(a) % x.ndim for a in axes})]),
    **RUNNERS,
}
_ARRAY_INPUTS = {"Reshape": (1,), "Slice": (1, 2, 3, 4), "Gather": (1,), "Pad": (1, 2, 3),
                 "Unsqueeze": (1,), "ReduceSum": (1,), "ReduceMax": (1,), "Pow": (1,),
                 "Clip": (1, 2), "Expand": (1,), "Range": (0, 1, 2), "Squeeze": (1,)}


def _array(value):
    return value.data if isinstance(value, Tensor) else np.asarray(value)


def _is_exact(node, arrays):
    """True when the node has no gradient to carry, so the evaluator of ``onnx`` runs it.

    It has every type, attribute and broadcasting rule of the operator.
    """
    from onnx import helper

    if node.op_type == "Shape":
        return True
    if node.op_type == "Cast":
        to = next(helper.get_attribute_value(a) for a in node.attribute if a.name == "to")
        if "float" not in str(helper.tensor_dtype_to_np_dtype(to)) and to != TO_BOOL:
            return True
    data = arrays[:1] if node.op_type == "Pow" else arrays
    return all(isinstance(a, np.ndarray) and a.dtype.kind in "iubOU" for a in data)


def _exact(node, opset, values):
    from onnx.reference import ReferenceEvaluator

    feeds = {name: _array(values[name]) for name in node.input if name}
    out = ReferenceEvaluator(node, opsets={"": opset}).run(None, feeds)
    return tuple(out)


_SCAN = {"body", "num_scan_inputs", "scan_input_directions", "scan_output_directions"}


def _scan(values, inputs, body, num_scan_inputs, reverse):
    """The ``Scan`` that a recurrent layer writes: scan axis 0, forward or reverse."""
    names, produced, nodes = body
    n_states = len(names) - num_scan_inputs
    states = [Tensor._wrap(values[name]) for name in inputs[:n_states]]
    sequences = [Tensor._wrap(values[name]) for name in inputs[n_states:]]
    if len(sequences[0].data) == 0:
        raise ValueError("a Scan needs at least one time step")
    steps = range(len(sequences[0].data))
    rows = {t: None for t in steps}
    for t in reversed(steps) if reverse else steps:
        inner = dict(values)
        inner.update(zip(names, states + [sequence[t] for sequence in sequences]))
        _execute(nodes, inner)
        states = [inner[name] for name in produced[:n_states]]
        rows[t] = [inner[name] for name in produced[n_states:]]
    return (*states, *(Tensor.stack(column, axis=0) for column in zip(*rows.values())))


def _execute(nodes, values):
    """Run parsed nodes in order and write their outputs into ``values``."""
    for op_type, ins, outs, attrs, node, opset in nodes:
        if op_type == "Scan":
            result = _scan(values, ins, **attrs)
        elif _is_exact(node, [values[name] for name in ins if name]):
            result = _exact(node, opset, values)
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

    def __init__(self, graph_proto, constants=None, opset=17):
        from onnx import helper, numpy_helper, shape_inference

        super().__init__()
        arrays = {i.name: numpy_helper.to_array(i) for i in graph_proto.initializer}
        if constants is None:
            constants = [n for n in arrays if n.startswith("const_")]
        self.weights = {n: Parameter(a.astype(np.float64)) for n, a in arrays.items()
                        if a.dtype.kind == "f" and n not in constants}
        self._constants = {n: a for n, a in arrays.items() if n not in self.weights}
        self._inputs = [i.name for i in graph_proto.input]
        self._outputs = [o.name for o in graph_proto.output]
        # the declared or inferred element type of each value, for Cast
        inferred = shape_inference.infer_shapes(helper.make_model(
            graph_proto, opset_imports=[helper.make_opsetid("", opset)])).graph
        types = {v.name: v.type.tensor_type.elem_type
                 for v in (*inferred.input, *inferred.value_info)}
        types.update((i.name, i.data_type) for i in graph_proto.initializer)

        def parse(graph):
            nodes = []
            for n in graph.node:
                if n.op_type != "Scan" and n.op_type not in _RUN:
                    raise NotImplementedError(f"ONNX operator {n.op_type!r} is not supported")
                attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                if n.op_type == "Scan":
                    body = attrs["body"]
                    if len(n.input) != len(body.input):     # opset 8 has sequence_lens first
                        _refuse("Scan", "the form of opset 8")
                    directions = [*attrs.get("scan_input_directions", [0]),
                                  *attrs.get("scan_output_directions", [0])]
                    if attrs.keys() - _SCAN or len(set(directions)) != 1 or body.initializer:
                        _refuse("Scan", "it needs one direction for all inputs and outputs, "
                                        "scan axis 0 and no initializer in the body")
                    attrs = {"num_scan_inputs": attrs["num_scan_inputs"], "reverse": directions[0],
                             "body": ([i.name for i in body.input],
                                      [o.name for o in body.output], parse(body))}
                elif _RUN[n.op_type] is not None:
                    known = inspect.signature(_RUN[n.op_type]).parameters.values()
                    if not any(p.kind == p.VAR_KEYWORD for p in known):
                        unknown = sorted(attrs.keys() - {p.name for p in known})
                        if unknown:
                            _refuse(n.op_type, ", ".join(unknown))
                if n.op_type == "Cast":
                    attrs["source"] = types.get(n.input[0])
                if n.op_type in ("Softmax", "LogSoftmax") and opset < 13:
                    attrs = {"axis": attrs.get("axis", 1), "flatten": True}
                if n.op_type in ("MaxPool", "AveragePool") and len(n.output) > 1:
                    _refuse(n.op_type, "the indices output")
                nodes.append((n.op_type, list(n.input), list(n.output), attrs, n, opset))
            return nodes

        self._nodes = parse(graph_proto)

    def _members(self):
        yield from self.weights.items()

    def forward(self, *inputs):
        values = dict(self._constants)
        values.update(self.weights)
        for name, value in zip(self._inputs, inputs):
            if not isinstance(value, Tensor):
                value = np.asarray(value)
                if value.dtype.kind not in "iubOU":
                    value = Tensor._wrap(value)
            values[name] = value
        _execute(self._nodes, values)
        outputs = [values[name] for name in self._outputs]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def load_onnx(path_or_model):
    """Load an ONNX file or ``ModelProto`` of a ``Module`` export as a trainable ``Module``.

    The file of a linear tagger uses operators (``Or``, for one) outside this set.
    An unsupported operator, or an unsupported form of an operator, raises
    ``NotImplementedError`` that names it. A node of integers, booleans or
    strings runs with the evaluator of ``onnx``, and has no gradient.
    """
    import onnx

    model = path_or_model if isinstance(path_or_model, onnx.ModelProto) \
        else onnx.load(str(path_or_model))
    listed = {p.key: p.value for p in model.metadata_props}.get(CONSTANTS_KEY)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 17)
    return OnnxModule(model.graph, None if listed is None else json.loads(listed), opset)
