"""Write a module as an ONNX file. ``onnx`` is imported when a function runs."""
import numpy as np

from ..autograd import Tensor
from ..autograd import functional as F
from ..nn.module import Module, Parameter
from ..version import VERSION_STR
from .trace import trace

SUPPORTED_OPSETS = range(13, 18)


def _initializer(name, array, dtype):
    from onnx import numpy_helper

    if array.dtype.kind == "f":
        array = array.astype(dtype)
    elif array.dtype.kind in "iu":
        array = array.astype(np.int64)
    return numpy_helper.from_array(array, name)


def _value_info(entry, dtype):
    from onnx import helper

    name, array_dtype, shape = entry
    elem_type = helper.np_dtype_to_tensor_dtype(
        np.dtype(dtype) if array_dtype.kind == "f" else np.dtype(np.int64))
    return helper.make_tensor_value_info(name, elem_type, list(shape))


def to_onnx(module, example_inputs, path=None, *, input_names=None, output_names=None,
            dynamic_axes=None, dtype=np.float32, opset=17):
    """Export ``module`` to ONNX, and write the file when ``path`` is given.

    ``example_inputs`` is an array or a tuple of arrays; see ``trace`` for
    ``dynamic_axes`` and for the errors that a module can raise. Float weights
    are written in ``dtype``; integer constants stay int64. Returns the
    ``ModelProto``.
    """
    import onnx
    from onnx import helper

    if opset not in SUPPORTED_OPSETS:
        raise ValueError(f"opset {opset} is not supported; use one of "
                         f"{SUPPORTED_OPSETS.start} to {SUPPORTED_OPSETS.stop - 1}")
    graph = trace(module, example_inputs, input_names, output_names, dynamic_axes)
    nodes = [helper.make_node(op, ins, outs, name=f"{op}_{i}", **attrs)
             for i, (op, ins, outs, attrs) in enumerate(graph.nodes)]
    proto = helper.make_model(
        helper.make_graph(
            nodes, "nupyml",
            [_value_info(i, dtype) for i in graph.inputs],
            [_value_info(o, dtype) for o in graph.outputs],
            [_initializer(n, a, dtype) for n, a in graph.initializers.items()]),
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="nupyml", producer_version=VERSION_STR)
    proto.ir_version = 9
    onnx.checker.check_model(proto, full_check=True)
    if path is not None:
        onnx.save(proto, str(path))
    return proto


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
    "Where": lambda cond, a, b: Tensor.where(cond, a, b),
    "Softmax": lambda x, axis: F.softmax(x, axis=axis),
    "LogSoftmax": lambda x, axis: F.log_softmax(x, axis=axis),
    "LeakyRelu": lambda x, alpha: F.leaky_relu(x, alpha),
    "Conv": _conv, "MaxPool": _pool(F.max_pool2d), "AveragePool": _pool(F.avg_pool2d),
}
_ARRAY_INPUTS = {"Reshape": (1,), "Slice": (1, 2, 3, 4), "Gather": (1,), "Pad": (1, 2),
                 "Unsqueeze": (1,), "ReduceSum": (1,), "Pow": (1,), "Clip": (1, 2),
                 "Where": (0,)}


def _array(value):
    return value.data if isinstance(value, Tensor) else np.asarray(value)


class OnnxModule(Module):
    """The graph of an ONNX file, run with ``Tensor`` operations so that it trains.

    Float initializers are ``Parameter`` s under their file names, except the
    anonymous constants ``const_<n>``; integer and bool initializers are arrays.
    """

    def __init__(self, graph_proto):
        from onnx import helper, numpy_helper

        super().__init__()
        arrays = {i.name: numpy_helper.to_array(i) for i in graph_proto.initializer}
        self.weights = {n: Parameter(a.astype(np.float64)) for n, a in arrays.items()
                        if a.dtype.kind == "f" and not n.startswith("const_")}
        self._constants = {n: a for n, a in arrays.items() if n not in self.weights}
        self._inputs = [i.name for i in graph_proto.input]
        self._outputs = [o.name for o in graph_proto.output]
        self._nodes = [(n.op_type, list(n.input), list(n.output),
                        {a.name: helper.get_attribute_value(a) for a in n.attribute})
                       for n in graph_proto.node]
        for op_type, *_ in self._nodes:
            if op_type not in _RUN:
                raise NotImplementedError(f"ONNX operator {op_type!r} is not supported")

    def _members(self):
        yield from self.weights.items()

    def forward(self, *inputs):
        values = dict(self._constants)
        values.update(self.weights)
        for name, value in zip(self._inputs, inputs):
            values[name] = value if np.asarray(value).dtype.kind in "iub" else Tensor._wrap(value)
        for op_type, ins, outs, attrs in self._nodes:
            raw = _ARRAY_INPUTS.get(op_type, ())
            args = [None if not name else
                    _array(values[name]) if i in raw else Tensor._wrap(values[name])
                    for i, name in enumerate(ins)]
            values[outs[0]] = _RUN[op_type](*args, **attrs)
        outputs = [values[name] for name in self._outputs]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def load_onnx(path_or_model):
    """Load an ONNX file or ``ModelProto`` written by ``to_onnx`` as a trainable ``Module``.

    Raises ``NotImplementedError`` that names an operator ``to_onnx`` never writes.
    """
    import onnx

    model = path_or_model if isinstance(path_or_model, onnx.ModelProto) \
        else onnx.load(str(path_or_model))
    return OnnxModule(model.graph)
