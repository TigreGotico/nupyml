"""Trace a module on the autograd tape into a ``Graph``.

A forward pass on an input that requires gradients leaves the whole computation
on the tape: each result tensor knows its operation (``_op``), its inputs
(``_prev``) and the other arguments of the operation (``_attrs``). The trace
walks the tape from the outputs and writes one or more ONNX nodes per tape node.
"""
import numpy as np

from ..autograd import Tensor, is_grad_enabled
from ..autograd.tensor import full_tape
from ..nn.recurrent import GRU, LSTM, RNN
from .graph import Graph
from .recurrent import emit_recurrent, one_node

_END = int(np.iinfo(np.int64).max)
TO_BOOL = 9  # TensorProto.BOOL


class _Mismatch(Exception):
    """The two traces disagree on one argument of an operation."""


# ----------------------------------------------------------------------------
# running the module
# ----------------------------------------------------------------------------

def _flatten(value):
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _flatten(item)]
    return [value]


def _topological(outputs):
    """Tape nodes with every parent before its children."""
    order, seen = [], set()
    stack = [(t, False) for t in reversed(outputs)]
    while stack:
        tensor, expanded = stack.pop()
        if expanded:
            order.append(tensor)
        elif id(tensor) not in seen:
            seen.add(id(tensor))
            stack.append((tensor, True))
            stack.extend((p, False) for p in reversed(tensor._prev))
    return order


def _owned(module, owners, dtype):
    """A ``forward`` that records the class of ``module`` on the nodes it made."""
    forward = one_node(module, dtype) or module.forward

    def run(*args, **kwargs):
        result = forward(*args, **kwargs)
        arguments = args + tuple(kwargs.values())
        stop = {id(a) for a in arguments if isinstance(a, Tensor)}
        pending = [t for t in _flatten(result) if isinstance(t, Tensor)]
        while pending:
            tensor = pending.pop()
            if id(tensor) not in owners and id(tensor) not in stop:
                owners[id(tensor)] = (tensor, type(module).__name__)
                pending.extend(tensor._prev)
        return result

    return run


class _Run:
    """One forward pass of the module and the tape it left."""

    def __init__(self, module, arrays, dtype):
        self.owners = {}
        submodules = module.modules()
        own = [(m, vars(m).get("forward")) for m in submodules]
        try:
            for m in submodules:
                m.forward = _owned(m, self.owners, dtype)
            self.args = [Tensor(a, requires_grad=True) if a.dtype.kind == "f" else a
                         for a in arrays]
            self.outputs = _flatten(module(*self.args))
        finally:
            for m, forward in own:
                if forward is None:
                    vars(m).pop("forward", None)
                else:
                    vars(m)["forward"] = forward
        for out in self.outputs:
            if not isinstance(out, Tensor):
                raise TypeError(f"{type(module).__name__} returned {type(out).__name__}, "
                                "not a Tensor")
        self.order = _topological(self.outputs)
        self.position = {id(t): i for i, t in enumerate(self.order)}
        self.slot = {id(a): i for i, a in enumerate(self.args)}
        self.root = type(module).__name__

    def owner(self, tensor):
        return self.owners[id(tensor)][1] if id(tensor) in self.owners else self.root


def _second_inputs(arrays, names, dynamic_axes):
    """Random inputs of the same dtype; each dynamic axis is one shorter.

    Integer inputs are ids from 0 to the largest id of the example, or to 1
    when the example holds only id 0.
    """
    rng = np.random.default_rng(0)
    second = []
    for name, array in zip(names, arrays):
        shape = list(array.shape)
        for axis in dynamic_axes.get(name, ()):
            if shape[axis] < 2:
                raise ValueError(f"dynamic axis {axis} of input {name!r} needs a size "
                                 f"of 2 or more in the example, got {shape[axis]}")
            shape[axis] -= 1
        if array.size == 0:
            raise ValueError(f"input {name!r} of the example has no elements")
        other = array
        while other.shape == array.shape and np.array_equal(other, array):
            if array.dtype.kind == "f":
                other = rng.standard_normal(shape).astype(array.dtype)
            else:
                other = rng.integers(0, max(int(array.max()), 1) + 1, size=shape)
        second.append(other)
    return second


# ----------------------------------------------------------------------------
# comparing two traces
# ----------------------------------------------------------------------------

def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _signature(run, params):
    """What each node is, independent of the values: used to compare two traces."""
    signature = []
    for tensor in run.order:
        key = id(tensor)
        if tensor._prev:
            signature.append((tensor._op, tuple(run.position[id(p)] for p in tensor._prev)))
        elif key in run.slot:
            signature.append(("input", run.slot[key]))
        elif key in params:
            signature.append(("parameter", key))
        else:
            signature.append(("constant",))
    return signature


def _merge_reshape(target_a, target_b, input_a, input_b):
    if len(target_a) != len(target_b):
        raise _Mismatch
    differing = [i for i, (a, b) in enumerate(zip(target_a, target_b)) if a != b]
    merged = list(target_a)
    for i in differing:
        if len(differing) == 1:
            merged[i] = -1
        elif i < len(input_a) and target_a[i] == input_a[i] and target_b[i] == input_b[i]:
            merged[i] = 0
        else:
            raise _Mismatch
    return merged


def _normalize_index(idx, ndim):
    """An index as one int or slice per axis."""
    entries = list(idx) if isinstance(idx, tuple) else [idx]
    for entry in entries:
        if not (isinstance(entry, (int, np.integer, slice)) or entry is Ellipsis):
            raise NotImplementedError(
                f"getitem with an index of type {type(entry).__name__} has no ONNX emitter")
    if Ellipsis in entries:
        at = entries.index(Ellipsis)
        entries[at:at + 1] = [slice(None)] * (ndim - len(entries) + 1)
    entries += [slice(None)] * (ndim - len(entries))
    return [e if isinstance(e, slice) else int(e) for e in entries]


def _merge_index(idx_a, idx_b, shape_a, shape_b):
    merged = []
    for axis, (a, b) in enumerate(zip(_normalize_index(idx_a, len(shape_a)),
                                      _normalize_index(idx_b, len(shape_b)))):
        if a == b:
            merged.append(a)
        elif (isinstance(a, slice) and isinstance(b, slice)
              and (a.start, a.step) == (b.start, b.step)
              and a.stop == shape_a[axis] and b.stop == shape_b[axis]):
            merged.append(slice(a.start, _END, a.step))
        else:
            raise _Mismatch
    return merged


def _merge_attrs(a, b, node_a, node_b, run_a, run_b):
    """The arguments of one node in both traces, as the exported node needs them."""
    op = node_a._op
    if op == "reshape":
        return {"shape": _merge_reshape(a["shape"], b["shape"], node_a._prev[0].data.shape,
                                        node_b._prev[0].data.shape)}
    if op == "getitem":
        return {"idx": _merge_index(a["idx"], b["idx"], node_a._prev[0].data.shape,
                                    node_b._prev[0].data.shape)}
    if op == "embedding":
        slot = run_a.slot.get(id(a["indices"]))
        if slot is not None and slot == run_b.slot.get(id(b["indices"])):
            return {"indices": slot}
    if op == "first_rows" and _same(a["table"], b["table"]):
        # the two runs differ in length only when the sequence axis is dynamic
        return {"table": a["table"], "length": a["length"] if a["length"] == b["length"] else None}
    if not _same(a, b):
        raise _Mismatch
    return a


# ----------------------------------------------------------------------------
# emitters: one per tape operation
# ----------------------------------------------------------------------------

class _Site:
    """The inputs, merged arguments and result shape of one tape node."""

    def __init__(self, inputs, attrs, shape):
        self.inputs, self.attrs, self.shape = inputs, attrs, shape


class _Builder:
    """Collects ONNX nodes and initializers; emitters write through it."""

    def __init__(self, taken):
        self.nodes, self.initializers, self.constants, self._count = [], {}, [], 0
        self.taken = set(taken)

    def fresh(self, hint):
        """A name that no input, output, parameter or buffer of the module has."""
        name = None
        while name is None or name in self.taken:
            self._count += 1
            name = f"{hint}_{self._count}"
        return name

    def const(self, value, name=None):
        if name is None:
            name = self.fresh("const")
            self.constants.append(name)
        self.initializers[name] = np.array(value)
        return name

    def ints(self, values):
        return self.const(np.asarray(values, dtype=np.int64), self.fresh("ints"))

    def add(self, op_type, inputs, attrs=None):
        name = self.fresh(op_type.lower())
        self.nodes.append((op_type, list(inputs), [name], attrs or {}))
        return name


def _axes(axis):
    return [axis] if isinstance(axis, (int, np.integer)) else [int(a) for a in axis]


def _direct(op_type):
    return lambda b, n: b.add(op_type, n.inputs)


def emit_pow(b, n):
    if n.attrs["exponent"] == 0.5:
        return b.add("Sqrt", n.inputs)
    return b.add("Pow", [n.inputs[0], b.const(float(n.attrs["exponent"]))])


def emit_clip(b, n):
    low, high = (b.const(float(n.attrs[k])) if n.attrs[k] is not None else ""
                 for k in ("lo", "hi"))
    return b.add("Clip", [n.inputs[0], low, high])


def emit_sum(b, n):
    axis = n.attrs["axis"]
    inputs = n.inputs if axis is None else n.inputs + [b.ints(_axes(axis))]
    return b.add("ReduceSum", inputs, {"keepdims": int(n.attrs["keepdims"])})


def emit_max(b, n):
    axis = n.attrs["axis"]
    attrs = {"keepdims": int(n.attrs["keepdims"])}
    if axis is not None:
        attrs["axes"] = _axes(axis)
    return b.add("ReduceMax", n.inputs, attrs)


def emit_reshape(b, n):
    return b.add("Reshape", [n.inputs[0], b.ints(n.attrs["shape"])])


def emit_transpose(b, n):
    return b.add("Transpose", n.inputs, {"perm": [int(a) for a in n.attrs["axes"]]})


def emit_getitem(b, n):
    starts, ends, axes, steps = [], [], [], []
    index = n.attrs["idx"]
    for axis, entry in enumerate(index):
        if isinstance(entry, int):
            continue
        start = 0 if entry.start is None else entry.start
        end = _END if entry.stop is None else entry.stop
        step = 1 if entry.step is None else entry.step
        if step < 0:
            raise NotImplementedError("getitem with a negative step has no ONNX emitter")
        if (start, end, step) != (0, _END, 1):
            starts.append(start), ends.append(end), axes.append(axis), steps.append(step)
    value = n.inputs[0]
    if axes:
        value = b.add("Slice", [value] + [b.ints(v) for v in (starts, ends, axes, steps)])
    for axis in reversed([a for a, e in enumerate(index) if isinstance(e, int)]):
        value = b.add("Gather", [value, b.ints(index[axis])], {"axis": axis})
    return value


def emit_pad(b, n):
    pad_width, value = n.attrs["pad_width"], n.attrs["value"]
    pads = [lo for lo, hi in pad_width] + [hi for lo, hi in pad_width]
    return b.add("Pad", [n.inputs[0], b.ints(pads), b.const(float(value))])


def emit_concatenate(b, n):
    return b.add("Concat", n.inputs, {"axis": int(n.attrs["axis"])})


def emit_stack(b, n):
    axis = n.attrs["axis"]
    return b.add("Concat", [b.add("Unsqueeze", [t, b.ints([axis])]) for t in n.inputs],
                 {"axis": int(axis)})


def _comparison(op_type, negate=False):
    """A comparison as a float mask, because a tensor of the tape is always float."""
    def emit(b, n):
        mask = b.add(op_type, n.inputs)
        if negate:
            mask = b.add("Not", [mask])
        return b.add("Where", [mask, b.const(1.0), b.const(0.0)])
    return emit


def emit_where(b, n):
    cond, *branches = n.inputs
    return b.add("Where", [b.add("Cast", [cond], {"to": TO_BOOL})] + branches)


def emit_softmax(b, n):
    return b.add("Softmax", n.inputs, {"axis": int(n.attrs["axis"])})


def emit_log_softmax(b, n):
    return b.add("LogSoftmax", n.inputs, {"axis": int(n.attrs["axis"])})


def emit_leaky_relu(b, n):
    return b.add("LeakyRelu", n.inputs, {"alpha": float(n.attrs["slope"])})


def emit_gelu(b, n):
    """The tanh approximation, as in ``functional.gelu``."""
    x = n.inputs[0]
    cubed = b.add("Pow", [x, b.const(3.0)])
    shifted = b.add("Add", [x, b.add("Mul", [b.const(0.044715), cubed])])
    tanh = b.add("Tanh", [b.add("Mul", [b.const(np.sqrt(2.0 / np.pi)), shifted])])
    gate = b.add("Add", [b.const(1.0), tanh])
    return b.add("Mul", [b.add("Mul", [b.const(0.5), x]), gate])


def emit_conv2d(b, n):
    stride, padding = n.attrs["stride"], n.attrs["padding"]
    return b.add("Conv", n.inputs, {"strides": [stride, stride],
                                    "pads": [padding] * 4})


def emit_max_pool2d(b, n):
    kernel, stride = n.attrs["kernel"], n.attrs["stride"]
    return b.add("MaxPool", n.inputs, {"kernel_shape": [kernel, kernel],
                                       "strides": [stride, stride]})


def emit_avg_pool2d(b, n):
    kernel, stride = n.attrs["kernel"], n.attrs["stride"]
    return b.add("AveragePool", n.inputs, {"kernel_shape": [kernel, kernel],
                                           "strides": [stride, stride]})


def emit_embedding(b, n):
    indices = n.attrs["indices"]
    if not isinstance(indices, str):
        indices = b.ints(indices)
    return b.add("Gather", [n.inputs[0], indices], {"axis": 0})


def emit_batch_zeros(b, n):
    size = n.attrs["size"]
    window = [b.ints(v) for v in ([0], [1], [0], [1])]
    batch = b.add("Slice", [b.add("Shape", n.inputs)] + window)
    shape = b.add("Concat", [batch, b.ints([size])], {"axis": 0})
    return b.add("Expand", [b.const(np.zeros((1, size))), shape])


def emit_causal_mask(b, n):
    length = b.add("Gather", [b.add("Shape", n.inputs), b.const(1)], {"axis": 0})
    steps = b.add("Range", [b.const(0), length, b.const(1)])
    column, row = (b.add("Unsqueeze", [steps, b.ints([axis])]) for axis in (0, 1))
    mask = b.add("LessOrEqual", [column, row])
    return b.add("Where", [mask, b.const(1.0), b.const(0.0)])


def emit_first_rows(b, n):
    table, length = n.attrs["table"], n.attrs["length"]
    if length is not None:
        return b.const(table[:, :length])
    end = b.add("Slice", [b.add("Shape", n.inputs)] + [b.ints([v]) for v in (1, 2, 0, 1)])
    return b.add("Slice", [b.const(table), b.ints([0]), end, b.ints([1]), b.ints([1])])


def emit_lstm_step(b, n):
    drive, state, weight = n.inputs
    size = n.shape[1] // 2

    def part(value, k):
        return b.add("Slice", [value] + [b.ints(v) for v in
                                         ([k * size], [(k + 1) * size], [1], [1])])

    now = b.add("Gather", [drive, b.ints(n.attrs["step"])], {"axis": 1})
    gates = b.add("Add", [now, b.add("MatMul", [part(state, 0), weight])])
    write, keep, read = (b.add("Sigmoid", [part(gates, k)]) for k in (0, 1, 3))
    candidate = b.add("Tanh", [part(gates, 2)])
    cell = b.add("Add", [b.add("Mul", [keep, part(state, 1)]), b.add("Mul", [write, candidate])])
    hidden = b.add("Mul", [read, b.add("Tanh", [cell])])
    new = b.add("Concat", [hidden, cell], {"axis": 1})
    if n.attrs["live"] is None:
        return new
    return b.add("Where", [b.const(n.attrs["live"]), new, state])


emitters = {
    "add": _direct("Add"), "neg": _direct("Neg"), "sub": _direct("Sub"),
    "mul": _direct("Mul"), "div": _direct("Div"), "pow": emit_pow,
    "matmul": _direct("MatMul"), "exp": _direct("Exp"), "log": _direct("Log"),
    "tanh": _direct("Tanh"), "sigmoid": _direct("Sigmoid"), "relu": _direct("Relu"),
    "abs": _direct("Abs"), "clip": emit_clip, "sum": emit_sum, "max": emit_max,
    "reshape": emit_reshape, "transpose": emit_transpose, "getitem": emit_getitem,
    "pad": emit_pad, "concatenate": emit_concatenate, "stack": emit_stack,
    "greater": _comparison("Greater"), "greater_equal": _comparison("GreaterOrEqual"),
    "less": _comparison("Less"), "less_equal": _comparison("LessOrEqual"),
    "equal": _comparison("Equal"), "not_equal": _comparison("Equal", negate=True),
    "where": emit_where, "softmax": emit_softmax, "log_softmax": emit_log_softmax,
    "leaky_relu": emit_leaky_relu, "gelu": emit_gelu, "conv2d": emit_conv2d,
    "max_pool2d": emit_max_pool2d, "avg_pool2d": emit_avg_pool2d,
    "embedding": emit_embedding, "batch_zeros": emit_batch_zeros,
    "lstm_step": emit_lstm_step, "recurrent": emit_recurrent,
    "causal_mask": emit_causal_mask, "first_rows": emit_first_rows,
}


# ----------------------------------------------------------------------------
# building the graph
# ----------------------------------------------------------------------------

def _outside_tape(op, owner):
    return ValueError(f"operation {op} in {owner} uses a value computed from the input "
                      "outside the tape")


def _structure_error(dynamic_axes, unrolled):
    hint = f" (dynamic axes: {dynamic_axes})" if dynamic_axes else ""
    return ValueError("the graph structure depends on the input" + hint
                      + "; a loop unrolled over a dynamic axis is the usual cause"
                      + (". A float64 file unrolls RNN, GRU and LSTM: use dtype=np.float32"
                         if unrolled else ""))


def _buffer_name(tensor, buffers):
    """The name of the buffer that this constant views, or ``None``."""
    for name, array in buffers.items():
        if (np.may_share_memory(tensor.data, array) and tensor.data.size == array.size
                and np.array_equal(tensor.data.ravel(), array.ravel())):
            return name
    return None


def _build(run_a, run_b, names, output_names, params, buffers, dynamic_axes, unrolled):
    if _signature(run_a, params) != _signature(run_b, params):
        raise _structure_error(dynamic_axes, unrolled)

    consumer = {}
    for tensor in run_a.order:
        for parent in tensor._prev:
            consumer.setdefault(id(parent), tensor)

    builder = _Builder({*names, *output_names, *params.values(), *buffers})
    value, used = {}, set()
    for tensor, other in zip(run_a.order, run_b.order):
        key = id(tensor)
        if not tensor._prev:
            if key in run_a.slot:
                value[key] = names[run_a.slot[key]]
                used.add(value[key])
            elif key in params:
                value[key] = builder.const(tensor.data, params[key])
            else:
                buffer = _buffer_name(tensor, buffers)
                if buffer is None and not _same(tensor.data, other.data):
                    user = consumer.get(key)
                    if user is None:
                        raise _outside_tape("output", run_a.root)
                    raise _outside_tape(user._op, run_a.owner(user))
                if buffer is None:
                    value[key] = builder.const(tensor.data)
                else:
                    value[key] = builder.const(buffers[buffer], buffer)
                    if tensor.data.shape != buffers[buffer].shape:
                        value[key] = builder.add("Reshape", [
                            value[key], builder.ints(tensor.data.shape)])
            continue
        if tensor._op not in emitters:
            raise NotImplementedError(f"operation {tensor._op!r} in {run_a.owner(tensor)} "
                                      "has no ONNX emitter")
        try:
            attrs = _merge_attrs(tensor._attrs, other._attrs, tensor, other, run_a, run_b)
        except _Mismatch:
            raise _outside_tape(tensor._op, run_a.owner(tensor)) from None
        if tensor._op == "embedding" and isinstance(attrs["indices"], int):
            attrs = {"indices": names[attrs["indices"]]}
            used.add(attrs["indices"])
        site = _Site([value[id(p)] for p in tensor._prev], attrs, tensor.data.shape)
        value[key] = emitters[tensor._op](builder, site)

    for name in names:
        if name not in used:
            raise ValueError(f"input {name!r} is not used by the outputs")
    return builder, [value[id(t)] for t in run_a.outputs]


def _name_outputs(builder, produced, output_names):
    """Give each output its name: rename the node output, or add an Identity."""
    nodes = builder.nodes
    made = {o for _, _, outs, _ in nodes for o in outs}
    given = {}
    for produced_name, name in zip(produced, output_names):
        if produced_name in given:
            nodes.append(("Identity", [given[produced_name]], [name], {}))
        elif produced_name in made:
            nodes = [(op, [name if i == produced_name else i for i in ins],
                      [name if o == produced_name else o for o in outs], attrs)
                     for op, ins, outs, attrs in nodes]
            made.discard(produced_name)
            made.add(name)
        else:
            nodes.append(("Identity", [produced_name], [name], {}))
        given.setdefault(produced_name, name)
    builder.nodes = nodes


def _as_arrays(example_inputs):
    items = example_inputs if isinstance(example_inputs, (tuple, list)) else [example_inputs]
    arrays = []
    for item in items:
        array = np.asarray(item)
        if array.dtype.kind == "f":
            array = array.astype(np.float64)
        elif array.dtype.kind in "iub":
            array = array.astype(np.int64)
        else:
            raise TypeError(f"cannot trace an input of dtype {array.dtype}")
        arrays.append(array)
    return arrays


def trace(module, example_inputs, input_names=None, output_names=None, dynamic_axes=None,
          dtype=np.float32):
    """Trace ``module`` on ``example_inputs`` and return a ``Graph``.

    ``example_inputs`` is an array or a tuple of arrays: float arrays are
    tracked, integer arrays are token ids. ``dynamic_axes`` maps an input or
    output name to ``{axis: label}``. The module runs twice, in eval mode, on
    the example and on a random input one row shorter along each dynamic axis.
    A graph that differs between the runs depends on the input in a way the
    tape cannot express, and raises ``ValueError``. A value that is equal in
    both runs is written as a constant, so the check cannot see it: an integer
    division of a dynamic size, a numpy comparison that is true for both inputs,
    a Python branch. ``dtype`` is the float type that the file will have; see
    ``recurrent.one_node``. The ``training`` flag of every module is restored afterwards.
    """
    if not is_grad_enabled():
        raise RuntimeError("trace needs gradient tracking: call it outside no_grad()")
    arrays = _as_arrays(example_inputs)
    input_names = list(input_names or [f"input_{i}" for i in range(len(arrays))])
    if len(input_names) != len(arrays):
        raise ValueError(f"{len(arrays)} inputs but {len(input_names)} input names")
    dynamic_axes = {name: dict(axes) for name, axes in (dynamic_axes or {}).items()}
    for name, axes in dynamic_axes.items():
        if name in input_names:
            ndim = arrays[input_names.index(name)].ndim
            dynamic_axes[name] = {axis % ndim: label for axis, label in axes.items()}
    inputs_dynamic = {n: a for n, a in dynamic_axes.items() if n in input_names}

    params = {id(p): name for name, p in module.named_parameters()}
    buffers = dict(module.named_buffers())
    modes = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        with full_tape():
            run_a = _Run(module, arrays, dtype)
            run_b = _Run(module, _second_inputs(arrays, input_names, inputs_dynamic), dtype)
    finally:
        for m, mode in modes:
            m.training = mode

    output_names = list(output_names or [f"output_{i}" for i in range(len(run_a.outputs))])
    if len(output_names) != len(run_a.outputs):
        raise ValueError(f"{len(run_a.outputs)} outputs but {len(output_names)} output names")
    taken = [*input_names, *params.values(), *buffers]
    for name in output_names:
        if name in taken or output_names.count(name) > 1:
            raise ValueError(f"output name {name!r} is also the name of an input, a parameter, "
                             "a buffer or another output")
    for name in dynamic_axes:
        if name not in input_names + output_names:
            raise ValueError(f"dynamic_axes names {name!r}, which is no input or output; "
                             f"the names are {input_names + output_names}")
    unrolled = np.dtype(dtype) == np.float64 and any(
        isinstance(m, (RNN, GRU, LSTM)) for m in module.modules())
    builder, produced = _build(run_a, run_b, input_names, output_names, params, buffers,
                               inputs_dynamic, unrolled)
    _name_outputs(builder, produced, output_names)

    def output_shape(name, a, b):
        labels = dynamic_axes.get(name, {})
        return tuple(labels.get(i, f"{name}_dim{i}" if x != y else x)
                     for i, (x, y) in enumerate(zip(a.shape, b.shape)))

    def input_shape(name, array):
        labels = dynamic_axes.get(name, {})
        return tuple(labels.get(i, size) for i, size in enumerate(array.shape))

    return Graph(
        inputs=[(n, a.dtype, input_shape(n, a)) for n, a in zip(input_names, arrays)],
        outputs=[(n, np.dtype(np.float64), output_shape(n, a.data, b.data))
                 for n, a, b in zip(output_names, run_a.outputs, run_b.outputs)],
        nodes=builder.nodes,
        initializers=builder.initializers,
        constants=builder.constants,
    )
