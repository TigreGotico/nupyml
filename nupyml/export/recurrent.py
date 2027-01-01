"""Recurrent layers in an ONNX file: one operator for the whole sequence.

The trace of the loop of a recurrent layer holds one node for each time step, so
the graph is right for one length only. The trace records one tape node for the
whole layer instead, and that node becomes ``RNN``, ``GRU``, ``LSTM`` or, for
FastGRNN, a ``Scan``. ``load_onnx`` runs the same operators on ``Tensor`` s.

``RNN``, ``LSTM`` and ``GRU`` have the equations of the ONNX operators. The
order of the gates differs: nupyml has ``i f g o`` and ``r z n``, ONNX has
``i o f c`` and ``z r h``. The reset gate of the GRU multiplies ``h @ W_hh``,
which is ``linear_before_reset=1``. FastGRNN has one gate that two trained
scalars scale, and no ONNX recurrent operator has that form.
"""
import inspect

import numpy as np

from ..autograd import Tensor, no_grad
from ..nn.fast_grnn import FastGRNN, FastGRNNCell
from ..nn.recurrent import GRU, LSTM, RNN
from .graph import Graph

# For each ONNX gate block, the nupyml block that holds its weights.
_BLOCKS = {RNN: (0,), GRU: (1, 0, 2), LSTM: (0, 3, 1, 2)}
# The methods that hold the equations. One set on the object replaces them.
_EQUATIONS = {"forward", "_step", "_unroll", "_masked"}


def _weights(layer):
    if type(layer) is not FastGRNN:
        return [layer.W_ih, layer.W_hh, layer.b]
    cell = layer.cell
    w = [cell.W] if cell.w_rank is None else [cell.W1, cell.W2]
    u = [cell.U] if cell.u_rank is None else [cell.U1, cell.U2]
    return [*w, *u, cell.b_z, cell.b_h, cell.zeta, cell.nu]


def one_node(layer, dtype):
    """A ``forward`` that records the sequence of ``layer`` as one tape node.

    ``None`` when ``layer`` is not a recurrent layer of nupyml. A subclass, a cell
    of a subclass or a method set on the object can compute something else, so
    it is unrolled. A call with
    ``lengths`` is unrolled. So is a float64 file of ``RNN``, ``GRU`` or
    ``LSTM``: onnxruntime has these operators for float32 only, and an unrolled
    graph is right for the traced length only.
    """
    kind = type(layer)
    if kind is FastGRNN:
        if type(layer.cell) is not FastGRNNCell or "_step" in vars(layer.cell):
            return None
    elif kind not in _BLOCKS or np.dtype(dtype) == np.float64:
        return None
    if _EQUATIONS & vars(layer).keys():
        return None
    forward = layer.forward
    signature = inspect.signature(forward)      # the state is ``h0`` or ``state``

    def run(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        x, state, lengths, reverse = call.args
        x = Tensor._wrap(x)
        if lengths is not None:
            return forward(x, state, lengths, reverse)
        with no_grad():
            out, final = forward(x, state, None, reverse)
        H = layer.hidden_size
        # The zeros give a state of one row the batch size of ``x``.
        initial = [] if state is None else [Tensor.batch_zeros(x, H) + s for s in
                                            (state if kind is LSTM else [state])]
        if x.ndim != 3 or any(s.shape != (len(x.data), H) for s in initial):
            return forward(x, state, None, reverse)
        data = out.data
        if kind is LSTM:
            # The final cell state is one more row, so that one tensor holds both.
            data = np.concatenate([data, final[1].data[:, None, :]], axis=1)
        attrs = {"kind": kind.__name__, "reverse": bool(reverse), "hidden": H,
                 "input": x.shape[2], "n_states": len(initial)}
        if kind is FastGRNN:
            attrs.update(low_w=layer.cell.w_rank is not None,
                         low_u=layer.cell.u_rank is not None)
        node = Tensor._make(data, (x, *_weights(layer), *initial), None, "recurrent", attrs)
        last = 0 if reverse else -1
        if kind is not LSTM:
            return node, node[:, last, :]
        states = node[:, :-1, :]
        return states, (states[:, last, :], node[:, -1, :])

    return run


# ----------------------------------------------------------------------------
# writing
# ----------------------------------------------------------------------------

def _time_first(b, x):
    return b.add("Transpose", [x], {"perm": [1, 0, 2]})


def _zeros_like_batch(b, x, size):
    """Zeros ``(len(x), size)`` for the batch of ``x`` at run time."""
    window = [b.ints(v) for v in ([0], [1], [0], [1])]
    batch = b.add("Slice", [b.add("Shape", [x])] + window)
    shape = b.add("Concat", [batch, b.ints([size])], {"axis": 0})
    return b.add("Expand", [b.const(np.zeros((1, size))), shape])


def _onnx_operator(b, n):
    kind = {"RNN": RNN, "GRU": GRU, "LSTM": LSTM}[n.attrs["kind"]]
    H, blocks = n.attrs["hidden"], _BLOCKS[kind]
    x, w_ih, w_hh, bias, *states = n.inputs

    def ordered(value, axis):
        if len(blocks) == 1:
            return value
        parts = [b.add("Slice", [value] + [b.ints([v]) for v in
                                           (k * H, (k + 1) * H, axis, 1)])
                 for k in blocks]
        return b.add("Concat", parts, {"axis": axis})

    def one_direction(value):
        return b.add("Unsqueeze", [value, b.ints([0])])

    weight, recurrent = (one_direction(b.add("Transpose", [ordered(w, 1)], {"perm": [1, 0]}))
                         for w in (w_ih, w_hh))
    bias = b.add("Concat", [ordered(bias, 0), b.const(np.zeros(len(blocks) * H))], {"axis": 0})
    inputs = [_time_first(b, x), weight, recurrent, one_direction(bias)]
    if states:
        inputs += [""] + [one_direction(s) for s in states]
    attrs = {"hidden_size": H, "direction": "reverse" if n.attrs["reverse"] else "forward"}
    if kind is GRU:
        attrs["linear_before_reset"] = 1
    outputs = [b.fresh("states"), b.fresh("last")] + ([b.fresh("cell")] if kind is LSTM else [])
    b.nodes.append((n.attrs["kind"], inputs, outputs, attrs))
    states = _time_first(b, b.add("Squeeze", [outputs[0], b.ints([1])]))
    if kind is not LSTM:
        return states
    return b.add("Concat", [states, _time_first(b, outputs[2])], {"axis": 1})


def _fast_grnn_scan(b, n):
    H = n.attrs["hidden"]
    x, *weights = n.inputs[:len(n.inputs) - n.attrs["n_states"]]
    start = n.inputs[-1] if n.attrs["n_states"] else _zeros_like_batch(b, x, H)
    w = [weights.pop(0) for _ in range(1 + n.attrs["low_w"])]
    u = [weights.pop(0) for _ in range(1 + n.attrs["low_u"])]
    b_z, b_h, zeta, nu = weights
    sequence = _time_first(b, x)

    outer, b.nodes = b.nodes, []
    h, x_t = b.fresh("h"), b.fresh("x_t")

    def times(value, factors):
        for factor in factors:
            value = b.add("MatMul", [value, factor])
        return value

    shared = b.add("Add", [times(x_t, w), times(h, u)])
    z = b.add("Sigmoid", [b.add("Add", [shared, b_z])])
    candidate = b.add("Tanh", [b.add("Add", [shared, b_h])])
    keep = b.add("Sub", [b.const(1.0), z])
    scale = b.add("Add", [b.add("Mul", [b.add("Sigmoid", [zeta]), keep]),
                          b.add("Sigmoid", [nu])])
    new = b.add("Add", [b.add("Mul", [scale, candidate]), b.add("Mul", [z, h])])
    row = b.add("Identity", [new])
    body_nodes, b.nodes = b.nodes, outer

    float_type = np.dtype(np.float64)
    body = Graph(inputs=[(h, float_type, ("state_batch", H)),
                         (x_t, float_type, ("state_batch", n.attrs["input"]))],
                 outputs=[(new, float_type, ("state_batch", H)),
                          (row, float_type, ("state_batch", H))],
                 nodes=body_nodes)
    direction = int(n.attrs["reverse"])
    outputs = [b.fresh("last"), b.fresh("states")]
    b.nodes.append(("Scan", [start, sequence], outputs,
                    {"body": body, "num_scan_inputs": 1,
                     "scan_input_directions": [direction],
                     "scan_output_directions": [direction]}))
    return _time_first(b, outputs[1])


def emit_recurrent(b, n):
    return (_fast_grnn_scan if n.attrs["kind"] == "FastGRNN" else _onnx_operator)(b, n)


# ----------------------------------------------------------------------------
# reading back
# ----------------------------------------------------------------------------

_ACTIVATIONS = {"RNN": [b"Tanh"], "GRU": [b"Sigmoid", b"Tanh"],
                "LSTM": [b"Sigmoid", b"Tanh", b"Tanh"]}


def _runner(op):
    def run(x, w, r, bias=None, lengths=None, h=None, c=None, peephole=None, *, hidden_size=None,
            direction=b"forward", linear_before_reset=0, activations=None, **other):
        refused = [name for name, bad in (
            ("sequence_lens", lengths is not None), ("P", peephole is not None),
            ("direction", direction not in (b"forward", b"reverse")),
            ("activations", activations not in (None, _ACTIVATIONS[op])),
            ("linear_before_reset", (op == "GRU") != bool(linear_before_reset))) if bad]
        # 0 is the default of both; torch writes it out
        refused += sorted(k for k, v in other.items() if not (k in ("layout", "input_forget") and v == 0))
        if refused:
            raise NotImplementedError(f"this form of the ONNX {op} operator is not supported: "
                                      f"{', '.join(refused)}")
        H = r.shape[-1] if hidden_size is None else int(hidden_size)
        n_steps, batch = x.shape[:2]
        if n_steps == 0:
            raise ValueError(f"an ONNX {op} needs at least one time step")
        if bias is None:
            bias = Tensor(np.zeros((1, 2 * w.shape[1])))
        zeros = np.zeros((batch, H))
        h = Tensor(zeros) if h is None else h[0, :, :]
        c = Tensor(zeros) if c is None else c[0, :, :]
        drive = x @ w[0].transpose() + bias[0, :bias.shape[1] // 2]
        recurrent = r[0].transpose()
        r_bias = bias[0, bias.shape[1] // 2:]
        states = [None] * n_steps
        steps = range(n_steps)
        for t in reversed(steps) if direction == b"reverse" else steps:
            from_x, from_h = drive[t], h @ recurrent + r_bias
            if op == "RNN":
                h = (from_x + from_h).tanh()
            elif op == "GRU":
                z = (from_x[:, :H] + from_h[:, :H]).sigmoid()
                reset = (from_x[:, H:2 * H] + from_h[:, H:2 * H]).sigmoid()
                new = (from_x[:, 2 * H:] + reset * from_h[:, 2 * H:]).tanh()
                h = (1.0 - z) * new + z * h
            else:
                gates = from_x + from_h
                i, o, f = (gates[:, k * H:(k + 1) * H].sigmoid() for k in range(3))
                c = f * c + i * gates[:, 3 * H:].tanh()
                h = o * c.tanh()
            states[t] = h
        last = [h.reshape(1, batch, H)] + ([c.reshape(1, batch, H)] if op == "LSTM" else [])
        return (Tensor.stack(states, axis=0).reshape(n_steps, 1, batch, H), *last)

    return run


RUNNERS = {op: _runner(op) for op in ("RNN", "GRU", "LSTM")}
