"""Write a module as an ONNX file. ``onnx`` is imported when a function runs."""
import numpy as np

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
