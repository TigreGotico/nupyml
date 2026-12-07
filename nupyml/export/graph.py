"""A computation graph in ONNX terms, with no dependency on the ``onnx`` package."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Graph:
    """The input of an ONNX writer.

    ``inputs`` and ``outputs`` are lists of ``(name, dtype, shape)``; a shape
    entry is an int, or a string for a dynamic axis. ``nodes`` is a list of
    ``(op_type, input_names, output_names, attrs)`` in execution order, with
    ONNX operator and attribute names (opset 13 to 17). ``initializers`` maps a
    name to a numpy array: a float array stands for the float type of the file,
    an int16 or int32 array for that type, any other integer array for int64,
    a bool array for bool. A ``Graph`` as a node attribute is a subgraph.
    ``constants`` lists the initializers that are constants of the export, not
    weights or buffers; ``None`` when the graph does not say.
    """

    inputs: list
    outputs: list
    nodes: list = field(default_factory=list)
    initializers: dict = field(default_factory=dict)
    constants: list = None
