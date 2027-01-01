# Export to ONNX
<!-- agent-hint
covers: to_onnx and load_onnx for nn modules, dynamic axes, the errors of an export, and the table of exported classes
source: nupyml/export/trace.py, nupyml/export/onnx.py, benchmarks/onnx_support.py
generated: the two tables and the figure come from benchmarks/results/onnx_support.json through docs/img/plot_onnx_parity.py
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 11-export-taggers.md
-->

`nupyml.export.to_onnx` writes a trained `nn.Module` as an ONNX file. A runtime such as onnxruntime then gives the same outputs with no nupyml installed. `load_onnx` reads the file back as a module that you can train.

## Example

```python
import os
import tempfile

import numpy as np
import onnxruntime
from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.export import load_onnx, to_onnx

rng = np.random.RandomState(0)
model = nn.Sequential(nn.Linear(4, 8, rng=rng), nn.ReLU(), nn.Linear(8, 3, rng=rng))
path = os.path.join(tempfile.mkdtemp(), "model.onnx")
to_onnx(model, rng.normal(size=(5, 4)), path, input_names=["x"], output_names=["scores"],
        dynamic_axes={"x": {0: "batch"}})

session = onnxruntime.InferenceSession(path)
batch = rng.normal(size=(2, 4)).astype(np.float32)
scores = session.run(["scores"], {"x": batch})[0]
print(scores.shape, bool(np.abs(scores - model(Tensor(batch)).data).max() < 1e-5))
# (2, 3) True
```

The example input has 5 rows, and the session runs on 2 rows. The name `"batch"` in `dynamic_axes` makes axis 0 free.

## Install

The export needs the `onnx` package. onnxruntime is necessary only to run the file.

```bash
uv pip install "nupyml[onnx]" onnxruntime
```

## How the export works

```mermaid
flowchart LR
    M[Module in eval mode] --> A[Forward pass on the example input]
    M --> B[Forward pass on a second, random input]
    A --> C[Walk the autograd tape from the outputs]
    B --> C
    C --> D{Do the two graphs agree?}
    D -- yes --> E[Graph with ONNX operator names]
    D -- no --> F[ValueError that names the operation]
    E --> G[ONNX file, checked by onnx.checker]
```

1. A forward pass leaves each operation on the autograd tape. The export walks the tape and writes one or more ONNX nodes for each operation.
2. The module runs two times, on your example and on a random input. The second input is one row shorter along each dynamic axis.
3. A constant that differs between the two runs depends on the input. The export refuses it, because the file would hold the value of the example.
4. A value that is equal in the two runs becomes a constant of the file. The check cannot see such a value: see [Limits](#limits).
5. Each module returns to the `training` state that it had before the call.

Parameters keep their `named_parameters()` names in the file, and buffers keep their `named_buffers()` names.

## Arguments of `to_onnx`

| Argument | Meaning |
| :--- | :--- |
| `obj` | An `nn.Module`, a fitted sequence tagger (see [Export taggers](11-export-taggers.md)), or a fitted estimator (see [Export estimators](12-export-estimators.md)) |
| `example_inputs` | An array or a tuple of arrays. Float arrays are data. Integer arrays are token ids |
| `path` | Where to write the file. With no path, the function only returns the `ModelProto` |
| `input_names`, `output_names` | Names in the file. The defaults are `input_0`, `input_1` and `output_0`, `output_1` |
| `dynamic_axes` | `{name: {axis: label}}` for each axis that can change length |
| `dtype` | `np.float32` (the default) or `np.float64` for the weights and the data |
| `opset` | 13 to 17. The default is 17 |

## Masks that depend on the input

A comparison of tensors (`>`, `>=`, `<`, `<=`, `==`, `!=`) is an operation on the tape, so the export writes it. Use the comparison as the condition of `Tensor.where`, or multiply by it.

```python
class Shrink(nn.Module):
    def forward(self, x):
        return Tensor.where((x > -0.5) & (x < 0.5), 0.0, x)


proto = to_onnx(Shrink(), rng.normal(size=(3, 2)))
session = onnxruntime.InferenceSession(proto.SerializeToString())
x = np.array([[0.2, 2.0], [-0.4, -1.0], [0.6, 0.0]], dtype=np.float32)
print(session.run(None, {"input_0": x})[0].tolist())
# [[0.0, 2.0], [0.0, -1.0], [0.6000000238418579, 0.0]]
```

A mask made with numpy from `x.data` is outside the tape, and the export refuses it.

## Errors of an export

| Error | Cause | What to do |
| :--- | :--- | :--- |
| `ValueError`: operation ... uses a value computed from the input outside the tape | The module computes a mask or an index with numpy from the input data, for example `x.data > 0` | Compute the value with `Tensor` operations, for example `x > 0`. See [Masks that depend on the input](#masks-that-depend-on-the-input) |
| `ValueError`: the graph structure depends on the input | A Python loop runs once for each step of a dynamic axis, or a float64 file holds `RNN`, `GRU` or `LSTM` | Remove the axis from `dynamic_axes`, so that the file has a fixed length. For a recurrent layer, use `dtype=np.float32` |
| `ValueError`: dynamic axis ... needs a size of 2 or more | The example has fewer than 2 rows on a dynamic axis | Give 2 rows or more on each dynamic axis |
| `ValueError`: input ... of the example has no elements | An example array has a length of 0 on one axis | Give an example with one row or more |
| `ValueError`: dynamic_axes names ..., which is no input or output | A key of `dynamic_axes` is not a name of the file | Use the names of `input_names` and `output_names`, or the defaults |
| `ValueError`: output name ... is also the name of an input, a parameter, a buffer or another output | A name of `output_names` is taken. Each parameter and each array attribute of the module reserves its name | Give the output another name |
| `ValueError`: a value of the graph is outside the range of float32 | A weight or a constant of the module, for example a bound of `clip`, is finite, but it is `inf` as float32 | Export with `dtype=np.float64`. For a bound that is open, give `np.inf` |
| `ValueError`: a divisor of the graph is 0 in float32 | A divisor is not 0, but it is 0 as float32 | Export with `dtype=np.float64` |
| `ValueError`: dtype must be np.float32 or np.float64 | `dtype` is another type | Use `np.float32` or `np.float64` |
| `TypeError`: unknown keyword arguments for a module | A keyword that `to_onnx` does not have, for example a spelling error | Correct the keyword |
| `NotImplementedError`: ... has no ONNX emitter | The tape holds an operation that the export cannot write | Use another layer, or add an emitter in `nupyml/export/trace.py` |
| `RuntimeError`: trace needs gradient tracking | The call is inside `no_grad()` | Call `to_onnx` outside `no_grad()` |

## Read a file back

```python
again = load_onnx(path)
print(sorted(name for name, _ in again.named_parameters()) == sorted(model.state_dict()))
x = Tensor(batch.astype(np.float64))
print(bool(np.abs(again(x).data - model(x).data).max() < 1e-6))
# True
# True
```

`load_onnx` returns an `OnnxModule`. Its float weights are parameters under the names of the file, so an optimizer can train them. It reads the operators that the export of a module writes, `RNN`, `GRU`, `LSTM` and `Scan` of a recurrent layer too. A file with another operator, or with a form of an operator that it does not run, raises `NotImplementedError` that names the operator. A node whose inputs are all integers, booleans or strings runs with the evaluator of `onnx`. No gradient flows there. A `Cast` of a float runs when it keeps the value: to the same type, or to a wider one. The file of a linear tagger has such operators (`Or`, for one), so `load_onnx` does not read it. The running statistics of batch normalisation are float initializers too, so they also load as parameters.

## Sequence models

Name the time axis in `dynamic_axes`, and one file serves every length.

```python
import numpy as np
from nupyml import nn
from nupyml.export import to_onnx

model = nn.LSTM(8, 16, rng=0)
x = np.random.default_rng(0).standard_normal((2, 5, 8))
proto = to_onnx(model, x, dynamic_axes={"input_0": {0: "batch", 1: "time"}})
print(sum(node.op_type == "LSTM" for node in proto.graph.node))
# 1
```

| Class | In the file |
| :--- | :--- |
| `RNN` | The ONNX `RNN` operator |
| `GRU` | The ONNX `GRU` operator with `linear_before_reset=1` |
| `LSTM` | The ONNX `LSTM` operator, with no peepholes |
| `Bidirectional`, `SequenceTagger` | Two of these operators for each layer, one in reverse |
| `FastGRNN` | `Scan`, because no ONNX recurrent operator has its gate |
| `TransformerDecoderLayer` | The causal mask comes from the length of the input. A `mask` that you give is a constant, so the file has a fixed length |
| `PositionalEncoding` | With a dynamic time axis, the file holds the whole table of `max_len` positions. With a fixed axis, it holds the rows of the traced length |

The longest input of a `PositionalEncoding` file is `max_len` steps.

## Exported classes

`benchmarks/onnx_support.py` exports one model for each row and compares onnxruntime with nupyml on an input that differs from the example. `nupyml.nn` has 183 public module classes: 54 export, 6 raise an error, and 123 have no row in the script. Of those 123, 71 are losses, which take a target and are not part of a deployed model.

![Largest float32 difference between onnxruntime and nupyml for the 54 exported classes: the largest is DeepSets at 2.7e-06, and the test limit is 1.0e-04.](img/onnx_parity.png)

`img/plot_onnx_parity.py` makes this figure and the two tables from `benchmarks/results/onnx_support.json`.

| Class | Largest difference, float32 | Largest difference, float64 |
| :--- | :--- | :--- |
| `DeepSets` | 2.7e-06 | 3.6e-15 |
| `LeNet5` | 2.4e-06 | no float64 kernel |
| `TransformerEncoderLayer` | 1.4e-06 | 3.6e-15 |
| `VisionTransformer` | 1.4e-06 | 3.1e-15 |
| `TransformerDecoderLayer` | 1.3e-06 | 3.6e-15 |
| `Discriminator` | 9.9e-07 | 5.2e-10 |
| `SwiGLU` | 6.7e-07 | 8.9e-16 |
| `SiameseNetwork` | 6.5e-07 | 0.0e+00 |
| `VAE` | 5.4e-07 | 1.2e-16 |
| `MultiHeadAttention` | 5.1e-07 | 8.9e-16 |
| `HyperNetwork` | 5.0e-07 | 4.4e-16 |
| `ResidualBlock` | 4.2e-07 | 1.0e-15 |
| `MADE` | 3.8e-07 | 0.0e+00 |
| `MixtureDensityNetwork` | 3.4e-07 | 4.4e-16 |
| `PointNet` | 3.2e-07 | 0.0e+00 |
| `LinearAttention` | 3.1e-07 | 4.4e-16 |
| `RNN` | 3.0e-07 | 2.2e-16 |
| `StochasticDepth` | 2.6e-07 | 0.0e+00 |
| `GroupNorm` | 2.5e-07 | 4.4e-16 |
| `InstanceNorm` | 2.4e-07 | 4.4e-16 |
| `AutoEncoder` | 2.1e-07 | 2.2e-16 |
| `Mish` | 2.0e-07 | 1.1e-16 |
| `BatchNorm2d` | 1.8e-07 | 0.0e+00 |
| `LayerNorm` | 1.8e-07 | 3.3e-16 |
| `PositionalEncoding` | 1.8e-07 | 0.0e+00 |
| `HighwayNetwork` | 1.5e-07 | 2.2e-16 |
| `Linear` | 1.5e-07 | 0.0e+00 |
| `MaskedLinear` | 1.5e-07 | 0.0e+00 |
| `Softplus` | 1.2e-07 | 2.2e-16 |
| `RMSNorm` | 1.1e-07 | 2.2e-16 |
| `FastGRNN` | 1.0e-07 | 1.1e-16 |
| `SequenceTagger` | 9.8e-08 | 3.1e-16 |
| `Embedding` | 9.5e-08 | 0.0e+00 |
| `BatchNorm1d` | 9.4e-08 | 0.0e+00 |
| `SELU` | 9.4e-08 | 2.2e-16 |
| `AttentionMILPooling` | 9.3e-08 | 2.2e-16 |
| `SiLU` | 9.2e-08 | 1.7e-16 |
| `Tanh` | 8.9e-08 | 1.1e-16 |
| `Sequential` | 8.8e-08 | 2.2e-16 |
| `GELU` | 7.8e-08 | 1.1e-16 |
| `GRU` | 7.1e-08 | 2.2e-16 |
| `Bidirectional` | 6.5e-08 | 1.1e-16 |
| `ELU` | 6.4e-08 | 2.2e-16 |
| `FastGRNNCell` | 6.3e-08 | 2.8e-17 |
| `Sigmoid` | 5.8e-08 | 1.1e-16 |
| `Flatten` | 5.6e-08 | 0.0e+00 |
| `LeakyReLU` | 5.6e-08 | 0.0e+00 |
| `ReLU` | 5.6e-08 | 0.0e+00 |
| `MatryoshkaEncoder` | 4.7e-08 | 0.0e+00 |
| `LSTM` | 4.6e-08 | 2.2e-16 |
| `GLU` | 4.5e-08 | 2.2e-16 |
| `SqueezeExcitation` | 4.1e-08 | 1.1e-16 |
| `Softmax` | 3.3e-08 | 1.1e-16 |
| `KAN` | 2.7e-08 | 1.4e-16 |

These classes raise an error:

| Class | Reason |
| :--- | :--- |
| `CausalConv1d` | operation concatenate in CausalConv1d uses a value computed from the input outside the tape |
| `CausalLanguageModel` | operation embedding in Embedding uses a value computed from the input outside the tape |
| `RelativePositionAttention` | getitem with an index of type ndarray has no ONNX emitter |
| `SetTransformer` | operation matmul in Linear uses a value computed from the input outside the tape |
| `StateSpaceModel` | operation mul in StateSpaceModel uses a value computed from the input outside the tape |
| `TemporalConvNet` | operation concatenate in CausalConv1d uses a value computed from the input outside the tape |

## Limits

- The export writes the forward pass of eval mode. Dropout is absent from the file, and batch normalisation uses its running statistics.
- A float64 file of `RNN`, `GRU` or `LSTM` has a fixed time length, because onnxruntime has these operators for float32 only. A call of a recurrent layer with `lengths` has a fixed length too.
- A file with a dynamic time axis needs at least one time step. At length 0, onnxruntime stops the whole process for a `GRU`, and raises an error for `RNN`, `LSTM` and `FastGRNN`.
- The two runs cannot find a value that is equal in both. Three examples: an integer division of a dynamic length (`T // 2` is 2 for 5 rows and for 4 rows), a numpy comparison of the data that is true for both inputs, and a Python branch (`if x.shape[0] > 2` or `if x.mean() > 0`). The file then holds the value of the example. Compare the file with the module on an input of another shape when the module has such code.
- The file holds no training state. Keep the npz file of `Module.save` to continue training with nupyml.

---
[← Sequence labelling](09-sequence-labelling.md) · [Home](index.md) · [Export taggers →](11-export-taggers.md)
