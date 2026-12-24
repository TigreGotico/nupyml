# Neural networks
<!-- agent-hint
covers: the autograd Tensor, Module, layers, losses, optimizers, a training loop and gradcheck
source: nupyml/autograd/, nupyml/nn/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 04-library-map.md
-->

The neural network stack is a PyTorch-shaped API over a tape-based reverse-mode autograd engine. The engine is `nupyml.autograd`. The layers, losses and optimizers are `nupyml.nn`.

## Example

```python
import numpy as np
from nupyml import nn
from nupyml.autograd import Tensor, gradcheck
from nupyml.datasets import make_moons

x = Tensor([[1.0, 2.0]], requires_grad=True)
(x ** 2).sum().backward()
print(x.grad)

X, y = make_moons(n_samples=200, noise=0.2, random_state=0)
rng = np.random.RandomState(0)
model = nn.Sequential(nn.Linear(2, 16, rng=rng), nn.ReLU(), nn.Linear(16, 2, rng=rng))
opt = nn.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(30):
    for xb, yb in nn.DataLoader(X, y, batch_size=50, random_state=epoch):
        opt.zero_grad()
        loss = loss_fn(model(Tensor(xb)), yb)
        loss.backward()
        opt.step()
    if epoch % 10 == 9:
        print(epoch + 1, round(float(loss.data), 3))
model.eval()
pred = model(Tensor(X)).data.argmax(axis=1)
print((pred == y).mean())

w = Tensor(rng.normal(size=(3, 2)), requires_grad=True)
print(gradcheck(lambda a: (a @ a.T).sum(), [w]))
# [[2. 4.]]
# 10 0.185
# 20 0.224
# 30 0.172
# 0.905
# True
```

## Steps

1. Wrap numpy data in a `Tensor`. Set `requires_grad=True` for values that need a gradient. Every operation on a tensor records itself on a tape.
2. Call `backward()` on a scalar tensor. The call walks the tape in reverse topological order and fills `.grad` on each tensor that requires one.
3. Build a model from `nn.Module` classes. `nn.Sequential` chains layers. `parameters()` yields every learnable tensor.
4. Pick a loss and an optimizer. `CrossEntropyLoss` takes logits and integer labels.
5. In each step, call `opt.zero_grad()`, compute the loss, call `loss.backward()` and call `opt.step()`. `nn.DataLoader` yields shuffled mini-batches of `(X, y)`.
6. Call `model.eval()` before you predict. Dropout and batch normalisation behave differently in training and in inference.
7. Check a new operation with `gradcheck(fn, inputs)`. It compares the analytic gradient with central differences. The test suite checks every operation of the engine this way.

## Dtype

`Tensor` keeps a float32 input as float32. Other inputs become float64. `Tensor(values, dtype=np.float32)` sets the dtype. `Module.astype(dtype)` casts the floating-point parameters and buffers of a module in place and returns the module. It supports float32 and float64. Integer buffers keep their dtype. It does not cast existing gradients; call `zero_grad()` before it after a backward pass.

A model with float32 parameters gives float32 outputs and gradients for float32 input. Two dtypes combine as in numpy, with one exception for scalars:

- A number keeps the dtype of the tensor. This includes numpy scalars such as `np.float64(2)` and `np.sqrt(2)`, which numpy itself promotes.
- An array of booleans keeps the dtype of the tensor.
- An array of float64 or of integers with a float32 tensor gives float64. So a loss with a float64 target is float64. Cast the target with `y.astype(np.float32)` to stay in float32.

The estimators, such as `MLPClassifier`, compute in float64 for each input.

```python
import numpy as np
from nupyml import nn
from nupyml.autograd import Tensor

model = nn.Sequential(nn.Linear(2, 3, rng=np.random.RandomState(0)))
model.astype(np.float32)
x = Tensor(np.ones((1, 2), dtype=np.float32))
print(model(x).dtype)
# float32
```

`gradcheck` temporarily uses float64 data for each input. It restores the original arrays and dtypes before it returns. The caller's tensors receive the analytic gradient. The gradient keeps the input dtype.

`benchmarks/dtype_training.py` trains an MLP and an LSTM in both dtypes and writes `benchmarks/results/dtype_training.json`. The committed results show final-loss differences below `1e-3` and record the time and peak memory of each run.

## Sequences of different lengths

`RNN`, `GRU`, `LSTM`, `FastGRNN` and `Bidirectional` read a batch `(n_sequences, n_steps, n_features)`. Pad shorter sequences on the right and give `lengths`, the number of real steps of each sequence.

```python
rng = np.random.RandomState(0)
lstm = nn.LSTM(3, 4, rng=rng)
batch = rng.normal(size=(2, 5, 3))
out, (h, c) = lstm(Tensor(batch), lengths=[5, 2])
alone, (h_alone, _) = lstm(Tensor(batch[1:, :2]))
print(np.allclose(out.data[1, :2], alone.data[0]), np.allclose(h.data[1], h_alone.data[0]))
print(np.abs(out.data[1, 2:]).max())
# True True
# 0.0
```

- The outputs at the padded steps are 0, and the padded input values are not read.
- The final state of a sequence is the state at its last real step.
- `reverse=True` on `RNN`, `GRU`, `LSTM` and `FastGRNN` reads from the last real step to the first. The outputs keep the order of the input. `Bidirectional` uses it for its second direction.
- `lengths` must hold integers from 1 to `n_steps`. Other values raise `ValueError`.

One time step of `LSTM` is one node on the tape, with its own backward rule. `benchmarks/lstm_step.py` compares it with the same LSTM made of `Tensor` operations and writes `benchmarks/results/lstm_step.json`.

For a model that labels each token of a sentence, see [The neural tagger](09-sequence-labelling.md#the-neural-tagger).

## A very small recurrent cell

`FastGRNN` is a gated recurrent layer with one gate (Kusupati et al., 2018). The gate and the candidate state read the same two matrices, so the layer has about one third of the parameters of a `GRU` of the same size. Use it when the model must be very small, for example a wake-word detector on a microcontroller. `w_rank` and `u_rank` write a matrix as a product of two thin matrices, which makes the model smaller again. `FastGRNNCell` is one time step, for input that arrives one frame at a time.

```python
def size(layer):
    return sum(p.data.size for p in layer.parameters())


print(size(nn.GRU(10, 20)), size(nn.FastGRNN(10, 20)), size(nn.FastGRNN(10, 20, w_rank=4, u_rank=4)))
layer = nn.FastGRNN(3, 4, rng=0)
frames = np.random.RandomState(0).normal(size=(1, 5, 3))
whole, final = layer(Tensor(frames))
state = None
for t in range(5):
    state = layer.cell(Tensor(frames[:, t]), state)
print(np.allclose(state.data, final.data))
# 1860 642 322
# True
```

The layer has no sparse training and no byte quantisation, which the paper also uses to reduce the size.

## Comparisons and masks

`>`, `>=`, `<`, `<=`, `==` and `!=` on a tensor return a mask: a tensor of 1.0 and 0.0 in the dtype of the tensor. The comparison is on the tape, so the [ONNX export](10-export-onnx.md#masks-that-depend-on-the-input) can write it. A mask has no derivative. The gradient flows through the values that it selects.

```python
x = Tensor([-2.0, -0.5, 0.5, 2.0], requires_grad=True)
inside = (x > -1.0) & (x < 1.0)
y = Tensor.where(inside, x * x, x)
y.sum().backward()
print(inside.data)
print(x.grad)
# [0. 1. 1. 0.]
# [ 1. -1.  1.  1.]
```

- `&`, `|` and `~` combine masks. They raise `TypeError` for a tensor with other values than 0 and 1.
- `x[mask]` selects the elements of a tensor. To index a numpy array, compare the data: `array[x.data > 0]`.
- `if a < b:` works for tensors of one element. For more elements it raises `ValueError`, the same as numpy.
- `==` and `!=` compare elements. To find out if two names hold one tensor, use `a is b`. Sets and dictionaries hold tensors by identity.
- With a value that is not an array, such as `None`, a string or another object, `==` is `False` and `!=` is `True`.
- An array or a list must hold bool, integer or float values. For another dtype, such as object, string, datetime or complex, each comparison raises `TypeError` that names the dtype. Convert the values first, for example `x == labels.astype(int)`.
- A pandas Series, DataFrame, Index or array follows the same rules on each side. An operator between pandas values and a tensor returns a tensor. A missing value in an `Int64` or `Float64` column becomes NaN, which is not equal to any value. Remove such rows before you count correct labels.
- A mask records its inputs only while the ONNX export traces the module. Thus a running count such as `positives + (x > 0).sum()` keeps no graph.

A mask is not a numpy bool array. In the table, `x`, `y`, `a` and `b` are tensors, and `array` is a numpy array.

| Expression | Result | Write |
| :--- | :--- | :--- |
| `array[x > 0]` | `IndexError` | `array[x.data > 0]` |
| `(x > 0).any()`, `.all()`, `.astype(int)` | `AttributeError` | `(x.data > 0).any()` |
| `(x > 0) + (y > 0)` | a sum, which can be 2 | `(x > 0) \| (y > 0)` |
| `(x > 0) ^ (y > 0)` | `TypeError` | `(x > 0) != (y > 0)` |
| `np.sum(x > 0)`, `np.mean((x > 0) == labels)` | `TypeError` | `np.mean((x.data > 0) == labels)` |
| `int((x > 0).sum())`, `f"{(x > 0).sum():.1f}"` | `TypeError` | `int((x > 0).sum().item())`, `f"{(x > 0).sum().item():.1f}"` |
| `sum(x > 0)`, `(x > 0).sum()` | a tensor | `(x.data > 0).sum()` |
| `array * (x > 0)`, `array + (x > 0)` | a tensor | `array * (x.data > 0)` |
| `np.asarray(x > 0)` | an array of tensor objects | `x.data > 0` |
| `(x > 0).dtype` | the float dtype of `x` | `(x.data > 0).dtype` |
| `array[:] = x > 0` | `ValueError` | `array[:] = x.data > 0` |
| `x[index]`, with a tensor of 0 and 1 in `index` | selects the elements where `index` is 1 | `x[index.data.astype(int)]` to take elements by position |
| `if x:` | the truth of one value, `ValueError` for more | `if len(x):` for the length |
| `a == b` to find one tensor | a mask | `a is b` |
| `x == labels`, `labels` an object array | `TypeError` | `x == labels.astype(int)` |
| `series > x`, `series` a pandas Series | a tensor | `series > x.data` |
| `a in tensors`, `tensors.index(a)` | can raise `ValueError` | `any(t is a for t in tensors)` |

## Write your own layer

A layer subclasses `nn.Module`, stores `nn.Parameter` values and child modules as attributes and defines `forward` with `Tensor` operations. Most layers need no backward pass of their own. Assign each child module to an attribute so that `parameters()`, `state_dict()` and `eval()` reach it.

## Estimator wrappers

`nn.MLPClassifier` and `nn.MLPRegressor` give a multilayer perceptron the estimator API. They accept `adam`, `sgd` and `lbfgs` solvers, `early_stopping` and `warm_start`.

## Matryoshka embeddings

A Matryoshka encoder gives vectors that you can cut short. One encoder then serves a large index and a small one. `nn.MatryoshkaLoss` applies an embedding loss to the first `m` values for each size `m` in `dims`, and adds the results (Kusupati et al., 2022). `nn.MatryoshkaEncoder` returns the first `dim` values at inference, with the length 1.

```python
rng = np.random.RandomState(0)
hidden = rng.randn(32, 6)
a, p = hidden + 0.05 * rng.randn(32, 6), hidden + 0.05 * rng.randn(32, 6)
encoder = nn.Sequential(nn.Linear(6, 16, rng=rng), nn.Tanh(), nn.Linear(16, 8, rng=rng))
loss = nn.MatryoshkaLoss(nn.InfoNCELoss(0.2), dims=[2, 4, 8])
opt = nn.Adam(encoder.parameters(), lr=0.02)
for _ in range(150):
    opt.zero_grad()
    loss(encoder(Tensor(a)), encoder(Tensor(p))).backward()
    opt.step()
short = nn.MatryoshkaEncoder(encoder, dim=4)
vectors = short(a).data
print(vectors.shape)
print((vectors @ short(p).data.T).argmax(axis=1)[:6])
# (32, 4)
# [0 1 2 3 4 5]
```

Labels go in `target`, for example `loss(vectors, target=labels)` with `nn.SupConLoss`. The paper also trains one linear classifier for each size. These classes have no classifiers.

## Save and load

```python
import os
import tempfile

a = nn.Sequential(nn.Linear(2, 4, rng=np.random.RandomState(0)), nn.Tanh(), nn.Linear(4, 1, rng=np.random.RandomState(1)))
b = nn.Sequential(nn.Linear(2, 4, rng=np.random.RandomState(5)), nn.Tanh(), nn.Linear(4, 1, rng=np.random.RandomState(6)))
path = os.path.join(tempfile.mkdtemp(), "w.npz")
a.save(path)
b.load(path)
x = Tensor(np.ones((3, 2)))
print(np.abs(a(x).data - b(x).data).max())
print(sorted(a.state_dict()))
# 0.0
# ['layers.0.bias', 'layers.0.weight', 'layers.2.bias', 'layers.2.weight']
```

`Module.save` writes `state_dict()` to an npz file. `state_dict()` holds the parameters and the buffers, such as the running statistics of `BatchNorm1d`. `load_state_dict` keeps the current dtype of each parameter and buffer. A module finds its children in its attributes, and also inside a list, a tuple or a dict of an attribute. To save a fitted estimator, see [Save and load](13-save-load.md). To export a module for another runtime, see [Export to ONNX](10-export-onnx.md).

## Reference

| Area | Where to read |
| :--- | :--- |
| Autograd, forward and reverse mode, VJP | [Automatic differentiation](tutorials/autograd.md) |
| Layers, recurrent layers, attention, architectures, generative models | [Layers and architectures](tutorials/layers-and-architectures.md) |
| Losses, optimizers, schedulers | [Losses, optimizers and schedulers](tutorials/losses-and-optimizers.md) |
| Every class and its signature | [nupyml.nn](api/nn.md), [nupyml.autograd](api/autograd.md) |

---
[← Estimators](02-estimators.md) · [Home](index.md) · [Library map →](04-library-map.md)
