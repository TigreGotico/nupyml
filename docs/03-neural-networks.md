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

## Write your own layer

A layer subclasses `nn.Module`, stores `nn.Parameter` values and child modules as attributes and defines `forward` with `Tensor` operations. No layer writes its own backward pass. Assign each child module to an attribute so that `parameters()`, `state_dict()` and `eval()` reach it.

## Estimator wrappers

`nn.MLPClassifier` and `nn.MLPRegressor` give a multilayer perceptron the estimator API. They accept `adam`, `sgd` and `lbfgs` solvers, `early_stopping` and `warm_start`.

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
# ['0.bias', '0.weight', '2.bias', '2.weight']
```

`Module.save` writes `state_dict()` to an npz file. This works for modules that hold their children as attributes. Two limits apply.

- `BatchNorm1d` and `BatchNorm2d` do not save their running statistics. See [issue 6](https://github.com/TigreGotico/nupyml/issues/6).
- A module that keeps children in a plain list saves only part of its weights, and `eval()` does not reach those children. See [issue 7](https://github.com/TigreGotico/nupyml/issues/7).

## Reference

| Area | Where to read |
| :--- | :--- |
| Autograd, forward and reverse mode, VJP | [Automatic differentiation](tutorials/autograd.md) |
| Layers, recurrent layers, attention, architectures, generative models | [Layers and architectures](tutorials/layers-and-architectures.md) |
| Losses, optimizers, schedulers | [Losses, optimizers and schedulers](tutorials/losses-and-optimizers.md) |
| Every class and its signature | [nupyml.nn](api/nn.md), [nupyml.autograd](api/autograd.md) |

---
[← Estimators](02-estimators.md) · [Home](index.md) · [Library map →](04-library-map.md)
