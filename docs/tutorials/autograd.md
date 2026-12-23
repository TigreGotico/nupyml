# Automatic differentiation
<!-- agent-hint
covers: the autograd package: Tensor, the tape, reverse mode and gradcheck
source: nupyml/autograd/tensor.py, nupyml/autograd/gradcheck.py, nupyml/autograd/functional.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: layers-and-architectures.md
-->

`nupyml.autograd.Tensor` wraps a numpy array and records every operation on a tape. The call `backward()` walks that tape in reverse topological order and accumulates gradients.

## Example

```python
from nupyml.autograd import Tensor

x = Tensor([[1.0, 2.0]], requires_grad=True)
y = (x ** 2).sum()
y.backward()
print(x.grad)
# [[2. 4.]]
```

## What autodiff is

Autodiff is not symbolic differentiation. Nothing manipulates formulas. It is not numerical differentiation either. Nothing nudges the inputs, which would cost one forward pass for each parameter and lose precision to round-off.

Any program built from differentiable primitives is a composition of simple functions. The chain rule turns the derivative of a composition into a product of the local derivatives. When each primitive knows its own local derivative, the derivative of the whole program follows.

## Forward and reverse mode

The chain rule for `f(g(h(x)))` gives a product of Jacobians: `df/dx = J_f @ J_g @ J_h`. Matrix products are associative, so the order of multiplication is a choice, and the choice sets the cost.

- Forward mode propagates one input's influence forward. One pass gives the derivative of every output with respect to one input.
- Reverse mode propagates one output's sensitivity backward. One pass gives the derivative of one output with respect to every input.

Machine learning minimises one scalar loss over many parameters, so reverse mode wins. One backward pass gives every gradient. The price is memory. Reverse mode keeps intermediate values alive until the backward pass uses them.

## How the code does it

Every operation on a `Tensor` does two things.

1. It computes the output value at once. The graph is a side effect of running the code (define-by-run).
2. It records a closure that converts the gradient that flows into the output into gradients that flow out to each input.

The closure is a vector-Jacobian product (VJP). It never builds the Jacobian. For `y = x @ W` with a 1000 by 1000 `x` and a 1000 by 1000 `W`, `y` has a million outputs and `W` has a million inputs. The Jacobian of `y` with respect to `W` would hold a trillion entries, while the VJP is another matrix product.

`backward()` walks the recorded graph in reverse topological order and calls each closure. The order matters. See `Tensor.backward`.

## Gradient checking

`gradcheck(fn, inputs)` compares the analytic gradient of `fn` with central differences. It returns `True` when the two agree and raises an `AssertionError` otherwise. The check temporarily uses float64 data for each input, so finite differences keep their precision. It restores the original arrays and dtypes before it returns. The caller's tensors receive the analytic gradient with the input dtype. The test suite checks every operation in this package with it.

```python
import numpy as np
from nupyml.autograd import Tensor, gradcheck

w = Tensor(np.random.RandomState(0).normal(size=(3, 2)), requires_grad=True)
print(gradcheck(lambda a: (a @ a.T).sum(), [w]))
# True
```

## Functions

`nupyml.autograd.functional` holds convolution as a matrix product (im2col) and the numerically stable softmax and log-softmax. `normalize` gives each vector the length 1, and `pairwise_cosine` compares the rows of two matrices. Both have a finite gradient at a vector of zeros. The `no_grad` context stops recording, and `is_grad_enabled` reports the state.

The convolution copies each patch of the image only during a matrix product. The tape keeps a view of the padded image. `benchmarks/conv_windows.py` compares convolution, max pooling and embedding with the same functions made of index arrays and `np.add.at`, and writes `benchmarks/results/conv_windows.json`. Over three runs with numpy 2.6.0rc1 on one BLAS thread, a forward and backward pass of `conv2d` was 12 to 22 times faster in float32 and 6 to 10 times in float64. For 2048 tokens, `embedding` was 3 to 11 times faster in float32 and 2 to 8 times in float64. A lookup of a few tokens takes about 12 microseconds longer. `max_pool2d` was 1.0 to 1.2 times faster in both. The machine was shared with other jobs, so the numbers are ratios of CPU times.

---
[← Evaluation, metrics and tuning](evaluation-and-tuning.md) · [Home](../index.md) · [Layers and architectures →](layers-and-architectures.md)
