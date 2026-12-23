# nupyml.autograd
<!-- agent-hint
covers: public classes and functions of nupyml.autograd, with signatures
source: nupyml/autograd/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

1 classes and 3 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `Tensor` | class | `(data, requires_grad=False, _prev=(), _op='', *, dtype=None)` | An ndarray that remembers how it was computed. |
| `gradcheck` | function | `(fn, inputs, eps=1e-06, rtol=0.0001, atol=1e-06, raise_on_fail=True)` | Check analytic gradients of ``fn(*inputs)`` against central differences. |
| `is_grad_enabled` | function | `()` |  |
| `no_grad` | function | `()` | Run a block without recording a graph. |

---
[← nupyml.anomaly](anomaly.md) · [Home](../index.md) · [nupyml.base →](base.md)
