# nupyml.isotonic
<!-- agent-hint
covers: public classes and functions of nupyml.isotonic, with signatures
source: nupyml/isotonic/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

1 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `IsotonicRegression` | class | `(y_min=None, y_max=None, increasing=True, out_of_bounds='clip')` | Base class for all estimators. |
| `isotonic_regression` | function | `(y, sample_weight=None, increasing=True)` | Pool-adjacent-violators: the L2-closest monotone fit to ``y``. |

---
[← nupyml.inference](inference.md) · [Home](../index.md) · [nupyml.kernel_approximation →](kernel_approximation.md)
