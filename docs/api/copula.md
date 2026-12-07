# nupyml.copula
<!-- agent-hint
covers: public classes and functions of nupyml.copula, with signatures
source: nupyml/copula/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ClaytonCopula` | class | `()` | LOWER-tail dependence: variables crash together, boom independently. |
| `FrankCopula` | class | `()` | SYMMETRIC dependence with NO tail dependence. |
| `GaussianCopula` | class | `()` | Dependence from a correlation matrix -- but NO tail dependence. |
| `GumbelCopula` | class | `()` | UPPER-tail dependence: variables spike together, crash independently. |
| `StudentTCopula` | class | `(df=4)` | Like Gaussian, but with SYMMETRIC tail dependence via heavy t-tails. |

---
[← nupyml.cluster](cluster.md) · [Home](../index.md) · [nupyml.covariance →](covariance.md)
