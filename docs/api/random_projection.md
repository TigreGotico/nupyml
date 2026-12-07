# nupyml.random_projection
<!-- agent-hint
covers: public classes and functions of nupyml.random_projection, with signatures
source: nupyml/random_projection/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

2 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `GaussianRandomProjection` | class | `(n_components='auto', eps=0.1, random_state=None)` | Base class for all estimators. |
| `SparseRandomProjection` | class | `(n_components='auto', density='auto', eps=0.1, dense_output=True, random_state=None)` | Achlioptas/Li sparse projection: entries are 0 with probability 1-density. |
| `johnson_lindenstrauss_min_dim` | function | `(n_samples, eps=0.1)` | Minimum dimension preserving pairwise distances within (1 +/- eps). |

---
[← nupyml.preprocessing](preprocessing.md) · [Home](../index.md) · [nupyml.ranking →](ranking.md)
