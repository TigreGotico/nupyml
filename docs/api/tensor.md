# nupyml.tensor
<!-- agent-hint
covers: public classes and functions of nupyml.tensor, with signatures
source: nupyml/tensor/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 11 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `cp_decomposition` | function | `(tensor, rank, n_iter=100, tol=1e-08, random_state=None)` | CP / PARAFAC: a tensor as a sum of ``rank`` rank-1 tensors, via ALS. |
| `cp_to_tensor` | function | `(factors)` | Reconstruct a tensor from its CP factor matrices. |
| `fold` | function | `(matrix, mode, shape)` | Inverse of :func:`unfold`. |
| `khatri_rao` | function | `(matrices)` | Column-wise Kronecker product of a list of matrices (shared #columns). |
| `mode_dot` | function | `(tensor, matrix, mode)` | n-mode product: multiply ``tensor`` by ``matrix`` along ``mode``. |
| `non_negative_cp` | function | `(tensor, rank, n_iter=200, random_state=None)` | Non-negative CP: CP with all factors >= 0, by MULTIPLICATIVE updates. |
| `tensor_train` | function | `(tensor, max_rank)` | TT-SVD: factor a tensor into a CHAIN of 3-way cores (Oseledets, 2011). |
| `tt_to_tensor` | function | `(cores)` |  |
| `tucker_decomposition` | function | `(tensor, ranks)` | Tucker / HOSVD: a CORE tensor times a factor matrix per mode. |
| `tucker_to_tensor` | function | `(core, factors)` |  |
| `unfold` | function | `(tensor, mode)` | Matricise a tensor along ``mode`` (mode-n unfolding). |

---
[← nupyml.svm](svm.md) · [Home](../index.md) · [nupyml.text →](text.md)
