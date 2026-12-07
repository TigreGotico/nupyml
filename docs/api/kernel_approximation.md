# nupyml.kernel_approximation
<!-- agent-hint
covers: public classes and functions of nupyml.kernel_approximation, with signatures
source: nupyml/kernel_approximation/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AdditiveChi2Sampler` | class | `(sample_steps=2, sample_interval=None)` | Deterministic sampling of the additive chi-squared kernel map. |
| `Nystroem` | class | `(kernel='rbf', gamma=None, degree=3, coef0=1.0, n_components=100, random_state=None)` | Low-rank kernel approximation from a random subset of training points. |
| `RBFSampler` | class | `(gamma=1.0, n_components=100, random_state=None)` | Random Fourier features for the RBF kernel (Rahimi & Recht 2007). |
| `SkewedChi2Sampler` | class | `(skewedness=1.0, n_components=100, random_state=None)` | Random features for the skewed chi-squared kernel. |

---
[← nupyml.isotonic](isotonic.md) · [Home](../index.md) · [nupyml.linear_model →](linear_model.md)
