# nupyml.gaussian_process
<!-- agent-hint
covers: public classes and functions of nupyml.gaussian_process, with signatures
source: nupyml/gaussian_process/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

17 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ConstantKernel` | class | `(constant_value=1.0)` | Base class: kernels compose with + and *, and scale with a float. |
| `ConstantTimes` | function | `(kernel, scale=1.0)` | Backwards-compatible helper: scale**2 * kernel. |
| `DeepKernelGP` | class | `(hidden=(32, 16), feature_dim=8, alpha=0.0001, epochs=200, lr=0.01, random_state=None)` | A GP on features learned by a NEURAL NET (deep kernel learning, Wilson 2016). |
| `DotProduct` | class | `(sigma_0=1.0)` | Linear (non-stationary) kernel. |
| `ExpSineSquared` | class | `(length_scale=1.0, periodicity=1.0)` | Periodic kernel. |
| `GaussianProcessClassifier` | class | `(kernel=None, max_iter=100)` | Binary GP classification via Laplace approximation (RBF kernel). |
| `GaussianProcessRegressor` | class | `(kernel=None, alpha=1e-10, optimize=True, n_restarts=0, random_state=None)` | Base class for all estimators. |
| `Kernel` | class | `()` | Base class: kernels compose with + and *, and scale with a float. |
| `Matern` | class | `(length_scale=1.0, nu=1.5)` | Base class: kernels compose with + and *, and scale with a float. |
| `MultiOutputGaussianProcessRegressor` | class | `(kernel=None, alpha=1e-06, random_state=None)` | A GP for VECTOR targets: one GP per output, sharing the kernel. |
| `Product` | class | `(k1, k2)` | Base class: kernels compose with + and *, and scale with a float. |
| `RBF` | class | `(length_scale=1.0)` | Squared exponential. A vector length_scale gives per-dimension ARD. |
| `RationalQuadratic` | class | `(length_scale=1.0, alpha=1.0)` | Scale mixture of RBFs; alpha -> inf recovers the RBF. |
| `SparseGaussianProcessRegressor` | class | `(kernel=None, n_inducing=50, alpha=1e-06, random_state=None)` | Sparse GP via INDUCING POINTS (Subset-of-Regressors approximation). |
| `SpectralMixtureKernel` | class | `(weights=None, means=None, variances=None, n_components=3)` | A kernel learned in the FREQUENCY domain (Wilson & Adams, 2013). |
| `StudentTProcess` | class | `(kernel=None, alpha=1e-06, nu=5.0)` | A heavy-tailed alternative to the Gaussian process (Shah et al., 2014). |
| `Sum` | class | `(k1, k2)` | Base class: kernels compose with + and *, and scale with a float. |
| `WhiteKernel` | class | `(noise_level=1.0)` | Independent noise: only contributes on the diagonal of K(X, X). |

---
[← nupyml.feature_selection](feature_selection.md) · [Home](../index.md) · [nupyml.gnn →](gnn.md)
