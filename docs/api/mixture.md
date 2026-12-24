# nupyml.mixture
<!-- agent-hint
covers: public classes and functions of nupyml.mixture, with signatures
source: nupyml/mixture/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BayesianGaussianMixture` | class | `(n_components=1, covariance_type='full', max_iter=100, tol=0.001, reg_covar=1e-06, weight_concentration_prior_type='dirichlet_process', weight_concentration_prior=None, random_state=None)` | Full-covariance VB-GMM. Unneeded components have their weight driven |
| `GaussianMixture` | class | `(n_components=1, covariance_type='full', max_iter=100, tol=0.001, n_init=1, reg_covar=1e-06, random_state=None)` | A mixture of Gaussians, fitted by EM from a k-means start. |

---
[← nupyml.metrics](metrics.md) · [Home](../index.md) · [nupyml.model_selection →](model_selection.md)
