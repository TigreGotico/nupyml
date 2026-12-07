# nupyml.hmm
<!-- agent-hint
covers: public classes and functions of nupyml.hmm, with signatures
source: nupyml/hmm/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

3 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `GaussianHMM` | class | `(n_components=1, max_iter=100, tol=0.0001, random_state=None)` | HMM with diagonal-covariance Gaussian emissions. X: (T, D). |
| `HiddenSemiMarkovModel` | class | `(n_states=2, max_duration=20, max_iter=20, tol=0.001, random_state=None)` | HMM with per-state explicit-duration distributions and Gaussian emissions. |
| `MultinomialHMM` | class | `(n_components=1, n_symbols=None, max_iter=100, tol=0.0001, random_state=None)` | HMM with categorical emissions. X: (T,) integer symbols. |

---
[← nupyml.graph](graph.md) · [Home](../index.md) · [nupyml.image →](image.md)
