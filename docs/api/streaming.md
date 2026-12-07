# nupyml.streaming
<!-- agent-hint
covers: public classes and functions of nupyml.streaming, with signatures
source: nupyml/streaming/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `FTRLProximal` | class | `(alpha=0.1, beta=1.0, l1=1.0, l2=1.0)` | Follow-The-Regularized-Leader: sparse online logistic regression. |
| `Hedge` | class | `(n_experts, learning_rate=0.5)` | Combine expert predictions online, with a regret guarantee. |
| `HoeffdingTree` | class | `(n_classes=2, delta=1e-06, tie_threshold=0.05, grace_period=50, n_bins=10, feature_ranges=None)` | A streaming decision tree (a.k.a. VFDT -- Very Fast Decision Tree). |
| `OnlineCovariance` | class | `(n_features)` | Mean and covariance in ONE PASS, numerically stably (Welford, 1962). |
| `OnlineGradientDescent` | class | `(learning_rate=0.1, l2=0.0)` | Plain SGD as a streaming baseline, with a decaying step size. |
| `OnlineQuantile` | class | `(q=0.5)` | Estimate a quantile from a stream in O(1) memory (the P^2 algorithm). |

---
[← nupyml.stats](stats.md) · [Home](../index.md) · [nupyml.survival →](survival.md)
