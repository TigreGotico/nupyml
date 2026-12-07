# nupyml.meta
<!-- agent-hint
covers: public classes and functions of nupyml.meta, with signatures
source: nupyml/meta/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `MAML` | class | `(hidden=40, in_dim=1, inner_lr=0.02, inner_steps=5, meta_lr=0.1, random_state=None)` | First-order MAML: optimise the init for post-adaptation loss (Finn, 2017). |
| `MatchingNetwork` | class | `(hidden=32, embed_dim=16, n_way=3, k_shot=5, n_query=5, episodes=300, lr=0.01, random_state=None)` | Classify a query by ATTENTION over the whole support set (Vinyals, 2016). |
| `PrototypicalNetwork` | class | `(hidden=32, embed_dim=16, n_way=3, k_shot=5, n_query=5, episodes=300, lr=0.01, random_state=None)` | Classify a query by its nearest class PROTOTYPE (Snell et al., 2017). |
| `Reptile` | class | `(hidden=40, in_dim=1, inner_lr=0.02, inner_steps=5, meta_lr=0.1, random_state=None)` | Move the initialisation toward each task's fine-tuned weights (Nichol, 2018). |
| `extract_meta_features` | function | `(X, y=None)` | Return a dict of dataset meta-features (simple, statistical, landmarking). |

---
[← nupyml.matrix](matrix.md) · [Home](../index.md) · [nupyml.metric_learning →](metric_learning.md)
