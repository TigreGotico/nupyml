# nupyml.gnn
<!-- agent-hint
covers: public classes and functions of nupyml.gnn, with signatures
source: nupyml/gnn/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

3 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `GAT` | class | `(in_features, hidden, n_classes, n_layers=2, rng=None)` | A stack of graph-attention layers. |
| `GCN` | class | `(in_features, hidden, n_classes, n_layers=2, rng=None)` | A stack of graph-convolution layers for node classification. |
| `GraphSAGE` | class | `(in_features, hidden, n_classes, n_layers=2, n_sample=10, rng=None)` | A stack of GraphSAGE layers. |

---
[← nupyml.gaussian_process](gaussian_process.md) · [Home](../index.md) · [nupyml.graph →](graph.md)
