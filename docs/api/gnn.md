# nupyml.gnn
<!-- agent-hint
covers: public classes and functions of nupyml.gnn, with signatures
source: nupyml/gnn/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `GAT` | class | `(in_features, hidden, n_classes, n_layers=2, rng=None)` | A stack of graph-attention layers. |
| `GATLayer` | class | `(in_features, out_features, rng=None)` | Graph attention: LEARN how much each neighbour matters. |
| `GCN` | class | `(in_features, hidden, n_classes, n_layers=2, rng=None)` | A stack of graph-convolution layers for node classification. |
| `GCNLayer` | class | `(in_features, out_features, rng=None)` | One graph-convolution layer: normalised neighbour-average, then a linear map. |
| `GraphSAGE` | class | `(in_features, hidden, n_classes, n_layers=2, n_sample=10, rng=None)` | A stack of GraphSAGE layers. |
| `GraphSAGELayer` | class | `(in_features, out_features, n_sample=10, rng=None)` | Aggregate SAMPLED neighbours, then concatenate with the node's own state. |

---
[← nupyml.gaussian_process](gaussian_process.md) · [Home](../index.md) · [nupyml.graph →](graph.md)
