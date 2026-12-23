# nupyml.gnn
<!-- agent-hint
covers: public classes and functions of nupyml.gnn, with signatures
source: nupyml/gnn/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

10 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `APPNP` | class | `(in_features, hidden, n_classes, k=10, alpha=0.1, rng=None)` | Predict from each node alone, then spread the predictions by PageRank. |
| `ChebConv` | class | `(in_features, out_features, order=3, lambda_max=None, rng=None)` | A spectral filter as a Chebyshev polynomial of the graph Laplacian. |
| `GAT` | class | `(in_features, hidden, n_classes, n_layers=2, rng=None)` | A stack of graph-attention layers. |
| `GATLayer` | class | `(in_features, out_features, rng=None)` | Graph attention: LEARN how much each neighbour matters. |
| `GCN` | class | `(in_features, hidden, n_classes, n_layers=2, rng=None)` | A stack of graph-convolution layers for node classification. |
| `GCNLayer` | class | `(in_features, out_features, rng=None)` | One graph-convolution layer: normalised neighbour-average, then a linear map. |
| `GraphSAGE` | class | `(in_features, hidden, n_classes, n_layers=2, n_sample=10, rng=None)` | A stack of GraphSAGE layers. |
| `GraphSAGELayer` | class | `(in_features, out_features, n_sample=10, rng=None)` | Aggregate SAMPLED neighbours, then concatenate with the node's own state. |
| `RGCNLayer` | class | `(in_features, out_features, n_relations, n_bases=None, rng=None)` | A graph convolution with one weight matrix for each type of edge. |
| `SGC` | class | `(in_features, out_features, k=2, rng=None)` | Simple graph convolution: ``S**k @ X @ W`` with no non-linearity between. |

---
[← nupyml.gaussian_process](gaussian_process.md) · [Home](../index.md) · [nupyml.graph →](graph.md)
