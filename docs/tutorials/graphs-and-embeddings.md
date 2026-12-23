# Graphs and embeddings
<!-- agent-hint
covers: the graph, gnn and embed packages
source: nupyml/graph/, nupyml/gnn/, nupyml/embed/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: survival-changepoint-copula.md
-->

`graph` holds algorithms that learn from connectivity. `embed` holds word, graph and retrieval embeddings. `gnn` holds learned graph representations.

## Example

```python
import numpy as np
from nupyml.graph import pagerank

A = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]], dtype=float)
print(np.round(pagerank(A), 3))
# [0.388 0.215 0.397]
```

## Graph algorithms

- Ranking and centrality: `pagerank`, `hits`, `centrality` (degree, closeness, betweenness and eigenvector).
- Communities: `louvain`, `label_propagation`, `girvan_newman`, `modularity`. `louvain` and `modularity` read a self loop of weight `w` as `2 w` on the diagonal.
- Link prediction: `common_neighbors`, `jaccard_coefficient`, `adamic_adar_index`, `resource_allocation_index`, `preferential_attachment`, `katz_index`.
- Flow and structure: `max_flow`, `min_cut`, `degree_assortativity`.
- Graph kernels: `weisfeiler_lehman_kernel`, `random_walk_kernel`, `shortest_path_kernel`.
- Walk embeddings: `DeepWalk`, `Node2Vec`, `LINE`, which turn random walks into word2vec.

## Embeddings

| Group | Names |
| :--- | :--- |
| Words and items | `Word2Vec`, `GloVe`, `FastText`, `StarSpace`, `Item2Vec`, `ppmi_svd`, `Sent2Vec`, `SphericalTextEmbedding` |
| Tokenisers | `BPETokenizer`, `WordPieceTokenizer` |
| Hyperbolic | `PoincareEmbedding`, `LorentzEmbedding` |
| Graph nodes | `struc2vec`, `metapath2vec`, `GraphWave`, `NetMF`, `GraRep`, `HOPE`, `PersonalizedPageRankEmbedding`, `SDNE` |
| Retrieval | `LSHIndex`, `HNSW`, `IVFPQIndex`, `feature_hashing`, `HashEmbedding` |
| Categorical | `CategoricalVectorizer`, `LabelGuidedEmbeddings`, `EntityEmbeddingEncoder` |

`struc2vec` embeds structural roles. `metapath2vec` handles heterogeneous graphs. `gnn` holds `GCN`, `GraphSAGE` and `GAT`.

---
[← Optimal transport and metric learning](optimal-transport.md) · [Home](../index.md) · [Survival, change points and copulas →](survival-changepoint-copula.md)
