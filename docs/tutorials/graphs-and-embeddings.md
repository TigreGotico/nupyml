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
| Knowledge graphs | `TransE`, `DistMult`, `ComplEx`, `RotatE`, `RESCAL` |

`struc2vec` embeds structural roles. `metapath2vec` handles heterogeneous graphs.

## Knowledge graphs

A knowledge graph is a set of true `(head, relation, tail)` triples, given as integer ids. A model learns a score for each triple, and `evaluate` ranks all entities as the missing end of a test triple. The score function decides which rules a model can hold. `DistMult` cannot tell the direction of a relation, and `TransE` cannot hold a symmetric relation.

```python
from nupyml.embed import ComplEx

# relation 0: each entity is before the next one
triples = np.array([[i, 0, i + 1] for i in range(7)])
model = ComplEx(n_components=8, n_epochs=200, batch_size=8, random_state=0).fit(triples)
forward, backward = model.score_triples([[2, 0, 3], [3, 0, 2]])
print(bool(forward > backward))
# True
```

## Graph neural networks

`gnn` holds `GCN`, `GraphSAGE` and `GAT`, and four more graph convolutions. `SGC` propagates features with no non-linearity and then fits one linear map. `APPNP` predicts from each node and then spreads the predictions by PageRank. `ChebConv` is a polynomial filter of the graph Laplacian. `RGCNLayer` has one weight matrix for each type of edge.

---
[← Optimal transport and metric learning](optimal-transport.md) · [Home](../index.md) · [Survival, change points and copulas →](survival-changepoint-copula.md)
