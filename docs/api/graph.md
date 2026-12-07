# nupyml.graph
<!-- agent-hint
covers: public classes and functions of nupyml.graph, with signatures
source: nupyml/graph/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

3 classes and 19 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `DeepWalk` | class | `(n_dim=64, walk_length=40, n_walks=10, window=5, n_epochs=5, random_state=None)` | Node embeddings from UNIFORM random walks + skip-gram. |
| `LINE` | class | `(n_components=16, n_epochs=50, lr=0.025, n_negative=5, random_state=None)` | Large-scale Information Network Embedding (Tang et al., 2015). |
| `Node2Vec` | class | `(n_dim=64, walk_length=40, n_walks=10, window=5, n_epochs=5, p=1.0, q=1.0, random_state=None)` | DeepWalk with BIASED walks -- tune local vs global exploration. |
| `adamic_adar_index` | function | `(A)` | Common neighbours weighted by 1/log(degree): RARE shared friends count more. |
| `centrality` | function | `(A, kind='degree')` | Classical node centrality -- four different meanings of "central". |
| `common_neighbors` | function | `(A)` | Score a missing edge (i,j) by how many neighbours i and j share. |
| `degree_assortativity` | function | `(A)` | Pearson correlation of the degrees at the two ends of an edge. |
| `girvan_newman` | function | `(A, n_communities=2)` | Divisive community detection: repeatedly cut the most 'between' edge. |
| `hits` | function | `(A, max_iter=200, tol=1e-09)` | HITS: split importance into HUBS and AUTHORITIES. |
| `jaccard_coefficient` | function | `(A)` | Common neighbours NORMALISED by the size of the combined neighbourhood. |
| `katz_index` | function | `(A, beta=0.01)` | Sum over ALL paths between i and j, damped by length: (I - beta A)^-1 - I. |
| `label_propagation` | function | `(A, max_iter=100, random_state=None)` | Let each node take the majority label of its neighbours, until stable. |
| `louvain` | function | `(A, max_iter=100, random_state=None)` | Greedy modularity maximisation -- the standard community detector. |
| `max_flow` | function | `(capacity, source, sink)` | Edmonds-Karp: maximum flow from source to sink (BFS-augmenting-paths). |
| `min_cut` | function | `(capacity, source, sink)` | The minimum s-t cut: (cut_value, source_side_nodes). Reachable-in-residual |
| `modularity` | function | `(A, labels)` | How much better-than-random the given partition is. |
| `pagerank` | function | `(A, damping=0.85, max_iter=200, tol=1e-09)` | PageRank: a node is important if IMPORTANT nodes link to it. |
| `preferential_attachment` | function | `(A)` | Score (i,j) by ``deg(i) * deg(j)`` -- the rich get richer. |
| `random_walk_kernel` | function | `(A1, A2, decay=0.1, max_len=10)` | Count common walks in the two graphs via their DIRECT (tensor) product. |
| `resource_allocation_index` | function | `(A)` | Adamic-Adar's sibling with a 1/degree weight (a heavier penalty on hubs). |
| `shortest_path_kernel` | function | `(A1, A2)` | Compare two graphs by their distributions of shortest-path LENGTHS. |
| `weisfeiler_lehman_kernel` | function | `(graphs, node_labels=None, n_iter=3)` | The Weisfeiler-Lehman subtree kernel: count shared neighbourhood patterns. |

---
[← nupyml.gnn](gnn.md) · [Home](../index.md) · [nupyml.hmm →](hmm.md)
