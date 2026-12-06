# Graph Learning

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.graph` — tested in `test/test_graph.py`

- `pagerank` — PageRank: a node is important if IMPORTANT nodes link to it.
- `hits` — HITS: split importance into HUBS and AUTHORITIES.
- `centrality` — Classical node centrality -- four different meanings of "central".
- `louvain` — Greedy modularity maximisation -- the standard community detector.
- `label_propagation` — Let each node take the majority label of its neighbours, until stable.
- `modularity` — How much better-than-random the given partition is.
- `DeepWalk` — Node embeddings from UNIFORM random walks + skip-gram.
- `Node2Vec` — DeepWalk with BIASED walks -- tune local vs global exploration.
- `weisfeiler_lehman_kernel` — The Weisfeiler-Lehman subtree kernel: count shared neighbourhood patterns.
- `common_neighbors` — Score a missing edge (i,j) by how many neighbours i and j share.
- `jaccard_coefficient` — Common neighbours NORMALISED by the size of the combined neighbourhood.
- `adamic_adar_index` — Common neighbours weighted by 1/log(degree): RARE shared friends count more.
- `resource_allocation_index` — Adamic-Adar's sibling with a 1/degree weight (a heavier penalty on hubs).
- `preferential_attachment` — Score (i,j) by ``deg(i) * deg(j)`` -- the rich get richer.
- `katz_index` — Sum over ALL paths between i and j, damped by length: (I - beta A)^-1 - I.
- `degree_assortativity` — Pearson correlation of the degrees at the two ends of an edge.
- `girvan_newman` — Divisive community detection: repeatedly cut the most 'between' edge.
- `max_flow` — Edmonds-Karp: maximum flow from source to sink (BFS-augmenting-paths).
- `min_cut` — The minimum s-t cut: (cut_value, source_side_nodes). Reachable-in-residual
- `shortest_path_kernel` — Compare two graphs by their distributions of shortest-path LENGTHS.
- `random_walk_kernel` — Count common walks in the two graphs via their DIRECT (tensor) product.
- `LINE` — Large-scale Information Network Embedding (Tang et al., 2015).

## `nupyml.gnn` — tested in `test/test_graph_advanced.py`

- `GCN` — A stack of graph-convolution layers for node classification.
- `GraphSAGE` — A stack of GraphSAGE layers.
- `GAT` — A stack of graph-attention layers.

## `nupyml.recommend` — tested in `test/test_recommend_neural.py`

- `MatrixFactorization` — Explicit-rating factorization by SGD: rating ~ user_vec . item_vec.
- `ALS` — Alternating least squares: factorization by exact half-steps.
- `BPR` — Bayesian Personalized Ranking: factorization for IMPLICIT feedback.
- `FactorizationMachine` — Factorization generalised to ARBITRARY features, with all pairwise terms.
- `SVDpp` — SVD++: factorization that also uses WHICH items a user rated, not just how.
- `UserBasedCF` — Predict a rating from what SIMILAR USERS thought of the item.
- `ItemBasedCF` — Predict from how the user rated SIMILAR ITEMS. The Amazon classic.
- `SLIM` — Sparse LInear Method: LEARN the item-item weights instead of fixing them.
- `SlopeOne` — Slope One: predict from the average PAIRWISE rating DIFFERENCE (Lemire, 2005).
- `CoClusteringCF` — Collaborative filtering via simultaneous user AND item clustering
- `GRU4Rec` — Predict the next item in a session with a GRU (Hidasi et al., 2016).
- `NeuralCF` — Neural Collaborative Filtering (He et al., 2017).
- `DeepFM` — DeepFM: a factorization machine AND a deep net, sharing embeddings

_Total public names on this page: 38._
