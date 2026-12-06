# Unsupervised & Decomposition

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.cluster` — tested in `test/test_cluster_extra.py`

- `KMeans` — Partition points into k clusters by minimising within-cluster variance.
- `MiniBatchKMeans` — KMeans on random mini-batches: much faster, slightly worse.
- `DBSCAN` — Density-Based Spatial Clustering of Applications with Noise.
- `AgglomerativeClustering` — Bottom-up hierarchical clustering: start with n clusters, merge to k.
- `MeanShift` — Move every point uphill to a mode of the density; modes become clusters.
- `SpectralClustering` — Cluster a graph, not a cloud: connectivity instead of compactness.
- `Birch` — Balanced iterative reducing and clustering using hierarchies.
- `OPTICS` — Ordering points to identify the clustering structure.
- `AffinityPropagation` — Message passing between points to pick exemplars.
- `HDBSCAN` — Hierarchical DBSCAN over the mutual-reachability minimum spanning tree.
- `KMedoids` — Like k-means, but each centre is an ACTUAL data point (a medoid).
- `KModes` — K-means for CATEGORICAL data: modes, not means, and matching, not distance.
- `FuzzyCMeans` — Soft clustering: each point belongs to every cluster, by degree.
- `BisectingKMeans` — Build clusters top-down: repeatedly SPLIT the worst cluster in two.
- `FeatureAgglomeration` — Hierarchical clustering applied to the FEATURES, not the samples.
- `SpectralCoclustering` — Cluster rows and columns of a matrix JOINTLY (Dhillon, 2001).
- `DensityPeakClustering` — Density-peak clustering (Rodriguez & Laio, 2014).
- `ConsensusClustering` — Combine many clusterings into one stable partition (Monti et al., 2003).
- `DPMeans` — k-means that INVENTS clusters as it needs them (Kulis & Jordan, 2012).
- `PossibilisticCMeans` — Memberships that DON'T sum to one, so noise can belong to nothing
- `SparseSubspaceClustering` — Group points that share a low-dimensional SUBSPACE (Elhamifar & Vidal, 2013).
- `fit` — see `cluster.fit` docstring for parameters and behaviour.
- `predict` — see `cluster.predict` docstring for parameters and behaviour.
- `transform` — see `cluster.transform` docstring for parameters and behaviour.
- `partial_fit` — Update centers from one mini-batch of data.

## `nupyml.decomposition` — tested in `test/test_decomp_kernels.py`

- `PCA` — Principal component analysis.
- `TruncatedSVD` — see `decomposition.TruncatedSVD` docstring for parameters and behaviour.
- `NMF` — Non-negative matrix factorization via multiplicative updates.
- `FastICA` — FastICA with the logcosh contrast and symmetric decorrelation.
- `KernelPCA` — see `decomposition.KernelPCA` docstring for parameters and behaviour.
- `ProbabilisticPCA` — PCA as a probability MODEL, with a noise variance (Tipping & Bishop, 1999).
- `FactorAnalysis` — Latent factors plus PER-FEATURE noise -- PCA's probabilistic cousin.
- `IncrementalPCA` — PCA for data that will not fit in memory -- fit in batches.
- `SparsePCA` — PCA with an L1 penalty on the components (alternating minimization).
- `DictionaryLearning` — Learn an overcomplete dictionary with sparse codes (alternating).
- `SparseCoder` — Sparse codes against a fixed, user-supplied dictionary.
- `MiniBatchNMF` — NMF fit on mini-batches with running sufficient statistics.
- `LatentDirichletAllocation` — Variational Bayes LDA (Hoffman et al. 2010), batch updates.
- `fit` — see `decomposition.fit` docstring for parameters and behaviour.
- `transform` — see `decomposition.transform` docstring for parameters and behaviour.
- `inverse_transform` — see `decomposition.inverse_transform` docstring for parameters and behaviour.
- `fit_transform` — see `decomposition.fit_transform` docstring for parameters and behaviour.
- `sym_decorrelate` — see `decomposition.sym_decorrelate` docstring for parameters and behaviour.

## `nupyml.manifold` — tested in `test/test_manifold_cluster3.py`

- `TSNE` — Exact t-SNE with early exaggeration and momentum (O(n^2)).
- `Isomap` — see `manifold.Isomap` docstring for parameters and behaviour.
- `MDS` — Metric MDS via SMACOF (or classical if metric='classical').
- `LocallyLinearEmbedding` — see `manifold.LocallyLinearEmbedding` docstring for parameters and behaviour.
- `SpectralEmbedding` — Laplacian eigenmaps: the bottom eigenvectors of the graph Laplacian.
- `TSNEBarnesHut` — t-SNE with a quadtree-approximated repulsion (O(n log n) per step).
- `UMAP` — Uniform Manifold Approximation and Projection (a faithful, compact version).
- `SelfOrganizingMap` — A Kohonen map: neurons on a grid that learn to tile the data.
- `DiffusionMap` — Embed with the eigenvectors of a random walk on the data (Coifman, 2006).
- `PHATE` — Diffuse, take the potential, then lay it out (Moon et al., 2019).
- `fit_transform` — see `manifold.fit_transform` docstring for parameters and behaviour.
- `fit` — see `manifold.fit` docstring for parameters and behaviour.
- `transform` — see `manifold.transform` docstring for parameters and behaviour.

## `nupyml.matrix` — tested in `test/test_matrix.py`

- `singular_value_threshold` — Proximal operator of the NUCLEAR norm: soft-threshold the singular values.
- `RobustPCA` — Split a matrix into LOW-RANK + SPARSE parts (Candès et al., 2011).
- `SoftImpute` — Matrix completion by iterative soft-thresholded SVD (Mazumder et al., 2010).

## `nupyml.tensor` — tested in `test/test_tensor.py`

- `unfold` — Matricise a tensor along ``mode`` (mode-n unfolding).
- `fold` — Inverse of :func:`unfold`.
- `mode_dot` — n-mode product: multiply ``tensor`` by ``matrix`` along ``mode``.
- `khatri_rao` — Column-wise Kronecker product of a list of matrices (shared #columns).
- `cp_decomposition` — CP / PARAFAC: a tensor as a sum of ``rank`` rank-1 tensors, via ALS.
- `cp_to_tensor` — Reconstruct a tensor from its CP factor matrices.
- `tucker_decomposition` — Tucker / HOSVD: a CORE tensor times a factor matrix per mode.
- `tucker_to_tensor` — see `tensor.tucker_to_tensor` docstring for parameters and behaviour.
- `tensor_train` — TT-SVD: factor a tensor into a CHAIN of 3-way cores (Oseledets, 2011).
- `tt_to_tensor` — see `tensor.tt_to_tensor` docstring for parameters and behaviour.
- `non_negative_cp` — Non-negative CP: CP with all factors >= 0, by MULTIPLICATIVE updates.

_Total public names on this page: 70._
