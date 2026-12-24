# nupyml.cluster
<!-- agent-hint
covers: public classes and functions of nupyml.cluster, with signatures
source: nupyml/cluster/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AffinityPropagation` | class | `(damping=0.5, max_iter=200, convergence_iter=15, preference=None)` | Message passing between points to pick exemplars. |
| `AgglomerativeClustering` | class | `(n_clusters=2, linkage='ward')` | Bottom-up hierarchical clustering: start with n clusters, merge to k. |
| `Birch` | class | `(threshold=0.5, branching_factor=50, n_clusters=3)` | Balanced iterative reducing and clustering using hierarchies. |
| `BisectingKMeans` | class | `(n_clusters=8, random_state=None, n_init=3)` | Build clusters top-down: repeatedly SPLIT the worst cluster in two. |
| `ConsensusClustering` | class | `(n_clusters=3, base_estimator=None, n_runs=25, sample_fraction=0.8, random_state=None)` | Combine many clusterings into one stable partition (Monti et al., 2003). |
| `DBSCAN` | class | `(eps=0.5, min_samples=5)` | Density-Based Spatial Clustering of Applications with Noise. |
| `DPMeans` | class | `(lam=1.0, max_iter=100, tol=0.0001, random_state=None)` | k-means that INVENTS clusters as it needs them (Kulis & Jordan, 2012). |
| `DensityPeakClustering` | class | `(n_clusters=3, percent=2.0)` | Density-peak clustering (Rodriguez & Laio, 2014). |
| `FeatureAgglomeration` | class | `(n_clusters=2, linkage='ward')` | Hierarchical clustering applied to the FEATURES, not the samples. |
| `FuzzyCMeans` | class | `(n_clusters=8, m=2.0, max_iter=150, tol=0.0001, random_state=None)` | Soft clustering: each point belongs to every cluster, by degree. |
| `HDBSCAN` | class | `(min_cluster_size=5, min_samples=None)` | Density clusters of different densities, chosen by their stability. |
| `KMeans` | class | `(n_clusters=8, init='k-means++', n_init=10, max_iter=300, tol=0.0001, random_state=None)` | Partition points into k clusters by minimising within-cluster variance. |
| `KMedoids` | class | `(n_clusters=8, metric='euclidean', max_iter=300, random_state=None, method='pam')` | Like k-means, but each centre is an ACTUAL data point (a medoid). |
| `KModes` | class | `(n_clusters=8, max_iter=100, random_state=None)` | K-means for CATEGORICAL data: modes, not means, and matching, not distance. |
| `MeanShift` | class | `(bandwidth=None, max_iter=300, tol=0.001)` | Move every point uphill to a mode of the density; modes become clusters. |
| `MiniBatchKMeans` | class | `(n_clusters=8, batch_size=256, max_iter=100, random_state=None)` | KMeans on random mini-batches: much faster, slightly worse. |
| `OPTICS` | class | `(min_samples=5, max_eps=inf, xi=0.05, cluster_method='xi', eps=None, min_cluster_size=None, predecessor_correction=True)` | Order the points by reachability, and cut clusters out of that plot. |
| `PossibilisticCMeans` | class | `(n_clusters=3, m=2.0, max_iter=100, tol=0.0001, random_state=None)` | Memberships that DON'T sum to one, so noise can belong to nothing |
| `SparseSubspaceClustering` | class | `(n_clusters=2, n_nonzero=5, random_state=None)` | Group points that share a low-dimensional SUBSPACE (Elhamifar & Vidal, 2013). |
| `SpectralClustering` | class | `(n_clusters=8, affinity='rbf', gamma=1.0, n_neighbors=10, random_state=None)` | Cluster a graph, not a cloud: connectivity instead of compactness. |
| `SpectralCoclustering` | class | `(n_clusters=3, random_state=None)` | Cluster rows and columns of a matrix JOINTLY (Dhillon, 2001). |

---
[← nupyml.changepoint](changepoint.md) · [Home](../index.md) · [nupyml.copula →](copula.md)
