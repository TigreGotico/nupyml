# nupyml.manifold
<!-- agent-hint
covers: public classes and functions of nupyml.manifold, with signatures
source: nupyml/manifold/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

10 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `DiffusionMap` | class | `(n_components=2, t=1, epsilon=None, alpha=1.0)` | Embed with the eigenvectors of a random walk on the data (Coifman, 2006). |
| `Isomap` | class | `(n_components=2, n_neighbors=5)` | Base class for all estimators. |
| `LocallyLinearEmbedding` | class | `(n_components=2, n_neighbors=5, reg=0.001)` | Base class for all estimators. |
| `MDS` | class | `(n_components=2, metric='smacof', max_iter=300, tol=1e-06, random_state=None)` | Metric MDS via SMACOF (or classical if metric='classical'). |
| `PHATE` | class | `(n_components=2, t=5, knn=5)` | Diffuse, take the potential, then lay it out (Moon et al., 2019). |
| `SelfOrganizingMap` | class | `(grid_shape=(10, 10), n_epochs=100, learning_rate=0.5, sigma=None, random_state=None)` | A Kohonen map: neurons on a grid that learn to tile the data. |
| `SpectralEmbedding` | class | `(n_components=2, affinity='nearest_neighbors', gamma=None, n_neighbors=10, random_state=None)` | Laplacian eigenmaps: the bottom eigenvectors of the graph Laplacian. |
| `TSNE` | class | `(n_components=2, perplexity=30.0, learning_rate=200.0, max_iter=1000, early_exaggeration=12.0, random_state=None)` | Exact t-SNE with early exaggeration and momentum (O(n^2)). |
| `TSNEBarnesHut` | class | `(n_components=2, perplexity=30.0, learning_rate=200.0, max_iter=1000, early_exaggeration=12.0, angle=0.5, n_neighbors=None, random_state=None)` | t-SNE with a quadtree-approximated repulsion (O(n log n) per step). |
| `UMAP` | class | `(n_components=2, n_neighbors=15, min_dist=0.1, n_epochs=200, learning_rate=1.0, random_state=None)` | Uniform Manifold Approximation and Projection (a faithful, compact version). |

---
[← nupyml.linear_model](linear_model.md) · [Home](../index.md) · [nupyml.matrix →](matrix.md)
