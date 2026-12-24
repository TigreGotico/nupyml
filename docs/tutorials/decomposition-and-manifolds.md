# Decomposition, manifolds and covariance
<!-- agent-hint
covers: the decomposition, manifold, cross_decomposition and covariance packages
source: nupyml/decomposition/__init__.py, nupyml/manifold/, nupyml/cross_decomposition/, nupyml/covariance/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: data-preparation.md
-->

Every method in `decomposition` factors `X ~ W @ H`. Each row of `X` becomes a combination of a few shared components. The methods differ in what they demand of the factors.

## Example

```python
from nupyml.datasets import load_iris
from nupyml.decomposition import PCA

X, _ = load_iris(return_X_y=True)
pca = PCA(n_components=2).fit(X)
print(pca.explained_variance_ratio_.round(3))
print(pca.transform(X).shape)
# [0.925 0.053]
# (150, 2)
```

## What each method demands

| Method | Constraint | What you get |
| :--- | :--- | :--- |
| `PCA` | Orthogonal | Uncorrelated directions of maximum variance |
| `TruncatedSVD` | Orthogonal, no centring | The same, for sparse data |
| `NMF` | Non-negative | Parts, because nothing can cancel |
| `FastICA` | Statistically independent | Independent sources, not just uncorrelated ones |
| `SparsePCA` | Few non-zeros | Components that you can read |
| `DictionaryLearning` | Sparse codes, overcomplete | An overcomplete basis |

PCA components are uncorrelated. That constrains only second-order statistics. Independence is stronger. For two people who talk at the same time, PCA gives the two loudest orthogonal directions and ICA gives the two voices.

With signs allowed, one component can cancel another. Forbid negative values and the only way to build data is to add pieces. NMF on faces gives noses and eyebrows where PCA gives whole-face templates. The problem is then not convex, so the initialisation matters. `NMF(init="nndsvd")` starts from the SVD of the data, not from random numbers. Its start has exact zeros, and the updates keep them. The factors are sparser, and the error can stay above the error of a random start.

Kernel PCA is PCA in a feature space that is never built. PCA depends only on inner products, so replacing them with `k(x, x')` gives PCA in the kernel's space.

PCA has three routes to the same eigenvectors: `full`, `covariance_eigh` and `randomized`. The `covariance_eigh` route squares the condition number and so loses precision. The code in `nupyml/decomposition/__init__.py` explains the cost of each route.

## Classes

| Package | Classes |
| :--- | :--- |
| `decomposition` | `PCA`, `IncrementalPCA`, `ProbabilisticPCA`, `FactorAnalysis`, `TruncatedSVD`, `NMF`, `MiniBatchNMF`, `FastICA`, `KernelPCA`, `SparsePCA`, `DictionaryLearning`, `SparseCoder`, `LatentDirichletAllocation` |
| `manifold` | `TSNE` (exact), `TSNEBarnesHut`, `Isomap`, `MDS`, `LocallyLinearEmbedding`, `SpectralEmbedding`, `UMAP`, `SelfOrganizingMap`, `DiffusionMap`, `PHATE` |
| `cross_decomposition` | `PLSRegression`, `PLSCanonical`, `CCA` |
| `covariance` | `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS`, `GraphicalLasso`, `MinCovDet` |

`IncrementalPCA` has `partial_fit`.

A sparse solver and a randomized solver start from random vectors. `TruncatedSVD`, `PCA` and `PCAReconstructionDetector` take `random_state` for them: with an integer, two fits of the same data give equal results. `TruncatedSVD` has one limit, for a sparse matrix with a repeated singular value. `SpectralClustering` finds its eigenvectors with a dense solver, which has no random start. Its `random_state` seeds the k-means step.

`TSNE` and `TSNEBarnesHut` descend with momentum and one gain per coordinate. The default `learning_rate="auto"` is `max(n / early_exaggeration / 4, 50)`, as in scikit-learn. The embedding depends on the last bits of floating-point arithmetic. A different CPU can give different coordinates from the same `random_state`.

## Cross-decomposition

`PLSRegression` removes from `Y` what the `X` score explains. `PLSCanonical` deflates each block with its own score, so the two blocks have equal roles. Both keep the weights, loadings and scores of each block.

| Case | Result |
| :--- | :--- |
| `n_components` above `min(n_samples, n_features)`, or for `PLSCanonical` and `CCA` above the number of targets too | `ValueError` |
| No signal is left in `X` or in `Y`, or the residuals of the two blocks have no covariance | A warning. The other components are zero. |
| All targets are constant | A warning. `predict` gives the column means. |
| The power iteration reaches `max_iter` | A warning that names the component. `n_iter_` holds each count. |

The fit compares each column and each residual with about ten ulps of the stored values. This level does not grow with the number of rows.

A 1-D target is one column, so `PLSCanonical` and `CCA` accept one component for it.

---
[← Clustering and mixtures](clustering.md) · [Home](../index.md) · [Data preparation →](data-preparation.md)
