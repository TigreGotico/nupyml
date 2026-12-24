# Clustering and mixtures
<!-- agent-hint
covers: the cluster and mixture packages: what each algorithm assumes, and how a Gaussian mixture is fitted by EM
source: nupyml/cluster/__init__.py, nupyml/mixture/__init__.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: decomposition-and-manifolds.md
-->

Clustering finds structure without labels. No ground truth exists, so each algorithm assumes its own notion of similarity. A wrong choice does not raise an error. It gives a confident wrong answer.

## Example

```python
from nupyml.cluster import DBSCAN, KMeans
from nupyml.datasets import make_moons
from nupyml.metrics import adjusted_rand_score

X, y = make_moons(n_samples=300, noise=0.05, random_state=0)
print("KMeans", round(adjusted_rand_score(y, KMeans(n_clusters=2, random_state=0).fit_predict(X)), 3))
print("DBSCAN", round(adjusted_rand_score(y, DBSCAN(eps=0.2, min_samples=5).fit_predict(X)), 3))
# KMeans 0.234
# DBSCAN 1.0
```

## What each algorithm assumes

| Assumption | Algorithms |
| :--- | :--- |
| Clusters are round and of similar size | `KMeans`, `MiniBatchKMeans` |
| Clusters are dense regions of any shape | `DBSCAN`, `OPTICS`, `HDBSCAN` |
| Clusters form a hierarchy | `AgglomerativeClustering`, `Birch` |
| Clusters are modes of a density | `MeanShift` |
| Clusters are connected in a graph, not compact in space | `SpectralClustering` |
| Every point is an exemplar candidate | `AffinityPropagation` |

`KMeans` cuts a pair of concentric rings into two half-moons, because its assumption is false there. `SpectralClustering` solves that case by clustering connectivity instead of position.

`HDBSCAN` finds clusters of different densities, which one `eps` of `DBSCAN` cannot. It builds the tree of all distances, drops each split that has fewer than two parts of `min_cluster_size` points, and picks the clusters with the largest stability. Set `min_cluster_size` to the smallest group that is of interest. `labels_` has -1 for noise, and `probabilities_` gives the membership strength of each point. The root of the tree is not a candidate, so data with one group and no real split is all noise.

Two or more links of one distance are one split in this library, so the order of the rows does not change the groups. scikit-learn splits them one by one. A point at such a tie can be noise in one library and a member in the other. Data with integer or rounded values has many ties, and there the two libraries can find a different number of clusters.

`Birch` is for many rows. It reads each row once and keeps a tree of summaries: the number of rows, their mean and their spread. `threshold` is the largest radius of a summary, and `n_clusters` groups the means of the summaries. A small `threshold` gives many summaries, and prediction then takes the distance to each of them. `partial_fit` adds rows to the same tree. The tree depends on the order of the rows.

The other axis is whether you must know the number of clusters. `KMeans` needs k. `DBSCAN` and `MeanShift` find it, but they need a scale (`eps`, `bandwidth`). `HDBSCAN` finds it from a smallest cluster size. The question changes form. It does not go away.

## More clustering classes

`KMedoids`, `KModes`, `FuzzyCMeans`, `BisectingKMeans`, `SpectralCoclustering`, `DensityPeakClustering`, `ConsensusClustering`, `FeatureAgglomeration`, `DPMeans` (nonparametric k), `PossibilisticCMeans` (memberships need not sum to 1) and `SparseSubspaceClustering` (points that share a subspace). `KMedoids` searches with PAM (BUILD and SWAP); `method="alternate"` is faster and gives worse clusters. `KMeans` takes `sample_weight`. `MiniBatchKMeans` has `partial_fit`.

The k-means code in `nupyml/cluster/__init__.py` is worth reading. The M-step is a scatter-add instead of a per-cluster mask, and the k-means++ seeding uses D^2 sampling.

## Gaussian mixtures

A Gaussian mixture is clustering as density estimation. The model picks a component with probability `weight_k` and then draws a point from that component's Gaussian. Fitting recovers the weights, means and covariances from the points alone.

A point has a posterior probability of coming from each component. A point midway between two components reports 50/50.

`KMeans` is almost the special case with hard assignments and a shared spherical covariance. A mixture lets each component keep its own full covariance, so it fits elongated and overlapping clusters. It also gives a likelihood, `bic` and `aic` for choosing the number of components, and `sample` for generating data.

The likelihood contains a log of a sum, which does not separate. Expectation-maximisation (EM) alternates two steps.

- E-step: compute each point's posterior over the components (the responsibilities).
- M-step: update each component as a weighted fit.

Each round cannot decrease the likelihood, because EM maximises a lower bound that touches the likelihood at the current parameters. EM converges to a local optimum, so `n_init` matters.

All computation runs in log space. A Gaussian density in 20 dimensions underflows to 0.0 away from the mean. Log-densities combined with `logsumexp` stay in range.

| Class | Notes |
| :--- | :--- |
| `GaussianMixture` | EM in log space |
| `BayesianGaussianMixture` | Variational, with Dirichlet and Dirichlet-process priors |

---
[← Neighbours, naive Bayes, Gaussian processes and wrappers](neighbors-bayes-gp.md) · [Home](../index.md) · [Decomposition, manifolds and covariance →](decomposition-and-manifolds.md)
