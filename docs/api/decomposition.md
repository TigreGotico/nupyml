# nupyml.decomposition
<!-- agent-hint
covers: public classes and functions of nupyml.decomposition, with signatures
source: nupyml/decomposition/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

13 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `DictionaryLearning` | class | `(n_components=None, alpha=1.0, max_iter=50, tol=1e-06, transform_alpha=None, random_state=None)` | Learn an overcomplete dictionary with sparse codes (alternating). |
| `FactorAnalysis` | class | `(n_components=2, max_iter=100, tol=0.001)` | Latent factors plus PER-FEATURE noise -- PCA's probabilistic cousin. |
| `FastICA` | class | `(n_components=None, max_iter=200, tol=1e-05, random_state=None)` | FastICA with the logcosh contrast and symmetric decorrelation. |
| `IncrementalPCA` | class | `(n_components=2)` | PCA for data that will not fit in memory -- fit in batches. |
| `KernelPCA` | class | `(n_components=2, kernel='rbf', gamma=None, degree=3)` | Base class for all estimators. |
| `LatentDirichletAllocation` | class | `(n_components=10, doc_topic_prior=None, topic_word_prior=None, max_iter=20, mean_change_tol=0.001, max_doc_update_iter=100, random_state=None)` | Variational Bayes LDA (Hoffman et al. 2010), batch updates. |
| `MiniBatchNMF` | class | `(n_components=2, batch_size=100, max_iter=100, forget_factor=0.7, random_state=None)` | NMF fit on mini-batches with running sufficient statistics. |
| `NMF` | class | `(n_components=2, max_iter=500, tol=1e-05, random_state=None)` | Non-negative matrix factorization via multiplicative updates. |
| `PCA` | class | `(n_components=None, whiten=False, svd_solver='auto', random_state=None)` | Principal component analysis. |
| `ProbabilisticPCA` | class | `(n_components=2)` | PCA as a probability MODEL, with a noise variance (Tipping & Bishop, 1999). |
| `SparseCoder` | class | `(dictionary, transform_alpha=1.0, max_iter=100)` | Sparse codes against a fixed, user-supplied dictionary. |
| `SparsePCA` | class | `(n_components=None, alpha=1.0, ridge_alpha=0.01, max_iter=100, tol=1e-06, random_state=None)` | PCA with an L1 penalty on the components (alternating minimization). |
| `TruncatedSVD` | class | `(n_components=2)` | Base class for all estimators. |

---
[← nupyml.datasets](datasets.md) · [Home](../index.md) · [nupyml.discriminant →](discriminant.md)
