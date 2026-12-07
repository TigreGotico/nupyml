# nupyml.recommend
<!-- agent-hint
covers: public classes and functions of nupyml.recommend, with signatures
source: nupyml/recommend/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

13 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ALS` | class | `(n_factors=10, reg=0.1, n_iter=20, random_state=None)` | Alternating least squares: factorization by exact half-steps. |
| `BPR` | class | `(n_factors=10, learning_rate=0.05, reg=0.01, n_epochs=50, random_state=None)` | Bayesian Personalized Ranking: factorization for IMPLICIT feedback. |
| `CoClusteringCF` | class | `(n_user_clusters=3, n_item_clusters=3, random_state=None)` | Collaborative filtering via simultaneous user AND item clustering |
| `DeepFM` | class | `(n_factors=16, hidden=(32,), epochs=30, lr=0.01, batch_size=64, random_state=None)` | DeepFM: a factorization machine AND a deep net, sharing embeddings |
| `FactorizationMachine` | class | `(n_factors=8, learning_rate=0.01, reg=0.01, n_epochs=50, task='regression', random_state=None)` | Factorization generalised to ARBITRARY features, with all pairwise terms. |
| `GRU4Rec` | class | `(n_items, embed_dim=32, hidden=64, epochs=20, lr=0.01, random_state=None)` | Predict the next item in a session with a GRU (Hidasi et al., 2016). |
| `ItemBasedCF` | class | `(k=20)` | Predict from how the user rated SIMILAR ITEMS. The Amazon classic. |
| `MatrixFactorization` | class | `(n_factors=10, learning_rate=0.01, reg=0.1, n_epochs=50, random_state=None)` | Explicit-rating factorization by SGD: rating ~ user_vec . item_vec. |
| `NeuralCF` | class | `(n_factors=16, hidden=(32, 16), epochs=30, lr=0.01, batch_size=64, random_state=None)` | Neural Collaborative Filtering (He et al., 2017). |
| `SLIM` | class | `(l1=0.001, l2=0.1, max_iter=100, tol=0.0001)` | Sparse LInear Method: LEARN the item-item weights instead of fixing them. |
| `SVDpp` | class | `(n_factors=10, learning_rate=0.01, reg=0.1, n_epochs=50, random_state=None)` | SVD++: factorization that also uses WHICH items a user rated, not just how. |
| `SlopeOne` | class | `()` | Slope One: predict from the average PAIRWISE rating DIFFERENCE (Lemire, 2005). |
| `UserBasedCF` | class | `(k=20)` | Predict a rating from what SIMILAR USERS thought of the item. |

---
[← nupyml.ranking](ranking.md) · [Home](../index.md) · [nupyml.registry →](registry.md)
