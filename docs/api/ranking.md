# nupyml.ranking
<!-- agent-hint
covers: public classes and functions of nupyml.ranking, with signatures
source: nupyml/ranking/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

2 classes and 7 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `LambdaMART` | class | `(n_estimators=50, learning_rate=0.1, max_depth=3, random_state=None)` | Gradient-boosted trees driven by pairwise LAMBDA gradients (Burges, 2010). |
| `RankNet` | class | `(lr=0.1, n_epochs=100, random_state=None)` | Pairwise ranking by the RankNet cross-entropy (Burges et al., 2005). |
| `average_precision` | function | `(relevances)` | Average of the precision each time a relevant (binary) item is hit. |
| `dcg_at_k` | function | `(relevances, k=None)` | Discounted Cumulative Gain: summed relevance, discounted by log(rank). |
| `hit_rate_at_k` | function | `(list_of_relevances, k)` | Fraction of queries with at least one relevant item in the top ``k``. |
| `mean_average_precision` | function | `(list_of_relevances)` | MAP: average precision averaged over queries. |
| `mean_reciprocal_rank` | function | `(list_of_relevances)` | MRR: average of 1/(rank of the FIRST relevant item) over queries. |
| `ndcg_at_k` | function | `(relevances, k=None)` | NDCG: DCG divided by the DCG of the IDEAL ordering -> in [0, 1]. |
| `ndcg_from_scores` | function | `(scores, relevances, k=None)` | Convenience: sort relevances by predicted score, then NDCG@k. |

---
[← nupyml.random_projection](random_projection.md) · [Home](../index.md) · [nupyml.recommend →](recommend.md)
