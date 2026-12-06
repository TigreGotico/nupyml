# Ranking & Recommendation

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.ranking` — tested in `test/test_ranking_recommend.py`

- `dcg_at_k` — Discounted Cumulative Gain: summed relevance, discounted by log(rank).
- `ndcg_at_k` — NDCG: DCG divided by the DCG of the IDEAL ordering -> in [0, 1].
- `average_precision` — Average of the precision each time a relevant (binary) item is hit.
- `mean_average_precision` — MAP: average precision averaged over queries.
- `mean_reciprocal_rank` — MRR: average of 1/(rank of the FIRST relevant item) over queries.
- `hit_rate_at_k` — Fraction of queries with at least one relevant item in the top ``k``.
- `ndcg_from_scores` — Convenience: sort relevances by predicted score, then NDCG@k.
- `RankNet` — Pairwise ranking by the RankNet cross-entropy (Burges et al., 2005).
- `LambdaMART` — Gradient-boosted trees driven by pairwise LAMBDA gradients (Burges, 2010).

_Total public names on this page: 9._
