"""DCG as a share of the best possible DCG."""
import numpy as np
from .dcg_score import _dcg_rows


def ndcg_score(y_true, y_score, k=None, ignore_ties=False):
    """DCG of each row divided by the DCG of its best order, then the mean of the rows.

    Jarvelin and Kekalainen, 2002, "Cumulated gain-based evaluation of IR
    techniques". Use it to compare rankings of queries that have different
    numbers of relevant items: each query has the same weight, and the best
    order gives 1. A row with no relevant item gives 0 and counts in the mean.
    A row can hold one item only: it gives 1 if the item is relevant.

    The arguments and the rule for equal scores are those of ``dcg_score``. A
    negative relevance raises ``ValueError``, because the result would leave the
    range from 0 to 1.
    """
    y_true = np.atleast_2d(np.asarray(y_true, dtype=np.float64))
    y_score = np.atleast_2d(np.asarray(y_score, dtype=np.float64))
    gain = _dcg_rows(y_true, y_score, k, ignore_ties)
    if (y_true < 0).any():
        raise ValueError("NDCG needs a relevance of 0 or more")
    ideal = _dcg_rows(y_true, y_true, k, True)
    gain = np.minimum(gain, ideal)      # rounding can put a best order above 1
    return float(np.divide(gain, ideal, out=np.zeros_like(gain), where=ideal > 0).mean())


__all__ = ["ndcg_score"]
