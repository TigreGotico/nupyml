"""Discounted cumulative gain of a ranking given by scores."""
import numpy as np


def _dcg_rows(y_true, y_score, k, ignore_ties):
    """The DCG of each row of two 2-D arrays."""
    if y_true.shape != y_score.shape:
        raise ValueError("y_true and y_score need the same shape, got "
                         f"{y_true.shape} and {y_score.shape}")
    if np.isnan(y_true).any() or np.isnan(y_score).any():
        raise ValueError("y_true or y_score contains NaN")
    order = np.argsort(-y_score, axis=1, kind="stable")
    gains = np.take_along_axis(y_true, order, axis=1)
    discounts = 1.0 / np.log2(np.arange(gains.shape[1]) + 2)
    if k is not None:
        discounts[k:] = 0.0
    ranked = np.take_along_axis(y_score, order, axis=1)
    first = np.ones(ranked.shape, dtype=bool)
    first[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
    if ignore_ties or first.all():
        return gains @ discounts
    # each item of a group of equal scores gets the mean discount of the group
    group = np.cumsum(first) - 1
    discounts = np.broadcast_to(discounts, gains.shape)
    shared = np.bincount(group, discounts.ravel()) / np.bincount(group)
    return (gains * shared[group].reshape(gains.shape)).sum(axis=1)


def dcg_score(y_true, y_score, k=None, ignore_ties=False):
    """Discounted cumulative gain: relevance summed down the ranking, less at each rank.

    Jarvelin and Kekalainen, 2002, "Cumulated gain-based evaluation of IR
    techniques". Each row is one query, and each column one item: ``y_true``
    holds the relevance and ``y_score`` the score that ranks the items. The item
    at rank ``r`` adds ``relevance / log2(r + 1)``. With ``k`` only the first
    ``k`` ranks count. The result is the mean over the rows.

    Items of equal score have no order. The value is then the mean over all
    orders of these items (McSherry and Najork, 2008, "Computing information
    retrieval performance measures efficiently in the presence of tied scores"),
    so a model that gives each item the same score gets the value of a random
    order. ``ignore_ties=True`` keeps equal scores in the order of the columns.
    """
    y_true = np.atleast_2d(np.asarray(y_true, dtype=np.float64))
    y_score = np.atleast_2d(np.asarray(y_score, dtype=np.float64))
    return float(_dcg_rows(y_true, y_score, k, ignore_ties).mean())


__all__ = ["dcg_score"]
