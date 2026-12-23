"""Agreement between several annotators."""
import numpy as np


def fleiss_kappa(table):
    """Fleiss' kappa: chance-corrected agreement of a fixed number of raters.

    Fleiss, 1971, "Measuring nominal scale agreement among many raters".
    ``table[i, j]`` is the number of raters who put item i in category j; each
    row has the same total. 1 is full agreement and 0 the agreement expected by
    chance. If all ratings are in one category the result is 1. Use
    ``cohen_kappa_score`` for two raters and ``krippendorff_alpha`` when ratings
    are missing.
    """
    table = np.asarray(table, dtype=float)
    if table.ndim != 2 or len(table) == 0:
        raise ValueError("table must have shape (items, categories)")
    raters = table.sum(axis=1)
    n = raters[0]
    if n < 2 or (raters != n).any():
        raise ValueError("each item needs the same number (>= 2) of ratings")
    agreement = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    share = table.sum(axis=0) / table.sum()
    chance = (share ** 2).sum()
    if chance == 1:
        return 1.0
    return float((agreement.mean() - chance) / (1 - chance))


def krippendorff_alpha(ratings, level="nominal"):
    """Krippendorff's alpha: agreement with any number of raters and gaps.

    Krippendorff, 1970, "Estimating the reliability, systematic error and random
    error of interval data"; the computation follows Krippendorff, 2011,
    "Computing Krippendorff's alpha-reliability". ``ratings`` has shape
    (raters, items) of numbers, with NaN for a missing rating. ``level`` states
    how far apart two values are: "nominal" (equal or not), "ordinal" (by the
    ranks in the data), "interval" (squared difference) or "ratio" (squared
    relative difference, for non-negative values).

    Alpha is 1 - observed / expected disagreement. It is nan if fewer than two
    different values occur among items with two or more ratings.
    """
    ratings = np.asarray(ratings, dtype=float)
    if ratings.ndim != 2:
        raise ValueError("ratings must have shape (raters, items)")
    if level not in ("nominal", "ordinal", "interval", "ratio"):
        raise ValueError(f"unknown level: {level!r}")
    ratings = ratings[:, (~np.isnan(ratings)).sum(axis=0) >= 2]
    values = np.unique(ratings[~np.isnan(ratings)])
    if len(values) < 2:
        return float("nan")
    counts = (ratings.T[:, :, None] == values).sum(axis=1).astype(float)
    weight = counts / (counts.sum(axis=1, keepdims=True) - 1)
    coincidence = weight.T @ counts - np.diag(weight.sum(axis=0))
    totals = coincidence.sum(axis=1)
    low, high = values[:, None], values[None, :]
    if level == "nominal":
        distance = (low != high).astype(float)
    elif level == "interval":
        distance = (low - high) ** 2
    elif level == "ratio":
        if values[0] < 0:
            raise ValueError("ratio data must be non-negative")
        total = low + high
        distance = ((low - high) / np.where(total == 0, 1, total)) ** 2
    else:
        middle = np.cumsum(totals) - totals / 2
        distance = (middle[:, None] - middle[None, :]) ** 2
    observed = (coincidence * distance).sum()
    expected = (np.outer(totals, totals) * distance).sum()
    return float(1 - (totals.sum() - 1) * observed / expected)
