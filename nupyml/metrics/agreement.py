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
    if not np.isfinite(table).all() or (table < 0).any():
        raise ValueError("table must hold non-negative counts")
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

    Memory grows with the number of ratings (for "ratio" the time grows with the
    square of the number of different values).

    Alpha is 1 - observed / expected disagreement. It is nan if fewer than two
    different values occur among items with two or more ratings.
    """
    ratings = np.asarray(ratings, dtype=float)
    if ratings.ndim != 2:
        raise ValueError("ratings must have shape (raters, items)")
    if level not in ("nominal", "ordinal", "interval", "ratio"):
        raise ValueError(f"unknown level: {level!r}")
    ratings = ratings[:, (~np.isnan(ratings)).sum(axis=0) >= 2]
    present = ~np.isnan(ratings.T)
    value = ratings.T[present]
    unit = np.nonzero(present)[0]
    values, code, counts = np.unique(value, return_inverse=True, return_counts=True)
    if len(values) < 2:
        return float("nan")
    size = present.sum(axis=1)
    total = len(value)
    # observed: ordered pairs inside a unit; expected: ordered pairs overall
    if level == "nominal":
        pair, many = np.unique(np.stack([unit, code]), axis=1, return_counts=True)
        equal = np.bincount(pair[0], weights=many.astype(float) ** 2)
        observed = ((size ** 2 - equal) / (size - 1)).sum()
        expected = total ** 2 - (counts.astype(float) ** 2).sum()
    elif level == "ratio":
        if values[0] < 0:
            raise ValueError("ratio data must be non-negative")

        def distance(a, b):
            denominator = a + b
            return ((a - b) / np.where(denominator == 0, 1, denominator)) ** 2

        within = sum(np.nansum(distance(row, ratings), axis=0) for row in ratings)
        observed = (within / (size - 1)).sum()
        expected = sum(
            counts[i:i + 256] @ distance(values[i:i + 256, None], values) @ counts
            for i in range(0, len(values), 256))
    else:
        if level == "ordinal":  # squared difference of the mid-ranks
            value = (np.cumsum(counts) - counts / 2)[code]
        value = value - value.mean()
        first = np.bincount(unit, weights=value)
        second = np.bincount(unit, weights=value ** 2)
        observed = (2 * (size * second - first ** 2) / (size - 1)).sum()
        expected = 2 * (total * (value ** 2).sum() - value.sum() ** 2)
    return float(1 - (total - 1) * observed / expected)
