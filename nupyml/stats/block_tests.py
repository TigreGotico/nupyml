"""Tests for several treatments measured on the same blocks (subjects, data sets).

The input is a table with one row for each block and one column for each
treatment.
"""
import math
from collections import Counter
from itertools import permutations

import numpy as np
from scipy import stats

_EXACT_ARRANGEMENTS = 1_000_000


def _table(data):
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[0] < 1 or data.shape[1] < 2:
        raise ValueError("data must have shape (blocks, treatments >= 2)")
    if np.isnan(data).any():
        raise ValueError("data contains NaN")
    return data


def _exact_columns(rows):
    """P(sum of squared column sums >= observed) if each row is permuted at random.

    ``rows`` holds integers. All orders of a row have the same probability.
    """
    observed = sum(int(c) ** 2 for c in rows.sum(axis=0))
    orders = {}
    states = {(0,) * rows.shape[1]: 1.0}
    for row in rows.tolist():
        key = tuple(sorted(row))
        if key not in orders:
            seen = Counter(permutations(key))
            total = sum(seen.values())
            orders[key] = [(o, c / total) for o, c in seen.items()]
        grown = {}
        for sums, p in states.items():
            for order, q in orders[key]:
                new = tuple(a + b for a, b in zip(sums, order))
                grown[new] = grown.get(new, 0.0) + p * q
        states = grown
    return min(1.0, sum(p for sums, p in states.items()
                        if sum(c * c for c in sums) >= observed))


def _resolve(method, log_arrangements):
    if method == "auto":
        return ("exact" if log_arrangements <= math.log(_EXACT_ARRANGEMENTS) + 1e-9
                else "asymptotic")
    if method not in ("exact", "asymptotic"):
        raise ValueError(f"unknown method: {method!r}")
    return method


def friedman(data, method="auto"):
    """Friedman test that the treatments of a block design do not differ.

    Friedman, 1937, "The use of ranks to avoid the assumption of normality
    implicit in the analysis of variance". Use it to compare k models on n data
    sets. Each row is ranked and tied values get mean ranks. The statistic is
    12 / (n k (k + 1)) * sum(R_j^2) - 3 n (k + 1), with R_j the rank sum of a
    column, divided by 1 - sum(t^3 - t) / (n (k^3 - k)) over the ties inside
    rows. Returns ``(statistic, p_value)``; if every row is
    constant, (0, 1).

    ``method`` is "asymptotic" (chi-square with k - 1 degrees of freedom),
    "exact" (all orders inside each row) or "auto" (exact if (k!)^n is at most
    one million).
    """
    data = _table(data)
    n, k = data.shape
    ranks = stats.rankdata(data, axis=1)
    tied = 0.0
    for row in data:
        t = np.unique(row, return_counts=True)[1].astype(float)
        tied += (t ** 3 - t).sum()
    ties = 1 - tied / (n * (k ** 3 - k))
    if ties == 0:
        return 0.0, 1.0
    total = ranks.sum(axis=0)
    q = float((12 / (n * k * (k + 1)) * (total ** 2).sum() - 3 * n * (k + 1))
              / ties)
    if _resolve(method, n * math.lgamma(k + 1)) == "exact":
        return q, float(_exact_columns(np.rint(2 * ranks).astype(int)))
    return q, float(stats.chi2.sf(q, k - 1))


def nemenyi(data):
    """Nemenyi comparison of all pairs of treatments after a Friedman test.

    Nemenyi, 1963, "Distribution-free multiple comparisons"; see Demsar, 2006,
    "Statistical comparisons of classifiers over multiple data sets". Returns
    ``(mean_ranks, p_values)``: the mean rank of each column (rank 1 is the
    smallest value) and a k x k table of p-values from the studentized range
    with infinite degrees of freedom. The p-values are asymptotic and control
    the family-wise error over all pairs; there is no tie correction.
    """
    data = _table(data)
    n, k = data.shape
    mean_ranks = stats.rankdata(data, axis=1).mean(axis=0)
    gap = np.abs(mean_ranks[:, None] - mean_ranks[None, :])
    q = gap / math.sqrt(k * (k + 1) / (6 * n)) * math.sqrt(2)
    p = np.ones((k, k))
    upper = np.triu_indices(k, 1)
    p[upper] = stats.studentized_range.sf(q[upper], k, np.inf)
    p.T[upper] = p[upper]
    return mean_ranks, p


def cochran_q(data, method="auto"):
    """Cochran's Q test that k binary treatments have the same success rate.

    Cochran, 1950, "The comparison of percentages in matched samples". The
    entries are 0 or 1, for example "model j was correct on item i". It extends
    McNemar's test to more than two models. With column totals C_j, row totals
    R_i and grand total T, Q = (k - 1) (k sum(C_j^2) - T^2) /
    (k T - sum(R_i^2)). Rows that are all 0 or all 1 carry
    no information; if all rows are so, the result is (0, 1).

    ``method`` is "asymptotic" (chi-square with k - 1 degrees of freedom),
    "exact" (all orders inside each row) or "auto" (exact if the number of
    distinct arrangements is at most one million).
    """
    data = _table(data)
    if not np.isin(data, (0, 1)).all():
        raise ValueError("Cochran's Q needs entries 0 or 1")
    data = data.astype(int)
    k = data.shape[1]
    columns, rows = data.sum(axis=0), data.sum(axis=1)
    total = int(rows.sum())
    spread = k * total - int((rows ** 2).sum())
    if spread == 0:
        return 0.0, 1.0
    q = float((k - 1) * (k * (columns ** 2).sum() - total ** 2) / spread)
    mixed = data[(rows > 0) & (rows < k)]
    arrangements = sum(
        math.lgamma(k + 1) - math.lgamma(s + 1) - math.lgamma(k - s + 1)
        for s in mixed.sum(axis=1).tolist())
    if _resolve(method, arrangements) == "exact":
        return q, float(_exact_columns(mixed))
    return q, float(stats.chi2.sf(q, k - 1))
