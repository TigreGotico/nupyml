"""Rank tests for one, two and several independent samples.

Each function returns ``(statistic, p_value)``. Tied values get the mean of the
ranks that they cover. The exact p-values are conditional on those mean ranks,
so they are exact with ties too.
"""
import math

import numpy as np
from scipy import stats

from ._samples import check_alternative, sample, two_sided

_EXACT_ARRANGEMENTS = 200_000
_EXACT_CELLS = 50_000_000


def _ties(x):
    """Sum of t^3 - t over the groups of tied values."""
    t = np.unique(x, return_counts=True)[1].astype(float)
    return float((t ** 3 - t).sum())


def _normal_tails(value, mean, variance, correction):
    """Normal approximation of P(T <= value) and P(T >= value)."""
    if variance <= 0:
        return 1.0, 1.0
    shift = 0.5 if correction else 0.0
    sd = math.sqrt(variance)
    return (stats.norm.cdf((value - mean + shift) / sd),
            stats.norm.sf((value - mean - shift) / sd))


def wilcoxon(x, y=None, alternative="two-sided", method="auto",
             correction=False):
    """Wilcoxon signed-rank test that paired differences are centred on zero.

    Wilcoxon, 1945, "Individual comparisons by ranking methods". Use it for two
    measurements of the same items (or one sample against zero) when the
    differences are not normal. Zero differences are dropped before ranking and
    n counts the rest (the "reduced sample" rule; Pratt's rule is not offered).
    The statistic is the sum of the ranks of the positive differences
    (``scipy`` reports the smaller of the two sums for a two-sided test).

    ``method`` is "exact" (the distribution over all sign changes),
    "asymptotic" or "auto" (exact up to 50 non-zero differences). The
    asymptotic law is normal with mean n (n + 1) / 4 and variance
    n (n + 1) (2n + 1) / 24 - sum(t^3 - t) / 48 over the groups of t tied
    values. ``correction=True`` moves the statistic 0.5 towards the mean.
    """
    check_alternative(alternative)
    d = sample(x)
    if y is not None:
        other = sample(y, "y")
        if len(other) != len(d):
            raise ValueError("x and y must have the same length")
        with np.errstate(invalid="ignore"):
            d = d - other
        if np.isnan(d).any():
            raise ValueError("a difference is NaN (inf minus inf)")
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    ranks = stats.rankdata(np.abs(d))
    w = float(ranks[d > 0].sum())
    if method == "auto":
        method = "exact" if n <= 50 else "asymptotic"
    if method == "exact":
        doubled = np.rint(2 * ranks).astype(int)
        dist = np.zeros(doubled.sum() + 1)
        dist[0] = 1.0
        for r in doubled:
            dist[r:] += dist[:-r]
            dist *= 0.5
        k = int(round(2 * w))
        lower, upper = dist[:k + 1].sum(), dist[k:].sum()
    elif method == "asymptotic":
        variance = n * (n + 1) * (2 * n + 1) / 24 - _ties(np.abs(d)) / 48
        lower, upper = _normal_tails(w, n * (n + 1) / 4, variance, correction)
    else:
        raise ValueError(f"unknown method: {method!r}")
    return w, two_sided(lower, upper, alternative)


def mann_whitney_u(x, y, alternative="two-sided", method="auto",
                   correction=True):
    """Mann-Whitney U test that two independent samples have the same law.

    Mann and Whitney, 1947, "On a test of whether one of two random variables is
    stochastically larger than the other". Use it to compare two groups without
    a normal assumption. The statistic is U of ``x``: the number of pairs with
    x > y, plus half the number of tied pairs. "greater" means that ``x`` tends
    to be larger.

    ``method`` is "exact" (all ways to choose the ranks of ``x``), "asymptotic"
    or "auto" (exact up to 100 values in total). The exact table has
    (n1 + 1) (N (N + 1) + 1) numbers of 8 bytes for N values in total and grows
    with the cube of the size; above 5e7 numbers (400 MB, about 200 against
    200, which takes about 40 s on one core) "exact" raises. The asymptotic law is normal
    with mean n1 n2 / 2 and variance
    n1 n2 / 12 * (n + 1 - sum(t^3 - t) / (n (n - 1))) over the groups of t tied
    values; by default the statistic moves 0.5 towards the mean.
    """
    check_alternative(alternative)
    x, y = sample(x), sample(y, "y")
    n1, n2 = len(x), len(y)
    n = n1 + n2
    both = np.concatenate([x, y])
    ranks = stats.rankdata(both)
    u = float(ranks[:n1].sum() - n1 * (n1 + 1) / 2)
    if method == "auto":
        method = "exact" if n <= 100 else "asymptotic"
    if method == "exact":
        doubled = np.rint(2 * ranks).astype(int)
        cells = (n1 + 1) * (int(doubled.sum()) + 1)
        if cells > _EXACT_CELLS:
            raise ValueError(
                f"the exact law for {n1} and {n2} values needs {cells * 8 / 1e9:.1f}"
                " GB; use method='asymptotic', or give the smaller sample first"
                " ('less' and 'greater' then swap)")
        # count[s, t]: number of subsets of size s with doubled rank sum t
        count = np.zeros((n1 + 1, doubled.sum() + 1))
        count[0, 0] = 1.0
        for r in doubled:
            count[1:, r:] += count[:-1, :-r]
        dist = count[n1] / count[n1].sum()
        k = int(round(2 * ranks[:n1].sum()))
        lower, upper = dist[:k + 1].sum(), dist[k:].sum()
    elif method == "asymptotic":
        variance = n1 * n2 / 12 * (n + 1 - _ties(both) / (n * (n - 1)))
        lower, upper = _normal_tails(u, n1 * n2 / 2, variance, correction)
    else:
        raise ValueError(f"unknown method: {method!r}")
    return u, two_sided(lower, upper, alternative)


def _exact_kruskal(ranks, sizes, observed):
    """P(sum of S_g^2 / n_g >= observed) over all splits into the group sizes."""
    k = len(sizes)
    states = {((0,) * k, (0,) * k): 1}
    for r in np.rint(2 * ranks).astype(int).tolist():
        grown = {}
        for (counts, sums), ways in states.items():
            for g in range(k):
                if counts[g] < sizes[g]:
                    key = (counts[:g] + (counts[g] + 1,) + counts[g + 1:],
                           sums[:g] + (sums[g] + r,) + sums[g + 1:])
                    grown[key] = grown.get(key, 0) + ways
        states = grown
    limit = 4 * observed * (1 - 1e-12)
    hits = sum(ways for (_, sums), ways in states.items()
               if sum(s * s / m for s, m in zip(sums, sizes)) >= limit)
    return hits / sum(states.values())


def kruskal_wallis(*groups, method="auto"):
    """Kruskal-Wallis H test that several independent samples have the same law.

    Kruskal and Wallis, 1952, "Use of ranks in one-criterion variance analysis".
    It is the rank form of one-way ANOVA. H is
    12 / (n (n + 1)) * sum(R_g^2 / n_g) - 3 (n + 1), with R_g the rank sum of a
    group, divided by the tie correction 1 - sum(t^3 - t) / (n^3 - n). If all
    values are equal, the result is (0, 1).

    ``method`` is "asymptotic" (chi-square with k - 1 degrees of freedom),
    "exact" (all splits of the ranks into the group sizes) or "auto" (exact if
    there are at most 200 000 splits).
    """
    if len(groups) < 2:
        raise ValueError("need at least two groups")
    groups = [sample(g, "group") for g in groups]
    sizes = [len(g) for g in groups]
    n = sum(sizes)
    both = np.concatenate(groups)
    ties = 1 - _ties(both) / (n ** 3 - n)
    if ties == 0:
        return 0.0, 1.0
    ranks = stats.rankdata(both)
    between = sum(part.sum() ** 2 / len(part)
                  for part in np.split(ranks, np.cumsum(sizes)[:-1]))
    h = float((12 / (n * (n + 1)) * between - 3 * (n + 1)) / ties)
    if method == "auto":
        splits = math.lgamma(n + 1) - sum(math.lgamma(m + 1) for m in sizes)
        method = ("exact" if splits <= math.log(_EXACT_ARRANGEMENTS) + 1e-9
                  else "asymptotic")
    if method == "exact":
        p = _exact_kruskal(ranks, sizes, between)
    elif method == "asymptotic":
        p = stats.chi2.sf(h, len(groups) - 1)
    else:
        raise ValueError(f"unknown method: {method!r}")
    return h, float(p)
