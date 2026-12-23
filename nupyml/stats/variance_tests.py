"""Tests that several independent samples have the same variance."""
import numpy as np
from scipy import stats

from ._samples import sample


def _groups(groups):
    if len(groups) < 2:
        raise ValueError("need at least two groups")
    return [sample(g, "group", minimum=2) for g in groups]


def levene(*groups, center="mean"):
    """Levene's test for equal variances, and the Brown-Forsythe form of it.

    Levene, 1960, "Robust tests for equality of variances": one-way ANOVA on the
    absolute distances from the group mean (``center="mean"``). Brown and
    Forsythe, 1974, "Robust tests for the equality of variances", use the group
    median (``center="median"``), which holds its level better for skewed data.
    The p-value is from the F law with k - 1 and N - k degrees of freedom.
    Returns ``(statistic, p_value)``; if all distances in each group are equal
    there is nothing to test against and the result is (nan, nan).
    """
    if center not in ("mean", "median"):
        raise ValueError(f"unknown center: {center!r}")
    middle = np.mean if center == "mean" else np.median
    z = [np.abs(g - middle(g)) for g in _groups(groups)]
    n, k = sum(len(v) for v in z), len(z)
    grand = np.concatenate(z).mean()
    between = sum(len(v) * (v.mean() - grand) ** 2 for v in z)
    within = sum(((v - v.mean()) ** 2).sum() for v in z)
    if within == 0:
        return float("nan"), float("nan")
    f = float((n - k) / (k - 1) * between / within)
    return f, float(stats.f.sf(f, k - 1, n - k))


def bartlett(*groups):
    """Bartlett's test for equal variances of normal samples.

    Bartlett, 1937, "Properties of sufficiency and statistical tests". It has
    more power than Levene's test for normal data and rejects too often for
    other data. Returns ``(statistic, p_value)`` with a chi-square law on k - 1
    degrees of freedom; a constant group gives (inf, 0) unless all are constant.
    """
    groups = _groups(groups)
    df = np.array([len(g) - 1 for g in groups], dtype=float)
    var = np.array([g.var(ddof=1) for g in groups])
    if (var == 0).all():
        return float("nan"), float("nan")
    if (var == 0).any():
        return float("inf"), 0.0
    k, total = len(groups), df.sum()
    pooled = (df * var).sum() / total
    top = total * np.log(pooled) - (df * np.log(var)).sum()
    bottom = 1 + ((1 / df).sum() - 1 / total) / (3 * (k - 1))
    statistic = float(max(0.0, top / bottom))
    return statistic, float(stats.chi2.sf(statistic, k - 1))
