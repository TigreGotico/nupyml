"""Exact test for a 2x2 contingency table."""
import numpy as np
from scipy import stats

from ._samples import check_alternative, two_sided


def fisher_exact(table, alternative="two-sided"):
    """Fisher's exact test of independence in a 2x2 table of counts.

    Fisher, 1922, "On the interpretation of chi-square from contingency tables,
    and the calculation of P". With both margins fixed, the top-left count has a
    hypergeometric law. The two-sided p-value adds the probabilities of all
    tables that are not more probable than the observed one (with a relative
    tolerance of 1e-7, as ``fisher.test`` in R). Returns
    ``(odds_ratio, p_value)``; the odds ratio is the sample value ad / bc.
    "greater" means an odds ratio above 1. An empty row or column gives
    (nan, 1).
    """
    check_alternative(alternative)
    table = np.asarray(table)
    if (table.shape != (2, 2) or not np.isfinite(table).all() or (table < 0).any()
            or (table != np.rint(table)).any()):
        raise ValueError("table must be a 2x2 table of non-negative counts")
    (a, b), (c, d) = table.astype(int).tolist()
    row, column, n = a + b, a + c, a + b + c + d
    if min(row, column, c + d, b + d) == 0:
        return float("nan"), 1.0
    odds = a * d / (b * c) if b * c else float("inf")
    support = np.arange(max(0, row + column - n), min(row, column) + 1)
    pmf = stats.hypergeom.pmf(support, n, column, row)
    at = a - support[0]
    if alternative == "two-sided":
        p = min(1.0, pmf[pmf <= pmf[at] * (1 + 1e-7)].sum())
    else:
        p = two_sided(pmf[:at + 1].sum(), pmf[at:].sum(), alternative)
    return float(odds), float(p)
