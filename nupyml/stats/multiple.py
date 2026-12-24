"""Adjusted p-values for several tests made at the same time.

Each function takes a 1-D array of p-values and returns the adjusted p-values in
the same order. Reject a hypothesis when its adjusted value is at most alpha.
The values are those of ``p.adjust`` in R. With m tests and p_(i) the i-th
smallest value, each adjusted value is at most 1 and is:

* Bonferroni: m p_(i);
* Holm: the largest (m - j + 1) p_(j) over j <= i;
* Hochberg: the smallest (m - j + 1) p_(j) over j >= i;
* Benjamini-Hochberg: the smallest m p_(j) / j over j >= i;
* Benjamini-Yekutieli: that of Benjamini-Hochberg times 1 + 1/2 + ... + 1/m.
"""
import numpy as np


def _sorted(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p_values must be a 1-D array of values in [0, 1]")
    order = np.argsort(p, kind="stable")
    return p[order], order


def _restore(values, order):
    out = np.empty(len(values))
    out[order] = np.minimum(values, 1.0)
    return out


def bonferroni(p_values):
    """Bonferroni adjustment: multiply each p-value by the number of tests.

    Dunn, 1961, "Multiple comparisons among means". Controls the family-wise
    error rate under any dependence. ``holm`` does the same with more power.
    """
    p, order = _sorted(p_values)
    return _restore(p * len(p), order)


def holm(p_values):
    """Holm's step-down adjustment of p-values.

    Holm, 1979, "A simple sequentially rejective multiple test procedure".
    Controls the family-wise error rate under any dependence.
    """
    p, order = _sorted(p_values)
    return _restore(np.maximum.accumulate(p * np.arange(len(p), 0, -1)), order)


def hochberg(p_values):
    """Hochberg's step-up adjustment of p-values.

    Hochberg, 1988, "A sharper Bonferroni procedure for multiple tests of
    significance". More power than ``holm``; it controls the family-wise error
    rate for independent or positively dependent tests only.
    """
    p, order = _sorted(p_values)
    scaled = p * np.arange(len(p), 0, -1)
    return _restore(np.minimum.accumulate(scaled[::-1])[::-1], order)


def _step_up(p_values, penalty):
    p, order = _sorted(p_values)
    scaled = p * len(p) / np.arange(1, len(p) + 1) * penalty
    return _restore(np.minimum.accumulate(scaled[::-1])[::-1], order)


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjustment: control of the false discovery rate.

    Benjamini and Hochberg, 1995, "Controlling the false discovery rate". Use it
    when some false positives are acceptable among many tests. The tests must be
    independent or positively dependent.
    """
    return _step_up(p_values, 1.0)


def benjamini_yekutieli(p_values):
    """Benjamini-Yekutieli adjustment: false discovery rate, any dependence.

    Benjamini and Yekutieli, 2001, "The control of the false discovery rate in
    multiple testing under dependency". It is ``benjamini_hochberg`` times the
    harmonic number of the number of tests.
    """
    return _step_up(p_values, np.sum(1 / np.arange(1, len(p_values) + 1)))
