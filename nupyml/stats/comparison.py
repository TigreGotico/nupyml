"""Is model A better than model B, or is the difference chance?

Each test compares two models on the same test items, so the pairing removes
the variation between items.
"""
from itertools import product

import numpy as np
from scipy import sparse, stats

from ..base import clone
from ..utils import check_random_state


def _array(items):
    """An array of items; items of unequal length give an array of objects."""
    try:
        return np.asarray(items)
    except ValueError:
        return _objects(items)


def _objects(items):
    """A 1-D array that holds each item as it is."""
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


def _paired(y_true, pred_a, pred_b):
    y, a, b = _array(y_true), _array(pred_a), _array(pred_b)
    if len(y) == 0 or not len(y) == len(a) == len(b):
        raise ValueError("y_true and both predictions need the same length > 0")
    if a.shape != b.shape:  # else a swap of items broadcasts one into the other
        a, b = _objects(pred_a), _objects(pred_b)
    return y, a, b


def mcnemar(y_true, pred_a, pred_b, method="exact"):
    """McNemar's test that two classifiers have the same error rate.

    McNemar, 1947, "Note on the sampling error of the difference between
    correlated proportions or percentages". Only the items on which exactly one
    model is correct count: ``n10`` (only A) and ``n01`` (only B). Returns
    ``(statistic, p_value)``.

    ``method="exact"``: the binomial law with probability 1/2; the statistic is
    min(n10, n01). ``method="corrected"``: the continuity correction of Edwards, 1948,
    max(0, |n10 - n01| - 1)^2 / (n10 + n01), chi-square with 1 degree of
    freedom. If no item separates the models the p-value is 1.

    Labels of shape (n,) need predictions of shape (n,), not (n, 1).
    """
    y, a, b = _paired(y_true, pred_a, pred_b)
    for pred in (a, b):  # a column of predictions never equals a plain label
        if not any(np.ndim(p) == np.ndim(t) for p, t in zip(pred, y)):
            raise ValueError("the items of y_true and of the predictions differ in shape")
    # an item may be a label or a whole sequence: it is right if all of it is
    right_a, right_b = (np.array([np.array_equal(p, t) for p, t in zip(pred, y)])
                        for pred in (a, b))
    n10 = int((right_a & ~right_b).sum())
    n01 = int((~right_a & right_b).sum())
    if method not in ("exact", "corrected"):
        raise ValueError(f"unknown method: {method!r}")
    if n10 + n01 == 0:
        return 0.0, 1.0
    if method == "exact":
        k = min(n10, n01)
        return float(k), float(min(1.0, 2 * stats.binom.cdf(k, n10 + n01, 0.5)))
    statistic = max(0, abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return float(statistic), float(stats.chi2.sf(statistic, 1))


def approximate_randomisation_test(y_true, pred_a, pred_b, metric,
                                   n_resamples=9999, alternative="two-sided",
                                   random_state=None):
    """Approximate randomisation test for any metric of two systems.

    Noreen, 1989, "Computer-intensive methods for testing hypotheses". If the
    systems do not differ, their outputs for one item can be swapped. The
    statistic is ``metric(y_true, pred_a) - metric(y_true, pred_b)``; it works
    for corpus metrics such as F1 or BLEU. Returns ``(statistic, p_value)``.
    ``metric`` gets arrays of items (labels, or sentences of any lengths), so a
    metric of one pair, such as ``nupyml.text.bleu``, needs a wrapper over the
    corpus. A metric that returns NaN raises.

    If all 2^n swaps number at most ``n_resamples``, all are counted and the
    p-value is exact. Otherwise it is (1 + hits) / (1 + n_resamples).
    "greater" means that A scores higher than B.
    """
    y, a, b = _paired(y_true, pred_a, pred_b)
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative: {alternative!r}")
    observed = metric(y, a) - metric(y, b)
    n = len(y)
    exact = n < 63 and 2 ** n <= n_resamples
    if exact:
        swaps = (np.array(s) for s in product([False, True], repeat=n))
        total = 2 ** n
    else:
        rng = check_random_state(random_state)
        swaps = (rng.random_sample(n) < 0.5 for _ in range(n_resamples))
        total = n_resamples
    shape = (n,) + (1,) * (a.ndim - 1)
    null = np.empty(total)
    for i, swap in enumerate(swaps):
        swap = swap.reshape(shape)
        null[i] = (metric(y, np.where(swap, b, a))
                   - metric(y, np.where(swap, a, b)))
    if np.isnan(observed) or np.isnan(null).any():
        raise ValueError("the metric returned NaN")
    slack = 1e-12 * max(1.0, abs(observed))
    if alternative == "two-sided":
        hits = (np.abs(null) >= abs(observed) - slack).sum()
    elif alternative == "greater":
        hits = (null >= observed - slack).sum()
    else:
        hits = (null <= observed + slack).sum()
    p = hits / total if exact else (1 + hits) / (1 + total)
    return float(observed), float(p)


def paired_bootstrap_interval(y_true, pred_a, pred_b, metric, confidence=0.95,
                              n_resamples=2000, random_state=None):
    """Percentile bootstrap interval for the metric of A minus the metric of B.

    Efron, 1979, "Bootstrap methods: another look at the jackknife". Items are
    drawn with replacement, the same ones for both systems, as in the paired
    bootstrap of Koehn, 2004, "Statistical significance tests for machine
    translation evaluation" (which reports how often one system wins, not an
    interval). Returns ``(difference, low, high)``. The percentile interval can
    be too narrow for small test sets. ``metric`` gets arrays of items (labels,
    or sentences of any lengths). A metric that returns NaN raises.
    """
    y, a, b = _paired(y_true, pred_a, pred_b)
    rng = check_random_state(random_state)
    n = len(y)
    gaps = np.empty(n_resamples)
    for i in range(n_resamples):
        rows = rng.randint(0, n, n)
        gaps[i] = metric(y[rows], a[rows]) - metric(y[rows], b[rows])
    observed = metric(y, a) - metric(y, b)
    if np.isnan(observed) or np.isnan(gaps).any():
        raise ValueError("the metric returned NaN")
    tail = (1 - confidence) / 2
    low, high = np.quantile(gaps, [tail, 1 - tail])
    return float(observed), float(low), float(high)


def five_by_two_cv(estimator_a, estimator_b, X, y, scoring=None,
                   random_state=None):
    """Dietterich's 5x2cv paired t test of two learning algorithms.

    Dietterich, 1998, "Approximate statistical tests for comparing supervised
    classification learning algorithms". Five times, the data is split in
    halves and each algorithm is trained on one half and tested on the other,
    both ways. The t statistic is the first score difference over the pooled
    variance, with 5 degrees of freedom. Unlike a t test over k folds, it does
    not reject far too often. Returns ``(t, p_value)``.

    Splits are stratified for classifiers (the paper splits at random).
    ``scoring`` is a scorer name or a
    callable ``scoring(fitted_estimator, X, y)``; the default is
    ``estimator.score``.
    """
    from ..model_selection import KFold, StratifiedKFold, check_scoring
    scoring = check_scoring(scoring)
    X = sparse.csr_array(X) if sparse.issparse(X) else np.asarray(X)
    y = np.asarray(y)
    rng = check_random_state(random_state)
    splitter = (StratifiedKFold
                if getattr(estimator_a, "_estimator_type", None) == "classifier"
                else KFold)
    differences = np.empty((5, 2))
    for i in range(5):
        cv = splitter(n_splits=2, shuffle=True,
                      random_state=rng.randint(2 ** 31 - 1))
        for j, (train, test) in enumerate(cv.split(y, y)):
            scores = []
            for estimator in (estimator_a, estimator_b):
                model = clone(estimator).fit(X[train], y[train])
                scores.append(model.score(X[test], y[test]) if scoring is None
                              else scoring(model, X[test], y[test]))
            differences[i, j] = scores[0] - scores[1]
    if np.isnan(differences).any():
        raise ValueError("a score is NaN")
    spread = ((differences - differences.mean(axis=1, keepdims=True)) ** 2).sum()
    first = differences[0, 0]
    if spread == 0:
        t = 0.0 if first == 0 else float(np.copysign(np.inf, first))
    else:
        t = float(first / np.sqrt(spread / 5))
    return t, float(2 * stats.t.sf(abs(t), 5))


def delong_test(y_true, score_a, score_b):
    """DeLong's test that two ROC areas, measured on the same items, are equal.

    DeLong, DeLong and Clarke-Pearson, 1988, "Comparing the areas under two or
    more correlated receiver operating characteristic curves". ``y_true`` has
    two classes; the larger label is the positive one. Returns ``(z, p_value)``
    with z > 0 when the area of A is larger. The p-value is asymptotic and poor
    for a handful of items. If the estimated variance is 0 while the areas
    differ (a perfect score against a constant one) there is no valid p-value
    and the result is (nan, nan); two equal areas then give (0, 1). The
    variance of one area is s10 / m + s01 / n, the sample variances of the
    placement values of the m positives and n negatives; the covariance of the
    two areas has the same form. The placement values are computed with mid-ranks (Sun and Xu, 2014, "Fast
    implementation of DeLong's algorithm"), so ties count one half.
    """
    y, a, b = _paired(y_true, score_a, score_b)
    if not y.ndim == a.ndim == b.ndim == 1:
        raise ValueError("y_true and the scores must be 1-D")
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("y_true needs exactly two classes")
    positive = y == classes[1]
    m, n = int(positive.sum()), int((~positive).sum())
    if m < 2 or n < 2:
        raise ValueError("each class needs at least two items")
    areas, on_positive, on_negative = [], [], []
    for score in (a.astype(float), b.astype(float)):
        if np.isnan(score).any():
            raise ValueError("scores contain NaN")
        x, z = score[positive], score[~positive]
        both = stats.rankdata(np.concatenate([x, z]))
        v10 = (both[:m] - stats.rankdata(x)) / n
        v01 = 1 - (both[m:] - stats.rankdata(z)) / m
        areas.append(v10.mean())
        on_positive.append(v10)
        on_negative.append(v01)
    cov = np.cov(on_positive) / m + np.cov(on_negative) / n
    variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    gap = areas[0] - areas[1]
    if variance <= 1e-15:
        if abs(gap) >= 1e-12:
            return float("nan"), float("nan")
        z = 0.0
    else:
        z = float(gap / np.sqrt(variance))
    return z, float(2 * stats.norm.sf(abs(z)))
