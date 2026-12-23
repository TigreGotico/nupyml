"""Tests that compare two models. McNemar values: statsmodels 0.15.0."""
from itertools import product

import numpy as np
import pytest
from scipy import stats

from nupyml import stats as ns
from nupyml.base import BaseEstimator, ClassifierMixin
from nupyml.metrics import accuracy_score, roc_auc_score


def _outcomes(n11, n10, n01, n00):
    a = [1] * (n11 + n10) + [0] * (n01 + n00)
    b = [1] * n11 + [0] * n10 + [1] * n01 + [0] * n00
    return np.ones(len(a), int), np.array(a), np.array(b)


def test_mcnemar():
    y, a, b = _outcomes(30, 12, 4, 5)
    k, p = ns.mcnemar(y, a, b)
    assert k == 4 and p == pytest.approx(stats.binomtest(4, 16).pvalue)
    assert ns.mcnemar(y, a, b, method="corrected") == pytest.approx(
        (3.0625, 0.08011831372763419))
    y, a, b = _outcomes(3, 0, 0, 2)
    assert ns.mcnemar(y, a, b) == (0.0, 1.0)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_randomisation_enumerates_small_sets(alternative):
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1])
    a = np.array([1, 0, 1, 1, 0, 0, 0, 1])
    b = np.array([0, 0, 1, 0, 1, 0, 0, 1])
    observed, p = ns.approximate_randomisation_test(
        y, a, b, accuracy_score, alternative=alternative)
    # accuracy is a mean, so a swap flips the sign of one item difference
    gaps = (a == y).astype(int) - (b == y).astype(int)
    null = np.array([np.dot(s, gaps) / 8 for s in product([1, -1], repeat=8)])
    hits = {"two-sided": np.abs(null) >= abs(observed) - 1e-9,
            "greater": null >= observed - 1e-9,
            "less": null <= observed + 1e-9}[alternative]
    assert observed == pytest.approx(gaps.mean())
    assert p == pytest.approx(hits.mean())


def test_randomisation_sampled():
    y, a, b = _outcomes(60, 25, 8, 7)
    _, p = ns.approximate_randomisation_test(y, a, b, accuracy_score,
                                             random_state=0)
    assert p == pytest.approx(stats.binomtest(8, 33).pvalue, abs=0.003)


def test_paired_bootstrap_interval():
    y, a, b = _outcomes(600, 250, 80, 70)
    gap, low, high = ns.paired_bootstrap_interval(y, a, b, accuracy_score,
                                                  random_state=0)
    assert gap == pytest.approx(0.17)
    se = np.sqrt((0.33 - 0.17 ** 2) / 1000)
    assert low == pytest.approx(0.17 - 1.96 * se, abs=0.004)
    assert high == pytest.approx(0.17 + 1.96 * se, abs=0.004)


class _Constant(BaseEstimator, ClassifierMixin):
    def __init__(self, label=0):
        self.label = label

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.label)


def test_five_by_two_is_dietterichs_formula():
    scores_a = [.9, .8, .85, .7, .75, .8, .9, .95, .7, .72]
    scores_b = [.7, .75, .8, .72, .7, .6, .85, .8, .71, .7]
    feed = iter([s for pair in zip(scores_a, scores_b) for s in pair])
    X, y = np.zeros((20, 1)), np.tile([0, 1], 10)
    t, p = ns.five_by_two_cv(_Constant(), _Constant(), X, y,
                             scoring=lambda *_: next(feed), random_state=0)
    d = np.subtract(scores_a, scores_b).reshape(5, 2)
    s2 = ((d - d.mean(1, keepdims=True)) ** 2).sum(1)
    expected = d[0, 0] / np.sqrt(s2.mean())
    assert t == pytest.approx(expected)
    assert p == pytest.approx(2 * stats.t.sf(expected, 5))
    assert ns.five_by_two_cv(_Constant(), _Constant(), X, y,
                             random_state=0) == (0.0, 1.0)


def test_delong_is_the_pairwise_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    a = np.round(y + rng.normal(0, 1, 60), 1)
    b = np.round(0.5 * y + rng.normal(0, 1, 60), 1)

    def placements(score):
        pos, neg = score[y == 1], score[y == 0]
        wins = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg)
        return wins.mean(1), wins.mean(0)

    (p_a, n_a), (p_b, n_b) = placements(a), placements(b)
    var = (np.var(p_a - p_b, ddof=1) / len(p_a)
           + np.var(n_a - n_b, ddof=1) / len(n_a))
    z = (roc_auc_score(y, a) - roc_auc_score(y, b)) / np.sqrt(var)
    assert ns.delong_test(y, a, b) == pytest.approx(
        (z, 2 * stats.norm.sf(abs(z))))
    assert ns.delong_test(y, a, a) == (0.0, 1.0)
    with pytest.raises(ValueError):
        ns.delong_test(np.zeros(10), a[:10], b[:10])


def test_unequal_lengths_raise():
    with pytest.raises(ValueError):
        ns.mcnemar([1, 0], [1], [0, 1])
