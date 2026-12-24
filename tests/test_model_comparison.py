"""Tests that compare two models. McNemar values: statsmodels 0.15.0."""
from itertools import product

import numpy as np
import pytest
from scipy import sparse, stats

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


def _nan_metric(y, predicted):
    return float("nan")


@pytest.mark.parametrize("compare", [ns.approximate_randomisation_test,
                                     ns.paired_bootstrap_interval])
def test_metric_that_returns_nan_raises(compare):
    y, a, b = _outcomes(3, 2, 1, 1)
    with pytest.raises(ValueError, match="NaN"):
        compare(y, a, b, _nan_metric)


def test_five_by_two_nan_score_raises():
    X, y = np.zeros((20, 1)), np.tile([0, 1], 10)
    with pytest.raises(ValueError, match="NaN"):
        ns.five_by_two_cv(_Constant(), _Constant(), X, y,
                          scoring=lambda *_: float("nan"))


@pytest.mark.parametrize("compare", [ns.approximate_randomisation_test,
                                     ns.paired_bootstrap_interval])
def test_items_of_unequal_length(compare):
    def exact_match(gold, predicted):
        return np.mean([list(g) == list(p) for g, p in zip(gold, predicted)])

    gold = [["a"], ["b", "c"], ["d", "e", "f"]]
    a = [["a"], ["b", "c"], ["d"]]
    b = [["x"], ["b"], ["d", "e", "f"]]
    assert compare(gold, a, b, exact_match, random_state=0)[0] == \
        pytest.approx(1 / 3)


class _Sparse(_Constant):
    def predict(self, X):
        assert sparse.issparse(X)
        return np.full(X.shape[0], self.label)


@pytest.mark.parametrize("kind", [sparse.csr_array, sparse.csc_array])
def test_five_by_two_takes_sparse_data(kind):
    X, y = kind(np.eye(20)), np.tile([0, 1], 10)
    assert ns.five_by_two_cv(_Sparse(), _Sparse(), X, y,
                             random_state=0) == (0.0, 1.0)


def test_five_by_two_folds_are_stratified():
    seen = []

    class Record(_Constant):
        def fit(self, X, y):
            seen.append(np.bincount(y, minlength=2).tolist())
            return self

    X, y = np.zeros((20, 1)), np.repeat([0, 1], 10)
    ns.five_by_two_cv(Record(), Record(), X, y, random_state=0)
    assert seen == [[5, 5]] * 20


def test_mcnemar_correction_does_not_cross_zero():
    y, a, b = _outcomes(3, 1, 1, 0)
    assert ns.mcnemar(y, a, b, method="corrected") == (0.0, 1.0)


def test_paired_bootstrap_uses_the_same_rows_for_both():
    y, a, _ = _outcomes(6, 3, 2, 1)
    assert ns.paired_bootstrap_interval(y, a, a, accuracy_score,
                                        random_state=0) == (0.0, 0.0, 0.0)


def test_randomisation_counts_the_observed_split():
    y, a, b = _outcomes(0, 100, 0, 0)
    p = ns.approximate_randomisation_test(y, a, b, accuracy_score,
                                          n_resamples=99, random_state=0)[1]
    assert p == 0.01


def test_delong_without_variance():
    y = [0, 0, 1, 1]
    perfect, constant = [1, 2, 3, 4], [5, 5, 5, 5]
    assert np.isnan(ns.delong_test(y, perfect, constant)).all()
    assert ns.delong_test(y, constant, constant) == (0.0, 1.0)


def test_randomisation_counts_values_that_differ_by_rounding():
    # 30 of the 32 splits are at least as large as the observed one on paper
    a, b = [0.1, 0.1, 0.1, 0.2, 0.3], [0.3, 0.2, 0.3, 0.7, 0.1]
    p = ns.approximate_randomisation_test(np.zeros(5), a, b,
                                          lambda y, v: float(np.mean(v)),
                                          alternative="greater")[1]
    assert p == 30 / 32


@pytest.mark.parametrize("words", [1, 12])
def test_randomisation_with_one_system_of_equal_lengths(words):
    # sentence i has 1 + i % 4 words; A gets all right, B a fixed count of wrong ones
    gold = [list(range(1 + i % 4)) for i in range(12)]
    b = [[9] * words for _ in gold]

    def precision(y, predicted):
        hits = sum(len(set(t) & set(s)) for t, s in zip(y, predicted))
        return hits / sum(len(s) for s in predicted)

    # only no swap and all swaps give the two systems precisions 1 and 0 apart
    assert ns.approximate_randomisation_test(gold, gold, b, precision) == \
        (1.0, 2 / 2 ** 12)


def test_mcnemar_counts_whole_sequences():
    gold = [[1, 2], [3, 4], [5, 6]]
    two_wrong_in_one = [[0, 0], [3, 4], [5, 6]]
    assert ns.mcnemar(gold, gold, two_wrong_in_one) == (0.0, 1.0)


@pytest.mark.parametrize("method", ["exact", "corrected"])
def test_mcnemar_refuses_labels_and_predictions_of_different_shape(method):
    y, a, b = _outcomes(30, 12, 4, 5)
    for args in ((y, a[:, None], b[:, None]), (y, a, b[:, None]), (y, a[:, None], b),
                 (y[:, None], a, b)):
        with pytest.raises(ValueError, match="shape"):
            ns.mcnemar(*args, method=method)
    # columns on both sides are items of one value
    assert ns.mcnemar(y[:, None], a[:, None], b[:, None], method) == ns.mcnemar(y, a, b, method)


def test_mcnemar_counts_a_missing_sequence_as_wrong():
    gold = [[1, 2], [3, 4], [5, 6]]
    assert ns.mcnemar(gold, [None, [3, 4], None], gold) == (0.0, 0.5)


def test_delong_refuses_a_table_of_scores():
    y = [0, 0, 1, 1]
    with pytest.raises(ValueError, match="1-D"):
        ns.delong_test(y, np.ones((4, 2)), np.zeros((4, 2)))


def test_metric_that_returns_nan_for_some_swaps_raises():
    def metric(y, predicted):
        return float("nan") if predicted.sum() == 2 else float(predicted.sum())

    with pytest.raises(ValueError, match="NaN"):
        ns.approximate_randomisation_test(np.ones(4), np.ones(4), np.zeros(4),
                                          metric)
