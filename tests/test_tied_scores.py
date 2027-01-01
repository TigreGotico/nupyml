"""Ranking and threshold metrics on equal scores and on several queries."""
from itertools import permutations

import numpy as np
import pytest
import sklearn.metrics as skm
from sklearn.calibration import calibration_curve as sk_calibration_curve

from nupyml import metrics as m
from nupyml.ranking import (average_precision, mean_average_precision, mean_reciprocal_rank,
                            ndcg_at_k, ndcg_from_scores)

LOG = np.log2(np.arange(2, 40))


def _table(seed, levels=3):
    """Relevances and scores of a few queries; few score levels give many ties."""
    rng = np.random.RandomState(seed)
    rows, items = rng.randint(1, 5), rng.randint(2, 7)
    scores = rng.randint(0, levels, (rows, items)) if levels else rng.normal(size=(rows, items))
    return rng.randint(0, 4, (rows, items)).astype(float), scores.astype(float)


def _mean_over_orders(relevance, score, k):
    """The DCG averaged over each permutation that sorts the scores."""
    values = []
    for order in map(list, permutations(range(len(score)))):
        if (np.diff(score[order]) <= 0).all():
            gains = relevance[order][:k]
            values.append(np.sum(gains / LOG[:len(gains)]))
    return np.mean(values)


@pytest.mark.parametrize("k", [None, 1, 2, 5, 30])
@pytest.mark.parametrize("seed", range(12))
def test_dcg_is_the_mean_over_all_orders_of_equal_scores(seed, k):
    relevance, score = _table(seed)
    rows = [_mean_over_orders(r, s, k) for r, s in zip(relevance, score)]
    assert m.dcg_score(relevance, score, k=k) == pytest.approx(np.mean(rows))
    ideal = [np.sum(np.sort(r)[::-1][:k] / LOG[:len(r[:k])]) for r in relevance]
    each = [row / best if best else 0.0 for row, best in zip(rows, ideal)]
    assert m.ndcg_score(relevance, score, k=k) == pytest.approx(np.mean(each))
    assert ndcg_from_scores(score[0], relevance[0], k) == pytest.approx(each[0])


@pytest.mark.parametrize("levels", [1, 3, None], ids=["constant", "tied", "distinct"])
@pytest.mark.parametrize("k", [None, 1, 3, 30])
@pytest.mark.parametrize("ours,theirs", [(m.dcg_score, skm.dcg_score),
                                         (m.ndcg_score, skm.ndcg_score)], ids=["dcg", "ndcg"])
def test_dcg_and_ndcg_equal_scikit_learn(ours, theirs, k, levels):
    for seed in range(40):
        relevance, score = _table(seed, levels)
        assert ours(relevance, score, k=k) == pytest.approx(theirs(relevance, score, k=k))
        if levels is None:
            assert ours(relevance, score, k=k, ignore_ties=True) == pytest.approx(
                theirs(relevance, score, k=k, ignore_ties=True))


def test_each_query_has_the_same_weight_in_ndcg():
    relevance, score = [[100, 0], [0, 1]], [[2, 1], [2, 1]]
    assert m.ndcg_score(relevance, score) == pytest.approx((1 + 1 / np.log2(3)) / 2)
    # a query with no relevant item gives 0 and counts in the mean
    assert m.ndcg_score([[1, 0], [0, 0]], score) == pytest.approx(0.5)
    assert m.ndcg_score([[2], [0]], [[5], [5]]) == 0.5       # one item in each row


def test_a_constant_score_gets_the_ndcg_of_a_random_order():
    for relevance in ([3, 0, 0], [0, 3, 0], [0, 0, 3]):
        assert m.ndcg_score([relevance], [[1, 1, 1]], k=1) == pytest.approx(1 / 3)
        assert ndcg_from_scores([1, 1, 1], relevance, 1) == pytest.approx(1 / 3)


def test_scores_that_differ_in_the_last_bit_are_not_equal():
    assert m.dcg_score([[0, 1]], [[1.0, 1.0 + 2 ** -52]], k=1) == 1.0


def test_ignore_ties_keeps_the_order_of_the_columns():
    assert m.dcg_score([[3, 0, 5]], [[1, 1, 1]], k=1, ignore_ties=True) == 3.0
    assert m.ndcg_score([[3, 0, 5]], [[1, 1, 1]], k=1, ignore_ties=True) == 0.6
    # 40 columns: numpy sorts short rows in a stable way without a request
    relevance = np.random.RandomState(0).randint(0, 4, 40)
    assert m.dcg_score([relevance], [np.arange(40) % 2], ignore_ties=True) == pytest.approx(
        np.sum(np.r_[relevance[1::2], relevance[::2]] / np.log2(np.arange(2, 42))))


def test_an_item_with_a_score_of_minus_infinity_comes_last():
    score = [-np.inf, 2.0, -np.inf, 1.0]
    expected = m.ndcg_score([[3, 1, 0, 2]], [[-9.0, 2.0, -9.0, 1.0]])
    assert m.ndcg_score([[3, 1, 0, 2]], [score]) == expected
    assert ndcg_from_scores(score, [3, 1, 0, 2]) == expected


@pytest.mark.parametrize("call", [
    lambda: m.ndcg_score([[1, -1]], [[2, 1]]),
    lambda: ndcg_at_k([1, -1]),
    lambda: ndcg_from_scores([2, 1], [1, -1]),
], ids=["ndcg_score", "ndcg_at_k", "ndcg_from_scores"])
def test_ndcg_refuses_a_negative_relevance(call):
    with pytest.raises(ValueError, match="NDCG needs a relevance of 0 or more"):
        call()
    assert m.dcg_score([[1, -1]], [[2, 1]]) == pytest.approx(1 - 1 / np.log2(3))


def test_dcg_refuses_nan_and_different_shapes():
    with pytest.raises(ValueError, match="contains NaN"):
        m.dcg_score([[1, 0]], [[np.nan, 1]])
    with pytest.raises(ValueError, match="contains NaN"):
        m.dcg_score([[1, np.nan]], [[2, 1]])
    with pytest.raises(ValueError, match="contains NaN"):
        m.ndcg_score([[1, np.nan]], [[2, 1]])
    with pytest.raises(ValueError, match="need the same shape"):
        ndcg_from_scores([1, 2, 3], [1, 0])


@pytest.mark.parametrize("levels", [1, 2, 4, None])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("n_classes", [4, 25])
def test_top_k_accuracy_takes_the_last_of_equal_classes(levels, k, n_classes):
    rng = np.random.RandomState(0)
    for _ in range(20):
        y = rng.randint(0, n_classes, 60)
        shape = (60, n_classes)
        score = rng.randint(0, levels, shape) / 10 if levels else rng.normal(size=shape)
        assert m.top_k_accuracy_score(y, score, k=k, labels=np.arange(n_classes)) == \
            pytest.approx(skm.top_k_accuracy_score(y, score, k=k, labels=np.arange(n_classes)))


def test_top_k_accuracy_refuses_nan():
    # a sort puts NaN after each number, so it would be the best class
    with pytest.raises(ValueError, match="contains NaN"):
        m.top_k_accuracy_score([0, 1], [[np.nan, 1.0], [0.0, 1.0]], k=1)


def test_a_best_order_never_exceeds_one():
    rng = np.random.RandomState(0)
    for _ in range(300):
        relevance = np.r_[1, rng.randint(0, 4, rng.randint(1, 40))].astype(float)
        rank = np.argsort(np.argsort(-relevance, kind="stable"))
        assert m.ndcg_score(relevance, -rank) == 1.0            # no equal scores
        assert 1 - 1e-12 < m.ndcg_score(relevance, relevance) <= 1.0


@pytest.mark.parametrize("ours,theirs", [
    (m.roc_auc_score, skm.roc_auc_score), (m.average_precision_score, skm.average_precision_score),
    (m.brier_score_loss, skm.brier_score_loss)], ids=["roc_auc", "average_precision", "brier"])
@pytest.mark.parametrize("levels", [1, 3, None])
def test_binary_metrics_do_not_depend_on_the_order_of_equal_scores(ours, theirs, levels):
    rng = np.random.RandomState(0)
    for _ in range(40):
        y = rng.permutation(np.r_[0, 1, rng.randint(0, 2, 15)])
        score = rng.randint(0, levels, 17) / 4 if levels else rng.uniform(size=17)
        order = rng.permutation(17)
        assert ours(y, score) == pytest.approx(theirs(y, score))
        assert ours(y[order], score[order]) == pytest.approx(ours(y, score))


def test_a_constant_detector_has_an_equal_error_rate_of_one_half():
    assert m.equal_error_rate([0, 0, 0, 1], [2.0, 2.0, 2.0, 2.0]) == pytest.approx(0.5)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_calibration_curve_puts_an_edge_in_the_lower_bin(strategy):
    rng = np.random.RandomState(0)
    for n_bins in range(1, 12):
        for levels in (1, 3, 11, None):
            # with 22 rows some quantiles are a prediction itself
            y = np.r_[0, 1, rng.randint(0, 2, 20)]
            p = rng.randint(0, levels, 22) / 10 if levels else rng.uniform(size=22)
            ours = m.calibration_curve(y, p, n_bins=n_bins, strategy=strategy)
            np.testing.assert_allclose(
                ours, sk_calibration_curve(y, p, n_bins=n_bins, strategy=strategy))
            assert ours[0].size > 0


def test_the_mean_over_queries_gives_each_query_the_same_weight():
    lists = [[1, 0, 1, 0, 0, 1], [0, 1], [0, 0, 0]]
    assert average_precision(lists[0]) == pytest.approx((1 + 2 / 3 + 3 / 6) / 3)
    assert mean_average_precision(lists) == pytest.approx(((1 + 2 / 3 + 1 / 2) / 3 + 1 / 2 + 0) / 3)
    assert mean_reciprocal_rank(lists) == pytest.approx((1 + 1 / 2 + 0) / 3)
