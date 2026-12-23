"""The label values of the group-fairness metrics, and ``pos_label``.

The expected values come from a count over the rows in plain Python.
"""
from decimal import Decimal

import numpy as np
import pytest

from nupyml.fairness import (selection_rate, demographic_parity_difference,
                             disparate_impact_ratio,
                             equal_opportunity_difference,
                             equalized_odds_difference,
                             predictive_parity_difference)

PRED_ONLY = (demographic_parity_difference, disparate_impact_ratio)
WITH_TRUTH = (equal_opportunity_difference, equalized_odds_difference,
              predictive_parity_difference)

GROUP = ["a"] * 4 + ["b"] * 4
Y_TRUE = [1, 1, 0, 0, 1, 1, 0, 0]
Y_PRED = [1, 1, 1, 1, 0, 0, 0, 1]
TABLE = {selection_rate: {"a": 1.0, "b": 0.25},
         demographic_parity_difference: 0.75,
         disparate_impact_ratio: 0.25,
         equal_opportunity_difference: 1.0,
         equalized_odds_difference: 1.0,
         predictive_parity_difference: 0.5}


def _call(metric, y_true, y_pred, s, **kwargs):
    if metric in WITH_TRUTH:
        return metric(y_true, y_pred, s, **kwargs)
    return metric(y_pred, s, **kwargs)


def _count(y_true, y_pred, s, positive):
    """The six metrics, counted row by row."""
    def share(rows, hit):
        return sum(map(hit, rows)) / len(rows) if rows else 0.0

    rows = list(zip(y_true, y_pred, s))
    sel, tpr, fpr, prec = {}, [], [], []
    for g in sorted(set(s)):
        mine = [(t == positive, p == positive) for t, p, k in rows if k == g]
        sel[g] = share(mine, lambda r: r[1])
        tpr.append(share([r for r in mine if r[0]], lambda r: r[1]))
        fpr.append(share([r for r in mine if not r[0]], lambda r: r[1]))
        prec.append(share([r for r in mine if r[1]], lambda r: r[0]))
    rates = list(sel.values())

    def gap(v):
        return max(v) - min(v)

    return {selection_rate: sel,
            demographic_parity_difference: gap(rates),
            disparate_impact_ratio: (min(rates) / max(rates)
                                     if max(rates) > 0 else 1.0),
            equal_opportunity_difference: gap(tpr),
            equalized_odds_difference: max(gap(tpr), gap(fpr)),
            predictive_parity_difference: gap(prec)}


def test_count_gives_the_table():
    assert _count(Y_TRUE, Y_PRED, GROUP, 1) == TABLE


@pytest.mark.parametrize("metric", TABLE)
@pytest.mark.parametrize("neg, pos, kwargs", [
    (0, 1, {}),
    (False, True, {}),
    (-1, 1, {}),
    (3, 7, {"pos_label": 7}),
    ("no", "yes", {"pos_label": "yes"}),
    (2.5, 7.5, {"pos_label": 7.5}),
], ids=["0-1", "bool", "minus1-1", "3-7", "no-yes", "floats"])
def test_table(metric, neg, pos, kwargs):
    y_true = np.array([pos if v else neg for v in Y_TRUE])
    y_pred = np.array([pos if v else neg for v in Y_PRED])
    assert _call(metric, y_true, y_pred, np.array(GROUP), **kwargs) == TABLE[metric]


def test_minus_one_is_a_negative_for_the_false_positive_rate():
    # one positive and three negatives in each group, the positive is found;
    # group a selects all its negatives, group b none
    s = ["a"] * 4 + ["b"] * 4
    y_true = [1, -1, -1, -1, 1, -1, -1, -1]
    y_pred = [1, 1, 1, 1, 1, -1, -1, -1]
    assert equalized_odds_difference(y_true, y_pred, s) == 1.0


@pytest.mark.parametrize("metric", TABLE)
@pytest.mark.parametrize("neg, pos", [(3, 7), ("no", "yes"), (2.5, 7.5), (1, 2)])
def test_other_labels_need_pos_label(metric, neg, pos):
    y_true = [pos if v else neg for v in Y_TRUE]
    y_pred = [pos if v else neg for v in Y_PRED]
    with pytest.raises(ValueError, match="pos_label") as error:
        _call(metric, y_true, y_pred, GROUP)
    assert repr(neg) in str(error.value) and repr(pos) in str(error.value)


@pytest.mark.parametrize("metric", TABLE)
def test_minus_one_and_zero_together_need_pos_label(metric):
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, [1, 0, -1, 1] * 2, [1, 0, -1, 1] * 2, GROUP)


@pytest.mark.parametrize("metric", WITH_TRUTH)
def test_y_true_counts_for_the_label_check(metric):
    with pytest.raises(ValueError, match="pos_label"):
        metric([3, 3, 1, 1] * 2, Y_PRED, GROUP)


@pytest.mark.parametrize("seed", range(40))
def test_any_label_pair_gives_the_values_of_0_and_1(seed):
    rng = np.random.RandomState(seed)
    pairs = [(3, 7), (7, 3), ("no", "yes"), ("yes", "no"), (2.5, 7.5),
             (1, 0), (-1, 0), (1, -1), ("", "x")]
    neg, pos = pairs[seed % len(pairs)]
    n = rng.randint(1, 60)
    s = rng.randint(0, 3, n).tolist()
    y_true, y_pred = rng.randint(0, 2, (2, n)).tolist()
    expected = _count(y_true, y_pred, s, 1)
    mapped_true = np.array([pos if v else neg for v in y_true])
    mapped_pred = np.array([pos if v else neg for v in y_pred])
    for metric in TABLE:
        assert _call(metric, y_true, y_pred, s) == expected[metric]
        assert _call(metric, mapped_true, mapped_pred, s,
                     pos_label=pos) == expected[metric]


@pytest.mark.parametrize("seed", range(10))
def test_three_labels_are_one_against_the_rest(seed):
    rng = np.random.RandomState(seed)
    s = rng.randint(0, 2, 50).tolist()
    labels = np.array(["low", "mid", "high"])
    y_true = labels[rng.randint(0, 3, 50)]
    y_pred = labels[rng.randint(0, 3, 50)]
    for positive in labels:
        expected = _count(y_true.tolist(), y_pred.tolist(), s, positive)
        for metric in TABLE:
            assert _call(metric, y_true, y_pred, s,
                         pos_label=positive) == expected[metric]


@pytest.mark.parametrize("wrap", [list, tuple, np.array,
                                  lambda v: np.array(v, dtype=object)],
                         ids=["list", "tuple", "str-array", "object-array"])
def test_containers(wrap):
    y_true = wrap(["yes" if v else "no" for v in Y_TRUE])
    y_pred = wrap(["yes" if v else "no" for v in Y_PRED])
    for metric in TABLE:
        assert _call(metric, y_true, y_pred, GROUP,
                     pos_label="yes") == TABLE[metric]
        with pytest.raises(ValueError, match="pos_label"):
            _call(metric, y_true, y_pred, GROUP)


@pytest.mark.parametrize("metric", TABLE)
@pytest.mark.parametrize("neg, pos, wrong", [
    (0, 1, "1"), (3, 7, "7"), ("0", "1", 1), ("no", "yes", True),
])
def test_pos_label_of_another_type_is_an_error(metric, neg, pos, wrong):
    y_true = np.array([pos if v else neg for v in Y_TRUE])
    y_pred = np.array([pos if v else neg for v in Y_PRED])
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, y_true, y_pred, GROUP, pos_label=wrong)


@pytest.mark.parametrize("metric", WITH_TRUTH)
def test_each_array_is_checked_against_the_type_of_pos_label(metric):
    with pytest.raises(ValueError, match="pos_label"):
        metric(["yes", "no"] * 4, Y_PRED, GROUP, pos_label="yes")


def test_a_pos_label_that_no_row_holds():
    # a model, and a data set, can have no positive row
    none = ["no"] * 8
    assert selection_rate(none, GROUP, pos_label="yes") == {"a": 0.0, "b": 0.0}
    assert demographic_parity_difference(none, GROUP, pos_label="yes") == 0.0
    assert disparate_impact_ratio(none, GROUP, pos_label="yes") == 1.0
    for metric in WITH_TRUTH:
        assert metric(none, none, GROUP, pos_label="yes") == 0.0


@pytest.mark.parametrize("metric", TABLE)
@pytest.mark.parametrize("neg, pos, absent", [
    (3, 7, 77), (3, 7, 1), (0, 1, 2), ("no", "yes", "Yes"), (2.5, 7.5, 7),
    (0.0, 1.0, float("nan")),
])
def test_a_pos_label_that_is_not_one_of_two_labels_is_an_error(metric, neg, pos, absent):
    # group a is selected 4 times of 4 and group b 1 time of 4: not parity
    y_true = np.array([pos if v else neg for v in Y_TRUE])
    y_pred = np.array([pos if v else neg for v in Y_PRED])
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, y_true, y_pred, GROUP, pos_label=absent)


@pytest.mark.parametrize("metric", WITH_TRUTH)
def test_y_pred_counts_for_the_label_check(metric):
    scores = [0.9 if v else 0.3 for v in Y_PRED]
    with pytest.raises(ValueError, match="pos_label"):
        metric(Y_TRUE, scores, GROUP)
    with pytest.raises(ValueError, match="pos_label"):
        metric(Y_TRUE, [2 * v for v in Y_PRED], GROUP)


@pytest.mark.parametrize("value, rate", [(0, 0.0), (-1, 0.0), (1, 1.0),
                                         (False, 0.0), (True, 1.0)])
def test_one_label_with_no_pos_label_reads_1_as_positive(value, rate):
    assert selection_rate([value] * 8, GROUP) == {"a": rate, "b": rate}


@pytest.mark.parametrize("metric", TABLE)
def test_bytes_labels(metric):
    y_true = np.array([b"yes" if v else b"no" for v in Y_TRUE])
    y_pred = np.array([b"yes" if v else b"no" for v in Y_PRED])
    assert _call(metric, y_true, y_pred, GROUP, pos_label=b"yes") == TABLE[metric]
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, y_true, y_pred, GROUP, pos_label="yes")
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, Y_TRUE, Y_PRED, GROUP, pos_label=b"1")
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, ["yes"] * 8, ["yes"] * 8, GROUP, pos_label=b"yes")
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, [1] * 8, [1] * 8, GROUP, pos_label=b"1")


def test_the_message_names_nan_one_time():
    with pytest.raises(ValueError, match="pos_label") as error:
        selection_rate([0.0, 1.0, float("nan"), float("nan")] * 2, GROUP)
    assert str(error.value).count("nan") == 1


def test_no_row_and_a_string_pos_label():
    assert selection_rate([], [], pos_label="yes") == {}


@pytest.mark.parametrize("shape", [
    lambda v: np.array(v),
    lambda v: np.array(v).reshape(-1, 1),
    lambda v: [[x] for x in v],
], ids=["flat", "column", "nested-list"])
@pytest.mark.parametrize("metric", TABLE)
def test_column_vectors_give_the_table(metric, shape):
    assert _call(metric, shape(Y_TRUE), shape(Y_PRED), GROUP) == TABLE[metric]


@pytest.mark.parametrize("metric", WITH_TRUTH)
def test_the_two_arrays_count_together_for_an_absent_pos_label(metric):
    # y_true holds the positive label and the model never gives it:
    # the true-positive rate and the precision are 0 in each group
    y_true = ["hi", "hi", "lo", "mid", "hi", "lo", "mid", "mid"]
    y_pred = ["mid", "mid", "mid", "mid", "lo", "lo", "lo", "mid"]
    assert metric(y_true, y_pred, GROUP, pos_label="hi") == 0.0
    # one label in each array, two in all, and no row holds pos_label
    with pytest.raises(ValueError, match="pos_label"):
        metric(["no"] * 8, ["nope"] * 8, GROUP, pos_label="yes")


@pytest.mark.parametrize("nan", [np.nan, float("nan")], ids=["np.nan", "float-nan"])
def test_several_nan_are_one_label(nan):
    # data of one label that is not the positive one: each row is negative
    only_nan = [nan] * 4 + [float("nan")] * 4
    assert selection_rate(only_nan, GROUP, pos_label=1) == {"a": 0.0, "b": 0.0}
    assert demographic_parity_difference(only_nan, GROUP, pos_label=1) == 0.0
    assert disparate_impact_ratio(only_nan, GROUP, pos_label=1) == 1.0
    for metric in WITH_TRUTH:
        assert metric(only_nan, only_nan, GROUP, pos_label=1) == 0.0


@pytest.mark.parametrize("metric", TABLE)
def test_only_nan_needs_pos_label(metric):
    with pytest.raises(ValueError, match="pass pos_label"):
        _call(metric, [np.nan] * 8, [np.nan] * 8, GROUP)


@pytest.mark.parametrize("metric", TABLE)
def test_nan_as_pos_label_is_not_found_beside_another_label(metric):
    labels = [1.0, np.nan] * 4
    with pytest.raises(ValueError, match="pos_label"):
        _call(metric, labels, labels, GROUP, pos_label=np.nan)


@pytest.mark.parametrize("metric", TABLE)
@pytest.mark.parametrize("pos_label", [[1], np.array([1]), np.array(1)],
                         ids=["list", "array", "0d-array"])
@pytest.mark.parametrize("labels", [Y_PRED, [0] * 8], ids=["two", "one"])
def test_pos_label_is_one_value(metric, pos_label, labels):
    with pytest.raises(ValueError, match="pos_label is one value"):
        _call(metric, labels, labels, GROUP, pos_label=pos_label)


@pytest.mark.parametrize("metric", TABLE)
@pytest.mark.parametrize("nan", [float("nan"), np.float32("nan"), Decimal("NaN")],
                         ids=["float", "float32", "Decimal"])
@pytest.mark.parametrize("other", [np.nan, 0.0], ids=["one-label", "two-labels"])
def test_pos_label_must_not_be_nan(metric, nan, other):
    labels = [np.nan, other] * 4
    with pytest.raises(ValueError, match="pos_label must not be NaN"):
        _call(metric, labels, labels, GROUP, pos_label=nan)


@pytest.mark.parametrize("make", [np.float32, Decimal], ids=["float32", "Decimal"])
def test_each_kind_of_nan_in_an_object_array_is_one_label(make):
    # a new object in each row
    only_nan = np.array([make("nan") for _ in range(8)], dtype=object)
    assert selection_rate(only_nan, GROUP, pos_label=1) == {"a": 0.0, "b": 0.0}
