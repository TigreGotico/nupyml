"""Confident learning: hand-worked cases, known label flips, stored cleanlab output."""
import numpy as np
import pytest

from nupyml.linear_model import LogisticRegression
from nupyml.model_selection import StratifiedKFold
from nupyml.semi_supervised import (
    confident_joint, find_label_issues, label_noise_joint, label_quality_margin,
)

METHODS = ("confident_joint", "argmax", "prune_by_class",
           "prune_by_noise_rate", "both")

# Rows 0-4 carry label 0. Their self-confidences are .9 .7 .1 .05 .08, so
# t_0 = 1.83 / 5 = .366, and t_1 = t_2 = .8. Rows 0 and 1 count as 0, row 2 as
# 1, row 3 as 2, and row 4 reaches no threshold.
Y = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2])
P = np.array([
    [.90, .05, .05],
    [.70, .20, .10],
    [.10, .85, .05],
    [.05, .10, .85],
    [.08, .46, .46],
    [.10, .80, .10],
    [.10, .80, .10],
    [.10, .10, .80],
    [.10, .10, .80],
])


def test_joint_matches_hand_count():
    assert confident_joint(Y, P).tolist() == [[2, 1, 1], [0, 2, 0], [0, 0, 2]]
    # Row 0 holds 4 counted rows of 5, so it is scaled by 5/4.
    expected = np.array([[2.5, 1.25, 1.25], [0, 2, 0], [0, 0, 2]]) / 9
    np.testing.assert_allclose(label_noise_joint(Y, P), expected)


@pytest.mark.parametrize("method, rows", [
    ("confident_joint", [2, 3]),
    ("argmax", [2, 3, 4]),
    # 2.5 errors in class 0 round to 2: the self-confidences .05 and .08.
    ("prune_by_class", [3, 4]),
    # One row for each pair (0, 1) and (0, 2), by margin.
    ("prune_by_noise_rate", [2, 3]),
    ("both", [3]),
])
def test_each_method_on_the_hand_case(method, rows):
    assert np.flatnonzero(find_label_issues(Y, P, method)).tolist() == rows


def test_quality_margin():
    np.testing.assert_allclose(
        label_quality_margin(Y, P),
        [.85, .5, -.75, -.8, -.38, .7, .7, .7, .7])


def test_collision_takes_the_largest_of_all_classes():
    # Row 0 reaches t_0 = .25 and t_1 = .3 but not t_2 = .9. Algorithm 1 takes
    # the argmax over all classes, which is 2.
    y = np.array([0, 1, 2])
    p = np.array([[.25, .30, .45], [.60, .30, .10], [.05, .05, .90]])
    assert confident_joint(y, p)[0].tolist() == [0, 0, 1]


@pytest.mark.parametrize("value", [[1 / 3] * 3, [.1, .1, .8], [.5, .5]])
def test_a_model_without_information_is_consistent(value):
    # Equal rows: the mean of equal numbers must not round above them.
    y = np.arange(3 * len(value)) % len(value)
    p = np.tile(value, (len(y), 1))
    joint = confident_joint(y, p)
    assert (joint.sum(axis=1) == 3).all()
    if len(set(value)) == 1:
        for method in METHODS:
            assert not find_label_issues(y, p, method).any()


def test_a_probability_equal_to_the_class_mean_reaches_it():
    # t_0 = 2 / 25 and t_1 = (4 + 4 + 4 + 3 + 4 + 5) / 30 = .8. In this row
    # order the float mean of class 1 is .8000000000000002. Rows 1, 3, 5 and 7
    # reach both thresholds, so they go to their largest class, 1.
    y = np.array([0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1])
    p = np.array([[1, 4], [1, 4], [0, 5], [1, 4], [0, 5], [1, 4],
                  [2, 3], [1, 4], [0, 5], [1, 4], [0, 5]]) / 5
    assert confident_joint(y, p).tolist() == [[0, 5], [1, 5]]
    assert np.flatnonzero(find_label_issues(y, p)).tolist() == [0, 2, 4, 6, 8, 9]
    for seed in range(20):
        order = np.random.RandomState(seed).permutation(len(y))
        assert confident_joint(y[order], p[order]).tolist() == [[0, 5], [1, 5]]


# Class 0 has `to_1` rows that reach only t_1, `to_0` rows that reach only t_0
# and `to_none` rows that reach no threshold, in this row order. Its estimated
# number of errors is to_1 * (to_1 + to_0 + to_none) / (to_1 + to_0).
@pytest.mark.parametrize("to_1, to_0, to_none, rows", [
    # 17 * 42 / 28 = 25.5, to the even 26; 17 / 28 * 42 is 25.499999999999996.
    # The 9 rows after the 17 come from 14 rows with equal scores, in row order.
    (17, 11, 14, list(range(17)) + list(range(28, 37))),
    # 2 * 5 / 4 = 2.5, to the even 2.
    (2, 2, 1, [0, 1]),
    # 1 * 7 / 4 = 1.75, to 2.
    (1, 3, 3, [0, 4]),
])
def test_pruning_counts_round_half_to_even_and_ties_keep_row_order(to_1, to_0, to_none, rows):
    y = np.array([0] * (to_1 + to_0 + to_none) + [1] * 4)
    p = np.array([[.05, .95]] * to_1 + [[.9, .1]] * to_0 + [[.3, .7]] * to_none
                 + [[.1, .9]] * 4)
    assert confident_joint(y, p).tolist() == [[to_0, to_1], [0, 4]]
    for method in ("prune_by_class", "prune_by_noise_rate", "both"):
        assert np.flatnonzero(find_label_issues(y, p, method)).tolist() == rows


def test_class_count_of_one_half_from_three_parts_is_exact():
    # Class 0 has 29 rows and 14 are counted: 1, 2 and 4 go to classes 1, 2
    # and 3. Its errors are 7 * 29 / 14 = 14.5, to the even 14. The float sum
    # of the three parts is 14.500000000000002. t_0 = 10.26 / 29 = .354.
    away = [[.02, .94, .02, .02]] + [[.02, .02, .94, .02]] * 2 + [[.02, .02, .02, .94]] * 4
    p = np.array(away + [[.91, .03, .03, .03]] * 7 + [[.25] * 4] * 15
                 + [away[0]] * 3 + [away[1]] * 3 + [away[3]] * 3)
    y = np.array([0] * 29 + [1] * 3 + [2] * 3 + [3] * 3)
    assert confident_joint(y, p)[0].tolist() == [7, 1, 2, 4]
    found = np.flatnonzero(find_label_issues(y, p, "prune_by_class")).tolist()
    assert found == list(range(7)) + list(range(14, 21))


def test_certain_probabilities_find_exactly_the_flips():
    true = np.arange(60) % 3
    y = true.copy()
    flips = [1, 8, 15, 22, 30]
    y[flips] = (y[flips] + 1) % 3
    p = np.eye(3)[true]
    for method in METHODS:
        assert np.flatnonzero(find_label_issues(y, p, method)).tolist() == flips
    truth = np.zeros((3, 3))
    np.add.at(truth, (y, true), 1 / 60)
    np.testing.assert_allclose(label_noise_joint(y, p), truth)


def test_known_flips_with_cross_validated_probabilities():
    rng = np.random.RandomState(0)
    true = np.arange(300) % 3
    X = np.array([[0, 0], [5, 0], [0, 5]])[true] + rng.standard_normal((300, 2))
    y = true.copy()
    flips = rng.choice(300, 30, replace=False)
    y[flips] = (y[flips] + 1) % 3
    proba = np.empty((300, 3))
    for train, test in StratifiedKFold(5).split(X, y):
        model = LogisticRegression().fit(X[train], y[train])
        proba[test] = model.predict_proba(X[test])
    for method in METHODS:
        found = find_label_issues(y, proba, method)
        hits = found[flips].sum()
        assert hits / found.sum() > 0.7, method
        assert hits / len(flips) > 0.75, method


# cleanlab 2.9.0 on the 30 rows below: compute_confident_joint(calibrate=False)
# and find_label_issues(filter_by=..., min_examples_per_class=1, n_jobs=1).
CL_Y = [0, 2, 2, 0, 1, 0, 0, 1, 2, 1, 1, 2, 0, 1, 0,
        0, 1, 0, 0, 1, 2, 0, 2, 2, 0, 1, 2, 0, 1, 2]
CL_P = [
    [.97, .01, .02], [.07, .93, 0], [.12, .04, .84], [.85, .03, .12],
    [.08, .86, .06], [.06, .2, .74], [.98, .02, 0], [.04, .95, .01],
    [.31, .01, .68], [.65, .18, .17], [.04, .95, .01], [.01, .03, .96],
    [.94, .05, .01], [.09, .88, .03], [.01, .36, .63], [.84, .02, .14],
    [.01, .96, .03], [.18, .07, .75], [.88, .07, .05], [.11, .84, .05],
    [.05, .07, .88], [.66, .22, .12], [.01, .98, .01], [.04, .08, .88],
    [.97, 0, .03], [.05, .89, .06], [.09, .13, .78], [.96, .03, .01],
    [.03, .95, .02], [.01, .01, .98],
]


def test_matches_cleanlab_counts():
    assert confident_joint(CL_Y, CL_P).tolist() == [[8, 0, 2], [0, 8, 0], [0, 2, 7]]


@pytest.mark.parametrize("method, rows", [
    ("confident_joint", [1, 5, 17, 22]),
    ("argmax", [1, 5, 9, 14, 17, 22]),
    ("prune_by_class", [1, 5, 14, 22]),
    ("prune_by_noise_rate", [1, 5, 14, 22]),
    ("both", [1, 5, 14, 22]),
])
def test_matches_cleanlab_issues(method, rows):
    assert np.flatnonzero(find_label_issues(CL_Y, CL_P, method)).tolist() == rows


def test_labels_of_any_type_and_row_order():
    names = np.array(["bye", "hello", "stop"])[Y]
    order = np.random.RandomState(1).permutation(len(Y))
    for method in METHODS:
        expected = find_label_issues(Y, P, method)
        np.testing.assert_array_equal(find_label_issues(names, P, method), expected)
        np.testing.assert_array_equal(
            find_label_issues(Y[order], P[order], method), expected[order])


def test_float32_probabilities_are_accepted():
    logits = np.random.RandomState(2).standard_normal((50, 40)).astype(np.float32)
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    assert find_label_issues(np.arange(50) % 40, p).shape == (50,)


@pytest.mark.parametrize("y, p, message", [
    ([], np.empty((0, 2)), "empty"),
    ([0], [[.5, .5]], "one column for each"),
    ([0, 0], [[1.], [1.]], "one column for each"),
    ([0, 1], [[.5, .3, .2]] * 2, "one column for each"),
    ([0, 1, 1], [[.5, .5]] * 2, "rows"),
    ([0, 1], [.5, .5], "2D"),
    ([[0, 1], [1, 0]], [[.5, .5]] * 2, "1d"),
    ([0, 1], [[np.nan, 1.], [.5, .5]], "NaN"),
    ([0., np.nan], [[.5, .5]] * 2, "NaN"),
    ([0, 1], [[.5, .6], [.5, .5]], "sum to 1"),
    ([0, 1], [[1.5, -.5], [.5, .5]], "sum to 1"),
])
@pytest.mark.parametrize("function", [
    confident_joint, label_noise_joint, label_quality_margin, find_label_issues,
])
def test_bad_input_raises(function, y, p, message):
    with pytest.raises(ValueError, match=message):
        function(y, p)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="method must be one of"):
        find_label_issues(Y, P, "prune")
