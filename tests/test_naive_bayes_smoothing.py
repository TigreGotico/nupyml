"""Naive Bayes with no or very small smoothing, and on wide data.

The expected joint log likelihood comes from the definition: the prior times
one probability per feature, multiplied term by term, with ``0 * log 0 = 0``.
"""
import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import naive_bayes as sk_nb

import nupyml.naive_bayes as nb

def log(value):
    return math.log(value) if value > 0 else -math.inf


def joint_log_likelihood(name, X, y, weights, queries, alpha):
    classes = sorted(set(y))
    rows = range(len(X))
    d = len(X[0])
    weight = {c: sum(weights[i] for i in rows if y[i] == c) for c in classes}
    have = {c: [sum(weights[i] * X[i][j] for i in rows if y[i] == c)
                for j in range(d)] for c in classes}
    lack = {c: [sum(weights[i] * (1 - X[i][j]) for i in rows if y[i] == c)
                for j in range(d)] for c in classes}
    out = []
    for query in queries:
        scores = []
        for c in classes:
            if name == "BernoulliNB":
                score = log(weight[c] / sum(weight.values()))
                for j, x in enumerate(query):
                    count = have[c][j] if x else lack[c][j]
                    score += log((count + alpha) / (weight[c] + 2 * alpha))
            elif name == "MultinomialNB":
                score = log(weight[c] / sum(weight.values()))
                total = sum(have[c]) + d * alpha
                for j, x in enumerate(query):
                    if x:
                        score += x * log((have[c][j] + alpha) / total)
            else:                       # ComplementNB: minus the other classes
                other = [sum(have[o][j] for o in classes if o != c) + alpha
                         for j in range(d)]
                score = 0.0
                for j, x in enumerate(query):
                    if x:
                        score -= x * log(other[j] / sum(other))
            scores.append(score)
        out.append(scores)
    return np.array(out)


# class 0 has feature 0 in each row, class 1 never has it; feature 2 is in no row
X = [[1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0]]
Y = [0, 0, 0, 1, 1, 1]
QUERIES = [[0, 1, 0], [0, 0, 0], [1, 1, 0], [1, 0, 0], [0, 0, 1]]
# sums of these weights in two different orders differ by rounding
WEIGHTS = [0.1, 0.7, 0.3, 0.2, 0.9, 0.6]
CLASSES = ["BernoulliNB", "MultinomialNB", "ComplementNB"]


def fit(name, alpha, to_input, weights, partial):
    model = getattr(nb, name)(alpha=alpha)
    data, y = np.array(X, float), np.array(Y)
    if not partial:
        return model.fit(to_input(data), y, sample_weight=weights)
    for rows in ([0, 3, 4], [1, 2, 5]):
        model.partial_fit(to_input(data[rows]), y[rows], classes=[0, 1],
                          sample_weight=None if weights is None
                          else np.array(weights)[rows])
    return model


@pytest.mark.parametrize("alpha", [0, 1e-20, 1e-17, 1.0])
@pytest.mark.parametrize("name", CLASSES)
def test_likelihood_equals_the_definition(name, alpha):
    for to_input, weights, partial in itertools.product(
            [np.asarray, sp.csr_matrix, sp.csr_array], [None, WEIGHTS], [False, True]):
        model = fit(name, alpha, to_input, weights, partial)
        queries = to_input(np.array(QUERIES, float))
        expected = joint_log_likelihood(name, X, Y, weights or [1] * len(X),
                                        QUERIES, alpha)
        where = f"{to_input.__name__} {weights=} {partial=}"
        np.testing.assert_allclose(model._joint_log_likelihood(queries), expected,
                                   rtol=1e-12, atol=1e-12, err_msg=where)
        np.testing.assert_array_equal(model.predict(queries),
                                      expected.argmax(axis=1), err_msg=where)


@pytest.mark.parametrize("name", ["BernoulliNB", "MultinomialNB"])
def test_class_with_no_row_is_impossible_without_smoothing(name):
    model = getattr(nb, name)(alpha=0).partial_fit(
        [[1.0, 0.0], [0.0, 1.0]], [0, 1], classes=[0, 1, 2])
    for queries in ([[1.0, 0.0]], sp.csr_matrix([[1.0, 0.0]])):
        np.testing.assert_allclose(model.predict_proba(queries), [[1, 0, 0]])


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix])
def test_weight_below_the_rounding_of_the_class_weight_gives_no_nan(to_input):
    # feature 0 is 1 in each row but the last, and the last row has a weight
    # that does not change the class weight
    column = np.r_[np.ones(8), 0.0]
    X = to_input(np.tile(column, 2)[:, None])
    y = np.repeat([0, 1], 9)
    for seed in range(20):              # the two sums round apart for some seeds
        weights = np.tile(np.r_[np.random.RandomState(seed).rand(8), 1e-18], 2)
        model = nb.BernoulliNB(alpha=0).fit(X, y, sample_weight=weights)
        assert not np.isnan(model.predict_log_proba(to_input(np.ones((1, 1))))).any()
        assert not np.isnan(model._neg_log_prob).any(), seed


@pytest.mark.parametrize("weighted", [False, True], ids=["unit", "weighted"])
def test_bernoulli_on_wide_data_matches_scikit_learn(weighted):
    rng = np.random.RandomState(0)
    X = (rng.rand(90, 50_000) < 0.3).astype(float)
    y = np.arange(90) % 3
    weights = rng.rand(90) if weighted else None
    ours = nb.BernoulliNB().fit(X, y, sample_weight=weights)
    theirs = sk_nb.BernoulliNB().fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(ours.predict_log_proba(X),
                               theirs.predict_log_proba(X), rtol=0, atol=1e-10)


@pytest.mark.parametrize("to_sparse", [sp.csr_matrix, sp.csr_array])
@pytest.mark.parametrize("name", ["MultinomialNB", "ComplementNB"])
def test_a_cell_stored_as_3_and_minus_1_is_2(name, to_sparse):
    # cell (0, 0) is stored twice, as 3 and as -1
    data = [3.0, -1.0, 1.0, 3.0, 1.0]
    X = to_sparse((data, [0, 0, 1, 1, 0], [0, 3, 4, 5]), shape=(3, 2))
    dense = np.array([[2.0, 1.0], [0.0, 3.0], [1.0, 0.0]])
    y = [0, 1, 0]
    expected = getattr(sk_nb, name)().fit(dense, y).predict_proba(dense)
    for model in (getattr(nb, name)().fit(X, y),
                  getattr(nb, name)().partial_fit(X, y, classes=[0, 1])):
        np.testing.assert_allclose(model.predict_proba(X), expected, rtol=1e-12)
    np.testing.assert_array_equal(X.data, data)


def test_weighted_feature_in_each_row_of_a_class_makes_zero_impossible():
    for seed in range(20):          # the two sums round apart for some seeds
        rng = np.random.RandomState(seed)
        y = np.r_[0, 1, rng.randint(0, 2, 18)]
        X = np.asfortranarray(np.where(y == 0, 1.0, rng.randint(0, 2, 20))[:, None])
        model = nb.BernoulliNB(alpha=0).fit(X, y, sample_weight=rng.rand(20))
        assert model._joint_log_likelihood(np.zeros((1, 1)))[0, 0] == -np.inf, seed
