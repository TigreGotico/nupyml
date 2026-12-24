"""``explain.knn_shapley`` against exact Shapley sums over all subsets."""
from itertools import combinations
from math import comb

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.neighbors import KNeighborsClassifier

from nupyml.explain import knn_shapley, valuation


def _utility(subset, X, y, x_test, y_test, k):
    """Equation 5 of Jia et al. (2019); ties go to the earlier row."""
    near = sorted(subset, key=lambda i: (np.sum((X[i] - x_test) ** 2), i))[:k]
    return sum(y[i] == y_test for i in near) / k


def _brute_force(X, y, X_test, y_test, k):
    n = len(X)
    values = np.zeros(n)
    for x_t, y_t in zip(X_test, y_test):
        for i in range(n):
            others = [j for j in range(n) if j != i]
            for size in range(n):
                for subset in combinations(others, size):
                    gain = (_utility(subset + (i,), X, y, x_t, y_t, k)
                            - _utility(subset, X, y, x_t, y_t, k))
                    values[i] += gain / (n * comb(n - 1, size))
    return values / len(X_test)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8, 11])
def test_equals_the_sum_over_all_subsets_of_eight_rows(k):
    rng = np.random.RandomState(k)
    X, y = rng.normal(size=(8, 3)), rng.randint(0, 3, 8)
    X_test, y_test = rng.normal(size=(4, 3)), rng.randint(0, 3, 4)
    np.testing.assert_allclose(knn_shapley(X, y, X_test, y_test, k),
                               _brute_force(X, y, X_test, y_test, k),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_tied_distances_go_to_the_earlier_row(seed):
    rng = np.random.RandomState(seed)
    X, y = rng.randint(0, 2, size=(7, 2)).astype(float), rng.randint(0, 2, 7)
    X_test, y_test = rng.randint(0, 2, size=(3, 2)).astype(float), rng.randint(0, 2, 3)
    np.testing.assert_allclose(knn_shapley(X, y, X_test, y_test, 3),
                               _brute_force(X, y, X_test, y_test, 3),
                               rtol=0, atol=1e-12)


def test_values_sum_to_the_probability_that_a_knn_gives_the_right_label():
    rng = np.random.RandomState(0)
    X, y = rng.normal(size=(60, 4)), rng.randint(0, 3, 60)
    X_test, y_test = rng.normal(size=(25, 4)), rng.randint(0, 3, 25)
    proba = KNeighborsClassifier(n_neighbors=7).fit(X, y).predict_proba(X_test)
    expected = proba[np.arange(25), y_test].mean()
    assert knn_shapley(X, y, X_test, y_test, 7).sum() == pytest.approx(expected, abs=1e-12)


def test_flipped_labels_get_the_lowest_values():
    rng = np.random.RandomState(1)
    y = np.repeat([0, 1], 50)
    X = rng.normal(size=(100, 2)) + 8.0 * y[:, None]
    wrong = y.copy()
    flipped = [3, 17, 60, 88]
    wrong[flipped] = 1 - wrong[flipped]
    y_test = np.repeat([0, 1], 100)
    X_test = rng.normal(size=(200, 2)) + 8.0 * y_test[:, None]
    values = knn_shapley(X, wrong, X_test, y_test)
    assert sorted(np.argsort(values)[:4]) == flipped
    assert np.all(values[flipped] < 0)


def test_one_training_row():
    # alone, the row has the whole value: 1 of k neighbours, over two test rows
    values = knn_shapley([[0.0]], ["a"], [[1.0], [2.0]], ["a", "b"], n_neighbors=4)
    assert values.tolist() == [0.125]


def test_equal_rows_of_the_right_label_share_equally():
    values = knn_shapley(np.ones((6, 2)), np.zeros(6), np.zeros((2, 2)), np.zeros(2), 3)
    np.testing.assert_allclose(values, 1 / 6)


def test_a_test_label_that_no_training_row_has_gives_zeros():
    assert knn_shapley([[0.0], [1.0]], [0, 1], [[0.5]], [2], 1).tolist() == [0.0, 0.0]


def test_blocks_of_test_rows_give_the_same_values(monkeypatch):
    rng = np.random.RandomState(2)
    X, y = rng.normal(size=(20, 3)), rng.randint(0, 2, 20)
    X_test, y_test = rng.normal(size=(11, 3)), rng.randint(0, 2, 11)
    whole = knn_shapley(X, y, X_test, y_test)
    monkeypatch.setattr(valuation, "_BLOCK_ENTRIES", 60)      # blocks of 3 rows
    np.testing.assert_allclose(knn_shapley(X, y, X_test, y_test), whole,
                               rtol=0, atol=1e-14)


def test_sparse_rows_equal_dense_rows():
    rng = np.random.RandomState(3)
    X = rng.randint(0, 2, size=(12, 5)) * rng.normal(size=(12, 5))
    y = rng.randint(0, 2, 12)
    dense = knn_shapley(X, y, X[:4], y[:4], 3)
    assert np.array_equal(knn_shapley(sp.csr_array(X), y, sp.csr_array(X[:4]), y[:4], 3),
                          dense)


@pytest.mark.parametrize("args, message", [
    ((np.empty((0, 2)), [], [[0, 0]], [0]), "at least one"),
    (([[0, 0]], [0], np.empty((0, 2)), []), "at least one"),
    (([[0, np.nan]], [0], [[0, 0]], [0]), "NaN"),
    (([[0, 0]], [0], [[0, np.inf]], [0]), "infinity"),
    (([0, 0], [0, 1], [[0, 0]], [0]), "2D"),
    (([[0, 0]], [0, 1], [[0, 0]], [0]), "inconsistent"),
    (([[0, 0]], [0], [[0]], [0]), "number of columns"),
    (([[0, 0]], [0], [[0, 0]], [0], 0), "n_neighbors"),
    (([[0, 0]], [0], [[0, 0]], [0], 2.5), "n_neighbors"),
])
def test_bad_input_raises(args, message):
    with pytest.raises(ValueError, match=message):
        knn_shapley(*args)
