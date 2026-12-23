"""Greedy set cover against hand-worked cases and an exhaustive search."""
import signal
from itertools import combinations

import numpy as np
import pytest
import scipy.sparse as sp

from nupyml.optimize import greedy_set_cover

BOTH = pytest.mark.parametrize("lazy", [True, False])


@pytest.fixture(autouse=True)
def _time_limit():
    """A cover loop that does not end fails its test and does not hang."""
    def stop(signum, frame):
        raise AssertionError("the test did not end in 20 s")
    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(20)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def _random_instance(seed):
    rng = np.random.default_rng(seed)
    n_items, n_sets = rng.integers(1, 9), rng.integers(1, 10)
    matrix = rng.random((n_sets, n_items)) < rng.uniform(0.15, 0.7)
    matrix[rng.integers(n_sets, size=n_items), np.arange(n_items)] = True
    # few distinct integer weights, so equal prices occur
    weights = rng.integers(1, 5, size=n_sets).astype(float)
    return matrix, weights


def _smallest_weight(matrix, weights):
    """The optimum, from every subset of the sets."""
    return min(weights[list(subset)].sum()
               for size in range(len(matrix) + 1)
               for subset in combinations(range(len(matrix)), size)
               if matrix[list(subset)].any(axis=0).all())


@BOTH
def test_tight_instance_of_the_harmonic_bound(lazy):
    # one set holds all items at a weight just over 1, and item k has its own
    # set of weight 1/(k+1): the greedy rule takes every single set
    n = 8
    sets = [[k] for k in range(n)] + [list(range(n))]
    weights = [1 / (k + 1) for k in range(n)] + [1.001]
    chosen = greedy_set_cover(sets, weights=weights, lazy=lazy)
    assert chosen.tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
    assert sum(weights[i] for i in chosen) == pytest.approx(761 / 280)  # H(8)


@BOTH
def test_unit_weights_take_the_largest_set_although_two_sets_suffice(lazy):
    rows = [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]
    columns = [[1, 2, 3, 4, 8, 9, 10, 11], [5, 6, 12, 13], [7, 14]]
    assert greedy_set_cover(rows + columns, lazy=lazy).tolist() == [2, 3, 4]


@BOTH
def test_each_step_has_the_lowest_price_and_the_bound_holds(lazy):
    for seed in range(300):
        matrix, weights = _random_instance(seed)
        chosen = greedy_set_cover([np.flatnonzero(row) for row in matrix],
                                  weights=weights, lazy=lazy)
        covered = np.zeros(matrix.shape[1], dtype=bool)
        for i in chosen:
            gains = (matrix & ~covered).sum(axis=1)
            with np.errstate(divide="ignore"):
                price = weights / gains
            assert i == np.argmin(price)  # the first index of the minimum
            covered |= matrix[i]
        assert covered.all()
        harmonic = sum(1 / k for k in range(1, matrix.sum(axis=1).max() + 1))
        best = _smallest_weight(matrix, weights)
        assert weights[chosen].sum() <= harmonic * best + 1e-12


def test_lazy_and_eager_agree_on_larger_instances():
    for seed in range(40):
        rng = np.random.default_rng(seed)
        sets = [rng.choice(200, size=rng.integers(1, 15), replace=False)
                for _ in range(120)]
        weights = rng.integers(0, 6, size=120)
        lazy = greedy_set_cover(sets, weights=weights)
        eager = greedy_set_cover(sets, weights=weights, lazy=False)
        assert lazy.tolist() == eager.tolist()


@BOTH
def test_universe_limits_the_items(lazy):
    sets = [["a", "x", "y", "z"], ["a", "b"], ["c"]]
    assert greedy_set_cover(sets, universe="ab", lazy=lazy).tolist() == [1]
    assert greedy_set_cover(sets, universe=[], lazy=lazy).tolist() == []


@BOTH
def test_weight_changes_the_choice(lazy):
    sets = [[1, 2], [1], [2]]
    assert greedy_set_cover(sets, lazy=lazy).tolist() == [0]
    chosen = greedy_set_cover(sets, weights=[3, 1, 1], lazy=lazy)
    assert chosen.tolist() == [1, 2]


@BOTH
def test_a_free_set_is_taken_first(lazy):
    sets = [[1, 2, 3], [4]]
    assert greedy_set_cover(sets, weights=[1, 0], lazy=lazy).tolist() == [1, 0]


@BOTH
def test_ties_repeats_and_empty_sets(lazy):
    assert greedy_set_cover([[], [1, 1], [1], [2]], lazy=lazy).tolist() == [1, 3]
    # the repeats of set 0 do not count as items
    assert greedy_set_cover([[1, 1, 1], [1, 2]], lazy=lazy).tolist() == [1]


@BOTH
def test_no_sets_and_one_set(lazy):
    empty = greedy_set_cover([], lazy=lazy)
    assert empty.tolist() == [] and empty.dtype.kind == "i"
    assert greedy_set_cover([[]], lazy=lazy).tolist() == []
    assert greedy_set_cover([["a"]], lazy=lazy).tolist() == [0]


def test_an_array_of_items_is_not_taken_for_an_incidence_matrix():
    assert greedy_set_cover(np.array([[1, 2], [2, 3], [3, 4]])).tolist() == [0, 2]
    assert greedy_set_cover(np.array([[0], [1]])).tolist() == [0, 1]
    assert greedy_set_cover(np.zeros((3, 0), dtype=int)).tolist() == []
    assert greedy_set_cover(np.array([["a", "b"], ["b", "c"]])).tolist() == [0, 1]


def test_a_set_that_holds_a_boolean_and_other_items_is_a_set():
    assert greedy_set_cover([[True, 2, 3]]).tolist() == [0]
    assert greedy_set_cover([[2, True], [3]]).tolist() == [0, 1]
    assert greedy_set_cover([["a", True], ["b", False]]).tolist() == [0, 1]


@pytest.mark.parametrize("kwargs", [
    {"sets": [[float("nan")], [float("nan")]]},
    {"sets": [[1, np.float32("nan")]], "universe": [1]},
    {"sets": [np.array([1.0, np.nan])]},
    {"sets": [[1]], "universe": [float("nan")]},
])
def test_nan_is_not_an_item(kwargs):
    with pytest.raises(ValueError, match="NaN"):
        greedy_set_cover(**kwargs)


def test_inputs_are_not_changed_and_generators_work():
    sets = [{1, 2, 9}, {3}]
    assert greedy_set_cover(sets, universe={1, 2, 3}).tolist() == [0, 1]
    assert sets == [{1, 2, 9}, {3}]
    lazy_input = (iter(s) for s in sets)
    assert greedy_set_cover(lazy_input).tolist() == [0, 1]


@pytest.mark.parametrize("kwargs, message", [
    ({"sets": [[1]], "universe": [1, 2]}, "1 items of the universe"),
    ({"sets": [], "universe": [1]}, "in no set"),
    ({"sets": [1, 2]}, "iterable of iterables"),
    ({"sets": [[[1]]]}, "hashable"),
    ({"sets": np.array([[True, False], [False, True]])}, "incidence matrix"),
    ({"sets": np.eye(3, dtype=int)}, "incidence matrix"),
    ({"sets": np.eye(3)}, "incidence matrix"),
    ({"sets": list(np.eye(3, dtype=bool))}, "incidence matrix"),
    ({"sets": [[True, False], [False, True]]}, "incidence matrix"),
    ({"sets": sp.csr_array(np.eye(3))}, "incidence matrix"),
    ({"sets": sp.coo_array(np.array([[2, 0], [0, 3]]))}, "incidence matrix"),
    ({"sets": [[1]], "weights": [1j]}, "numbers"),
    ({"sets": [[1]], "weights": ["a"]}, "numbers"),
    ({"sets": [[1], [2]], "weights": [1.0]}, "shape"),
    ({"sets": [[1]], "weights": [[1.0]]}, "shape"),
    ({"sets": [[1]], "weights": [-1.0]}, "zero or more"),
    ({"sets": [[1]], "weights": [np.nan]}, "finite"),
    ({"sets": [[1]], "weights": [np.inf]}, "finite"),
])
def test_bad_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        greedy_set_cover(**kwargs)
