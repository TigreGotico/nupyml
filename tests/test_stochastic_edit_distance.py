"""Stochastic edit distance (Ristad and Yianilos, 1998).

The expected values come from a brute force over each edit sequence of short
strings, which uses no dynamic program, and from section 2.3 of the paper.
"""
from collections import Counter
from math import log, prod

import numpy as np
import pytest

import nupyml
from nupyml.sequence import StochasticEditDistance
from nupyml.utils.estimator_checks import check_estimator

PAIRS = [("ab", "ba"), ("aab", "a"), ("b", "bcb"), ("ab", "c"), ("", "c"), ("ba", "")]


def edit_sequences(x, y):
    """Each list of operations that produces the pair ``(x, y)``."""
    if not x and not y:
        yield []
    if x:
        for rest in edit_sequences(x[1:], y):
            yield [(x[0], None)] + rest
    if y:
        for rest in edit_sequences(x, y[1:]):
            yield [(None, y[0])] + rest
    if x and y:
        for rest in edit_sequences(x[1:], y[1:]):
            yield [(x[0], y[0])] + rest


def brute_em(pairs, n_steps, pseudocount):
    """EM over the listed edit sequences: the table and the end probability."""
    a = sorted({s for x, _ in pairs for s in x})
    b = sorted({s for _, y in pairs for s in y})
    operations = [(i, j) for i in a + [None] for j in b + [None] if (i, j) != (None, None)]
    table = dict.fromkeys(operations, 1 / (len(operations) + 1))
    end = 1 / (len(operations) + 1)
    for _ in range(n_steps):
        counts = dict.fromkeys(operations, pseudocount)
        for x, y in pairs:
            paths = list(edit_sequences(x, y))
            weights = [prod(table[z] for z in path) for path in paths]
            for path, weight in zip(paths, weights):
                for operation, times in Counter(path).items():
                    counts[operation] += times * weight / sum(weights)
        total = sum(counts.values()) + len(pairs) + pseudocount
        table = {z: c / total for z, c in counts.items()}
        end = (len(pairs) + pseudocount) / total
    return table, end


def brute_probability(table, end, x, y):
    return end * sum(prod(table.get(z, 0.0) for z in path) for path in edit_sequences(x, y))


@pytest.mark.parametrize("pseudocount", [0.0, 0.5])
@pytest.mark.parametrize("n_steps", [1, 4])
def test_em_equals_the_sum_over_all_edit_sequences(n_steps, pseudocount):
    model = StochasticEditDistance(max_iter=n_steps, tol=-np.inf,
                                   pseudocount=pseudocount).fit(PAIRS)
    table, end = brute_em(PAIRS, n_steps, pseudocount)
    assert model.n_iter_ == n_steps
    assert model.end_prob_ == pytest.approx(end)
    for (a, b), p in table.items():
        assert model.cost(a, b) == pytest.approx(-log(p))
    assert model.probs_[0, 0] == 0
    assert model.probs_.sum() + model.end_prob_ == pytest.approx(1)


@pytest.fixture(scope="module")
def fitted():
    table, end = brute_em(PAIRS, 3, 0.1)
    return StochasticEditDistance(max_iter=3, tol=-np.inf).fit(PAIRS), table, end


@pytest.mark.parametrize("x,y", [("ab", "ba"), ("abab", "cab"), ("", ""),
                                 ("", "abc"), ("ba", ""), ("aaa", "bbb")])
def test_distances_equal_brute_force(fitted, x, y):
    model, table, end = fitted
    assert model.distance(x, y) == pytest.approx(-log(brute_probability(table, end, x, y)))
    best = max(prod(table[z] for z in path) for path in edit_sequences(x, y))
    assert model.viterbi_distance(x, y) == pytest.approx(-log(best))
    path = model.align(x, y)
    assert "".join(a for a, _ in path if a) == x
    assert "".join(b for _, b in path if b) == y
    assert sum(model.cost(a, b) for a, b in path) == pytest.approx(-log(best))


def test_score_samples_keeps_the_order_of_pairs_of_mixed_lengths(fitted):
    model, table, end = fitted
    X = [("ab", "c"), ("a", "a"), ("ba", "b"), ("abab", "cab"), ("b", "c")]
    expected = [log(brute_probability(table, end, x, y)) for x, y in X]
    np.testing.assert_allclose(model.score_samples(X), expected)
    assert model.score(X) == pytest.approx(np.mean(expected))


def test_the_local_maximum_of_the_paper():
    # section 2.3: for ("abb", "cc") one maximum has p = 2/27 for the operations
    # (a, c), (b, c) and the deletion of b at 1/3 each, without the end mark
    model = StochasticEditDistance(max_iter=1000, tol=0, pseudocount=0).fit([("abb", "cc")])
    ratio = model.probs_ / (1 - model.end_prob_)
    np.testing.assert_allclose(ratio, [[0, 0], [0, 1 / 3], [1 / 3, 1 / 3]], atol=1e-6)
    # three operations and one end mark
    assert model.end_prob_ == pytest.approx(1 / 4)
    assert model.distance("abb", "cc") == pytest.approx(
        -log(2 / 27 * (3 / 4) ** 3 * (1 / 4)))


@pytest.mark.parametrize("pseudocount", [0.0, 0.3])
def test_the_objective_never_falls(pseudocount):
    rng = np.random.RandomState(0)
    pairs = [("".join(rng.choice(list("abc"), rng.randint(0, 5))),
              "".join(rng.choice(list("xy"), rng.randint(0, 5)))) for _ in range(30)]
    values = []
    for n_steps in range(1, 8):
        model = StochasticEditDistance(max_iter=n_steps, tol=-np.inf,
                                       pseudocount=pseudocount).fit(pairs)
        table = model.probs_.ravel()[1:]
        penalty = pseudocount and pseudocount * (np.log(table).sum()
                                                 + log(model.end_prob_))
        values.append(model.score_samples(pairs).sum() + penalty)
    assert np.all(np.diff(values) > -1e-9)


def test_tol_stops_early_and_the_likelihood_is_recorded():
    model = StochasticEditDistance(max_iter=500, tol=1e-3).fit(PAIRS)
    assert 1 <= model.n_iter_ < 500
    assert len(model.log_likelihood_) == model.n_iter_ + 1
    assert model.log_likelihood_[-1] == pytest.approx(model.score_samples(PAIRS).sum())


def brute_objective(pairs, n_steps, pseudocount):
    """The log likelihood plus the pseudocount penalty after ``n_steps`` of EM."""
    table, end = brute_em(pairs, n_steps, pseudocount)
    likelihood = sum(log(brute_probability(table, end, x, y)) for x, y in pairs)
    return likelihood + pseudocount * (sum(map(log, table.values())) + log(end))


def test_em_stops_at_the_first_step_that_gains_less_than_tol_per_pair():
    gains = np.diff([brute_objective(PAIRS, k, 0.5) for k in range(21)])
    expected = 1 + int(np.argmax(gains < 1e-3 * len(PAIRS)))
    # a threshold of 1e-3 for the whole corpus stops two steps later
    assert expected == 5 and 1 + int(np.argmax(gains < 1e-3)) == 7
    model = StochasticEditDistance(max_iter=20, tol=1e-3, pseudocount=0.5).fit(PAIRS)
    assert model.n_iter_ == expected
    # the objective still rises at each of the 20 steps, so tol=0 does not stop
    assert np.all(gains > 0)
    assert StochasticEditDistance(max_iter=20, tol=0, pseudocount=0.5).fit(PAIRS).n_iter_ == 20


def test_long_sequences_do_not_underflow():
    model = StochasticEditDistance(max_iter=5).fit([("a", "a")])
    # one edit sequence, so the distance is a sum of costs; p is below the smallest float
    d = model.distance("a" * 2000, "")
    assert d == pytest.approx(2000 * model.cost("a", None) - log(model.end_prob_))
    assert d > 800
    # both sides long: the sum over all edit sequences is at least its largest term
    letters = "abcdefghijklmnopqrstuvwxyz"
    model = StochasticEditDistance(max_iter=5).fit([(letters, letters)])
    x = letters * 12
    assert 800 < model.distance(x, x) <= model.viterbi_distance(x, x) - log(model.end_prob_)


def test_unknown_symbols_and_impossible_operations():
    model = StochasticEditDistance(pseudocount=0).fit([("a", "b")])
    assert model.distance("z", "b") == np.inf
    assert model.viterbi_distance("a", "z") == np.inf
    assert model.cost("z", "b") == np.inf
    with pytest.raises(ValueError, match="no edit sequence"):
        model.align("z", "b")


def test_symbols_can_be_longer_than_one_character():
    words = [(["sh", "i", "p"], ["S", "i", "p"]), (["sh", "o"], ["S", "o"])] * 3
    model = StochasticEditDistance().fit(words)
    assert model.source_symbols_ == ["sh", "i", "p", "o"]
    assert model.target_symbols_ == ["S", "i", "p", "o"]
    assert model.align(["sh", "i"], ["S", "i"]) == [("sh", "S"), ("i", "i")]
    as_arrays = StochasticEditDistance().fit([(np.array(x), np.array(y)) for x, y in words])
    np.testing.assert_array_equal(as_arrays.probs_, model.probs_)


@pytest.mark.parametrize("X", [[], ["abc"], [("a",)], [("a", "b", "c")], [("a", 1.5)],
                               [("a", np.nan)], [(["a", None], "b")],
                               [(["a", np.nan], "b")], [(np.ones((2, 2)), "a")]])
def test_bad_input(X):
    with pytest.raises(ValueError):
        StochasticEditDistance().fit(X)


@pytest.mark.parametrize("params", [{"max_iter": 0}, {"pseudocount": -1},
                                    {"pseudocount": np.nan}, {"pseudocount": np.inf}])
def test_bad_parameters(params):
    with pytest.raises(ValueError):
        StochasticEditDistance(**params).fit(PAIRS)


def test_bad_queries(fitted):
    model = fitted[0]
    with pytest.raises(ValueError):
        model.cost(None, None)
    with pytest.raises(ValueError):
        model.distance(np.nan, "a")
    with pytest.raises(RuntimeError):
        StochasticEditDistance().distance("a", "b")


def test_fit_is_deterministic_and_survives_save_and_load(tmp_path, fitted):
    model = fitted[0]
    again = StochasticEditDistance(max_iter=3, tol=-np.inf).fit(PAIRS)
    np.testing.assert_array_equal(model.probs_, again.probs_)
    nupyml.save(model, tmp_path / "m.npz")
    loaded = nupyml.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(loaded.score_samples(PAIRS), model.score_samples(PAIRS))
    assert loaded.align("ab", "ba") == model.align("ab", "ba")


def test_check_estimator():
    check_estimator(StochasticEditDistance())
