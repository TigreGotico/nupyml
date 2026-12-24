"""permutation_entropy against the worked example of Bandt and Pompe (2002),
closed forms, and a count over all permutations."""
import itertools
import math

import numpy as np
import pytest

from nupyml.signal import permutation_entropy

# Bandt and Pompe, Phys. Rev. Lett. 88, 174102, section II
PAPER = [4, 7, 9, 10, 6, 11, 3]


def brute_force(x, order, delay):
    """Count, for each window, the one permutation that lists it in rising
    order (of equal values, the earlier first)."""
    counts = {perm: 0 for perm in itertools.permutations(range(order))}
    n_windows = len(x) - (order - 1) * delay
    for start in range(n_windows):
        w = [x[start + i * delay] for i in range(order)]
        matches = [perm for perm in counts
                   if all(w[a] < w[b] or (w[a] == w[b] and a < b)
                          for a, b in zip(perm, perm[1:]))]
        assert len(matches) == 1
        counts[matches[0]] += 1
    return -sum(c / n_windows * math.log2(c / n_windows)
                for c in counts.values() if c)


def test_paper_order_2():
    expected = -(4 / 6) * math.log2(4 / 6) - (2 / 6) * math.log2(2 / 6)
    assert permutation_entropy(PAPER, order=2) == pytest.approx(expected)
    assert round(expected, 3) == 0.918


def test_paper_order_3():
    expected = -2 * (2 / 5) * math.log2(2 / 5) - (1 / 5) * math.log2(1 / 5)
    assert permutation_entropy(PAPER) == pytest.approx(expected)
    assert permutation_entropy(PAPER, normalize=True) == pytest.approx(
        expected / math.log2(6))


@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("delay", [1, 2, 3])
@pytest.mark.parametrize("levels", [3, None])
def test_matches_count_over_all_permutations(order, delay, levels):
    rng = np.random.RandomState(order * 10 + delay)
    x = rng.randint(levels, size=60) if levels else rng.randn(60)
    assert permutation_entropy(x, order, delay) == pytest.approx(
        brute_force(list(x), order, delay), abs=1e-12)


def test_delay_splits_the_series():
    # at delay 2 every window rises, at delay 1 the two patterns alternate
    x = [0, 100, 1, 101, 2, 102, 3, 103]
    assert permutation_entropy(x, order=3, delay=2) == 0.0
    assert permutation_entropy(x, order=3, delay=1) == pytest.approx(1.0)


@pytest.mark.parametrize("x", [np.arange(20), -np.arange(20), np.ones(20)])
def test_one_pattern_gives_zero(x):
    result = permutation_entropy(x, order=4, normalize=True)
    assert result == 0.0 and math.copysign(1.0, result) == 1.0


def test_all_patterns_once_gives_the_maximum():
    # the six windows of three values show the six patterns once each
    x = [0, 1, 5, 4, 3, 7, 2, 6]
    shapes = {tuple(np.argsort(x[i:i + 3])) for i in range(len(x) - 2)}
    assert len(shapes) == 6
    assert permutation_entropy(x) == pytest.approx(math.log2(6))
    assert permutation_entropy(x, normalize=True) == pytest.approx(1.0)


def test_normalized_result_is_at_most_one():
    # as many rises as falls: H(2) is 1 bit, and log2(2!) is 1
    assert permutation_entropy([0, 1, 0], order=2, normalize=True) == 1.0
    for order in (2, 3, 4):
        for seed in range(40):
            x = np.random.RandomState(seed).rand(24 * 4 + order - 1)
            assert permutation_entropy(x, order, normalize=True) <= 1.0


def test_large_integers_keep_their_order():
    # float64 cannot tell 2**53 + 1 from 2**53
    small = np.array([3, 1, 2, 5, 4, 7, 6, 9, 8, 11], dtype=np.int64)
    large = small + 2 ** 53
    expected = brute_force([int(v) for v in large], 2, 1)
    assert permutation_entropy(large, order=2) == pytest.approx(expected)
    assert permutation_entropy(large, order=2) == permutation_entropy(small, order=2)


def test_white_noise_is_near_the_maximum():
    x = np.random.RandomState(0).rand(20000)
    assert 0.999 < permutation_entropy(x, order=4, normalize=True) <= 1.0


def test_monotone_change_of_scale():
    x = np.random.RandomState(1).randn(200)
    base = permutation_entropy(x, order=4)
    assert permutation_entropy(np.exp(3 * x) - 7, order=4) == base
    assert permutation_entropy(-x, order=4) == pytest.approx(base)


def test_shortest_series_and_large_order():
    assert permutation_entropy([2, 1], order=2) == 0.0
    assert permutation_entropy([5, 3, 4], order=2, delay=2) == 0.0
    # 40! patterns are possible; only those that occur are counted
    x = np.random.RandomState(2).rand(50)
    assert permutation_entropy(x, order=40) == pytest.approx(math.log2(11))


def test_does_not_change_the_input_and_repeats():
    x = np.random.RandomState(3).rand(30)
    before = x.copy()
    assert permutation_entropy(x) == permutation_entropy(x)
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize("x, kwargs, message", [
    ([], {}, "at least 3 samples"),
    ([1.0], {}, "at least 3 samples"),
    ([1, 2, 3, 4], {"order": 3, "delay": 2}, "at least 5 samples"),
    ([1.0, np.nan, 2.0], {}, "NaN"),
    ([1.0, np.inf, 2.0], {}, "infinity"),
    (np.zeros((5, 2)), {}, "1-D"),
    (3.0, {}, "1-D"),
    (PAPER, {"order": 1}, "order"),
    (PAPER, {"order": 2.5}, "order"),
    (PAPER, {"delay": 0}, "delay"),
    (PAPER, {"delay": 1.5}, "delay"),
])
def test_bad_input(x, kwargs, message):
    with pytest.raises(ValueError, match=message):
        permutation_entropy(x, **kwargs)
