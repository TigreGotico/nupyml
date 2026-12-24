"""RuleGrowth sequential rules.

The oracles are the worked example of the SPMF documentation of the algorithm
(by its first author) and a brute force over every pair of small item sets that
applies the definition of the paper.
"""
import random
from itertools import chain, combinations

import pytest

from nupyml.patterns import rulegrowth

# contextPrefixSpan.txt, https://philippe-fournier-viger.com/spmf/RuleGrowth.php
SPMF = [
    [{1}, {1, 2, 3}, {1, 3}, {4}, {3, 6}],
    [{1, 4}, {3}, {2, 3}, {1, 5}],
    [{5, 6}, {1, 2}, {4, 6}, {3}, {2}],
    [{5}, {7}, {1, 6}, {3}, {2}, {3}],
]


def table(rules):
    out = {(r["antecedent"], r["consequent"]): (r["support"], r["confidence"])
           for r in rules}
    assert len(out) == len(rules), "a rule is listed twice"
    return out


def rule(left, right):
    return frozenset(left), frozenset(right)


def test_published_example():
    # minsup 75 %, minconf 50 %: the nine rules of the documentation
    expected = {
        rule([1], [2]): (1.0, 1.0),
        rule([1], [3]): (1.0, 1.0),
        rule([2], [3]): (0.75, 0.75),
        rule([3], [2]): (0.75, 0.75),
        rule([4], [3]): (0.75, 1.0),
        rule([1, 3], [2]): (0.75, 0.75),
        rule([1, 2], [3]): (0.75, 0.75),
        rule([1, 4], [3]): (0.75, 1.0),
        rule([1], [2, 3]): (1.0, 1.0),
    }
    assert table(rulegrowth(SPMF, 0.75, 0.5)) == expected


def brute_force(sequences, min_support, min_confidence, max_left, max_right):
    sequences = [[s if isinstance(s, set) else {s} for s in q] for q in sequences]
    items = sorted({i for q in sequences for s in q for i in s}, key=repr)
    subsets = [set(c) for k in range(1, len(items) + 1)
               for c in combinations(items, k)]

    def union(part):
        return set(chain.from_iterable(part))

    out = {}
    for left in subsets:
        with_left = sum(left <= union(q) for q in sequences)
        for right in subsets:
            if left & right or len(left) > max_left or len(right) > max_right:
                continue
            count = sum(any(left <= union(q[:k]) and right <= union(q[k:])
                            for k in range(1, len(q))) for q in sequences)
            if (count and count / len(sequences) >= min_support
                    and count / with_left >= min_confidence):
                out[rule(left, right)] = (count / len(sequences), count / with_left)
    return out


def random_log(seed):
    rng = random.Random(seed)
    alphabet = "abcde"

    def element():
        if rng.random() < 0.3:
            return set(rng.sample(alphabet, rng.randint(1, 3)))
        return rng.choice(alphabet)

    return [[element() for _ in range(rng.randint(0, 7))]
            for _ in range(rng.randint(1, 8))]


@pytest.mark.parametrize("seed", range(150))
def test_matches_brute_force(seed):
    log = random_log(seed)
    rng = random.Random(1000 + seed)
    min_support = rng.choice([0.01, 0.25, 0.5, 0.75, 1.0])
    min_confidence = rng.choice([0.0, 0.3, 0.5, 0.8, 1.0])
    max_left, max_right = rng.choice([None, 1, 2]), rng.choice([None, 1, 2])
    got = rulegrowth(log, min_support, min_confidence, max_left, max_right)
    assert table(got) == brute_force(log, min_support, min_confidence,
                                     max_left or 9, max_right or 9)


def test_order_inside_a_side_is_free_but_sides_are_ordered():
    log = [["a", "b", "c"], ["b", "a", "c"]]
    got = table(rulegrowth(log, 1.0, 1.0))
    assert got[rule("ab", "c")] == (1.0, 1.0)
    assert rule("c", "a") not in got
    assert rule("a", "b") not in got


def test_items_at_the_same_time_are_not_before_each_other():
    assert rulegrowth([[{"a", "b"}]], 0.5, 0.0) == []


def test_threshold_is_inclusive_without_rounding_error():
    # 7 of 100 is exactly 0.07, although 0.07 * 100 > 7 in floating point
    log = [["a", "b"]] * 7 + [["c"]] * 93
    assert table(rulegrowth(log, 0.07, 1.0)) == {rule("a", "b"): (0.07, 1.0)}


def test_threshold_rounds_as_in_the_other_pattern_miners():
    # 0.1 + 0.2 is 0.30000000000000004, and 3 of 10 sequences still reach it
    log = [["a", "b"]] * 3 + [["c"]] * 7
    assert table(rulegrowth(log, 0.1 + 0.2, 1.0)) == {rule("a", "b"): (0.3, 1.0)}


def test_tuples_are_single_items():
    on, off = ("light", "on"), ("light", "off")
    assert table(rulegrowth([[on, off]], 1.0, 1.0)) == {rule([on], [off]): (1.0, 1.0)}


def test_one_sequence_and_constant_input():
    assert table(rulegrowth([["x", "y"]])) == {rule("x", "y"): (1.0, 1.0)}
    assert rulegrowth([["x", "x", "x"]] * 3) == []


def test_empty_sequences_count_in_the_support():
    assert rulegrowth([[], []]) == []
    assert table(rulegrowth([["a", "b"], []], 0.5)) == {rule("a", "b"): (0.5, 1.0)}


def test_most_confident_first_and_same_result_each_time():
    rules = rulegrowth(SPMF, 0.5, 0.0)
    confidences = [r["confidence"] for r in rules]
    assert confidences == sorted(confidences, reverse=True)
    assert rules == rulegrowth(SPMF, 0.5, 0.0)
    assert rules == rulegrowth((tuple(q) for q in SPMF), 0.5, 0.0)


@pytest.mark.parametrize("sequences, kwargs, match", [
    ([], {}, "at least one"),
    ([1, 2], {}, "ordered collection"),
    ([{"a", "b"}], {}, "ordered collection"),
    ([[{"a": 1}]], {}, "hashable"),
    ([[1.0, float("nan")]], {}, "NaN"),
    ([["a"]], {"min_support": 0}, "min_support"),
    ([["a"]], {"min_support": 1.5}, "min_support"),
    ([["a"]], {"min_support": float("nan")}, "min_support"),
    ([["a"]], {"min_confidence": -0.1}, "min_confidence"),
    ([["a"]], {"min_confidence": 1.1}, "min_confidence"),
    ([["a"]], {"max_antecedent": 0}, "max_antecedent"),
    ([["a"]], {"max_consequent": 0}, "max_consequent"),
    ([["a"]], {"max_antecedent": float("nan")}, "max_antecedent"),
    ([["a"]], {"max_consequent": float("nan")}, "max_consequent"),
])
def test_bad_input(sequences, kwargs, match):
    with pytest.raises(ValueError, match=match):
        rulegrowth(sequences, **kwargs)
