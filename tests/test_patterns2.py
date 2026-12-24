"""M11: pattern mining v2 -- PrefixSpan, GSP, high-utility itemsets, frequent subgraphs.

PrefixSpan and GSP recover a planted ordered subsequence and agree with each other;
high-utility mining surfaces a rare but profitable item that a support threshold would
miss; frequent-subgraph mining finds a planted triangle motif. The last two also agree
with a search over all itemsets and over all connected edge sets.
"""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, permutations

import numpy as np
import pytest

from nupyml.patterns import (prefixspan, gsp, high_utility_itemsets,
                            frequent_subgraphs)


SEQS = [["A", "X", "B", "Y", "C"], ["A", "B", "C"], ["Z", "A", "B", "Q", "C"],
        ["A", "B", "D"], ["A", "B", "C", "E"]]


def test_prefixspan_finds_planted_subsequence():
    patterns = dict(prefixspan(SEQS, min_support=0.6))
    assert ("A", "B", "C") in patterns
    assert patterns[("A", "B")] == 5           # A then B in every sequence


def test_gsp_matches_prefixspan():
    ps = dict(prefixspan(SEQS, min_support=0.6))
    gs = dict(gsp(SEQS, min_support=0.6))
    assert set(ps) == set(gs)                  # same frequent set, two algorithms
    assert all(ps[p] == gs[p] for p in ps)     # ... and identical supports


def test_high_utility_surfaces_rare_profitable_item():
    txns = [{"bread": 2, "milk": 1}, {"bread": 1, "caviar": 1},
            {"caviar": 2, "milk": 1}, {"bread": 3}, {"caviar": 1, "bread": 1}]
    util = {"bread": 1, "milk": 2, "caviar": 50}
    hui = dict(high_utility_itemsets(txns, util, min_utility=80))
    assert ("caviar",) in hui                  # rare (3/5) yet high utility
    assert ("bread",) not in hui               # frequent but low utility


def _triangle():
    return (["A", "B", "C"], [(0, 1, "e"), (1, 2, "e"), (0, 2, "e")])


def test_frequent_subgraphs_finds_triangle():
    graphs = [_triangle(), _triangle(), _triangle(),
              (["A", "B", "D"], [(0, 1, "e"), (1, 2, "e")]), _triangle()]
    fs = frequent_subgraphs(graphs, min_support=0.6, max_edges=3)
    triangles = [(p, s) for p, s in fs if len(p.edges) == 3]
    assert len(triangles) == 1
    p, s = triangles[0]
    assert s == 4                              # 4 of 5 graphs contain the triangle
    assert sorted(p.node_labels) == ["A", "B", "C"]


def _all_itemsets(transactions, profit, min_utility):
    items = sorted(profit)
    found = {}
    for size in range(1, len(items) + 1):
        for c in combinations(items, size):
            u = sum(t[i] * profit[i] for t in transactions if set(c) <= set(t) for i in c)
            if u >= min_utility:
                found[c] = u
    return found


def test_high_utility_set_with_no_high_utility_subset():
    txns = [{"a": 1, "b": 1, "c": 1}] * 4
    # 4 rows of value 1 for each item: 4 for one item, 8 for a pair, 12 for all three
    assert high_utility_itemsets(txns, dict(a=1, b=1, c=1), 10) == [(("a", "b", "c"), 12)]


@pytest.mark.parametrize("lowest_profit", [1, -4])
def test_high_utility_matches_all_itemsets(lowest_profit):
    rng = np.random.RandomState(0)
    sizes = set()
    for _ in range(40):
        profit = {i: int(rng.randint(lowest_profit, 10)) for i in "abcdefg"}
        txns = [{i: int(rng.randint(1, 5)) for i in "abcdefg" if rng.rand() < 0.5}
                for _ in range(12)]
        for min_utility in (15, 60, 120):
            mined = high_utility_itemsets(txns, profit, min_utility)
            expected = _all_itemsets(txns, profit, min_utility)
            assert dict(mined) == expected and len(mined) == len(expected)
            assert [u for _, u in mined] == sorted(expected.values(), reverse=True)
            sizes |= {len(c) for c in expected}
    assert max(sizes) >= 4


def test_high_utility_bound_stops_the_search():
    # 2 ** 60 itemsets, but no two items share a row
    txns = [{i: 1} for i in range(60)]
    assert high_utility_itemsets(txns, dict.fromkeys(range(60), 5), 5) == [
        ((i,), 5) for i in range(60)]


def test_high_utility_reaches_a_limit_that_rounding_misses():
    # 0.7 + 0.7 + 0.7 is 2.0999999999999996 in float
    mined = high_utility_itemsets([{"a": 1}] * 3, {"a": 0.7}, 2.1)
    assert [itemset for itemset, _ in mined] == [("a",)]


@pytest.mark.parametrize("unit", [0.1, 0.7, 1 / 3, 0.07])
def test_high_utility_equal_to_the_limit_is_returned(unit):
    for n in range(1, 51):
        txns = [{"a": 1}] * n
        mined = high_utility_itemsets(txns, {"a": unit}, n * unit)
        assert [itemset for itemset, _ in mined] == [("a",)], n
        assert high_utility_itemsets(txns, {"a": unit}, n * unit * (1 + 1e-6)) == [], n


@pytest.mark.parametrize("total", [3, 10 ** 9, 10 ** 15])
def test_high_utility_compares_integers_exactly(total):
    txns = [{"a": 1}]
    assert high_utility_itemsets(txns, {"a": total}, total) == [(("a",), total)]
    assert high_utility_itemsets(txns, {"a": total - 1}, total) == []


@pytest.mark.parametrize("number", [np.int64, Fraction])
def test_high_utility_compares_exact_number_types_exactly(number):
    total = 10 ** 15
    assert high_utility_itemsets([{"a": 1}], {"a": number(total)}, total) == [(("a",), total)]
    assert high_utility_itemsets([{"a": 1}], {"a": number(total - 1)}, total) == []


def test_high_utility_keeps_a_fraction_below_the_limit_out():
    profit = {"a": Fraction(7, 10) - Fraction(1, 10 ** 10)}
    assert high_utility_itemsets([{"a": 1}] * 3, profit, Fraction(21, 10)) == []


def test_high_utility_reaches_a_negative_limit_that_rounding_misses():
    loss = -(0.1 + 0.2)                                      # -0.30000000000000004
    assert high_utility_itemsets([{"a": 1}], {"a": loss}, -0.3) == [(("a",), loss)]
    assert high_utility_itemsets([{"a": 1}], {"a": loss}, -0.3 * (1 - 1e-6)) == []


@pytest.mark.parametrize("unit", [0.7, Decimal("0.7")])
def test_high_utility_accepts_a_decimal_limit(unit):
    txns, profit = [{"a": 1}] * 3, {"a": unit}
    mined = high_utility_itemsets(txns, profit, Decimal("2.1"))
    assert [itemset for itemset, _ in mined] == [("a",)]
    assert high_utility_itemsets(txns, profit, Decimal("2.10001")) == []


def test_high_utility_integer_limit_above_the_float_range():
    txns, profit = [{"a": 1}] * 3, {"a": 0.7}
    assert high_utility_itemsets(txns, profit, 10 ** 400) == []
    assert len(high_utility_itemsets(txns, profit, -10 ** 400)) == 1


def test_high_utility_infinite_limit_prunes_at_once(monkeypatch):
    calls = []

    def counted_sum(values):
        calls.append(1)
        assert len(calls) <= 100, "the search does not prune"
        return sum(values)

    monkeypatch.setattr("nupyml.patterns.high_utility_itemset.sum", counted_sum,
                        raising=False)
    txns = [dict.fromkeys(range(25), 1)]
    profit = dict.fromkeys(range(25), 0.5)
    assert high_utility_itemsets(txns, profit, float("inf")) == []
    assert len(calls) == 26          # one row total, then one bound for each item


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("kind", [np.int8, np.int64])
def test_high_utility_reaches_the_smallest_numpy_integer_limit(kind):
    # abs() of this value overflows in its own type
    lowest = np.iinfo(kind).min
    mined = high_utility_itemsets([{"a": 1}], {"a": float(lowest)}, kind(lowest))
    assert mined == [(("a",), float(lowest))]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("kind, unit", [(np.float16, 0.7), (np.float32, 0.1)])
def test_high_utility_compares_a_narrow_float_limit_in_its_precision(kind, unit):
    # kind(unit) is above unit in double precision
    mined = high_utility_itemsets([{"a": 1}], {"a": unit}, kind(unit))
    assert mined == [(("a",), unit)]


def test_high_utility_gives_a_float64_limit_the_slack():
    # 0.7 + 0.7 + 0.7 is below 2.1 in float
    mined = high_utility_itemsets([{"a": 1}] * 3, {"a": 0.7}, np.float64(2.1))
    assert [itemset for itemset, _ in mined] == [("a",)]


@pytest.mark.parametrize("min_utility", [0, -1, -5, -20])
def test_high_utility_returns_only_sets_that_a_transaction_holds(min_utility):
    rng = np.random.default_rng(0)
    for _ in range(200):
        txns = [{item: int(rng.integers(1, 4)) for item in "abcde" if rng.random() < 0.4}
                for _ in range(rng.integers(1, 5))]
        profit = {item: int(rng.integers(-4, 5)) for item in "abcde"}
        expected = {}
        for size in range(1, 6):
            for itemset in combinations("abcde", size):
                rows = [t for t in txns if set(itemset) <= set(t)]
                utility = sum(t[i] * profit[i] for t in rows for i in itemset)
                if rows and utility >= min_utility:
                    expected[itemset] = utility
        assert dict(high_utility_itemsets(txns, profit, min_utility)) == expected


@pytest.mark.parametrize("profit", [1, 0.5])
def test_high_utility_refuses_a_nan_limit(profit):
    with pytest.raises(ValueError, match="min_utility"):
        high_utility_itemsets([{"a": 1}], {"a": profit}, float("nan"))


def _form(labels, edges):
    """One form for all isomorphic graphs: the smallest label row and edge matrix."""
    forms = []
    for order in permutations(range(len(labels))):
        matrix = [[""] * len(labels) for _ in labels]
        for u, v, lab in edges:
            a, b = order.index(u), order.index(v)
            matrix[a][b] = matrix[b][a] = lab
        forms.append((tuple(labels[i] for i in order), tuple(map(tuple, matrix))))
    return min(forms)


def _connected_subgraphs(labels, edges, max_edges):
    found = set()
    for size in range(1, max_edges + 1):
        for chosen in combinations(edges, size):
            nodes = set(chosen[0][:2])
            for _ in chosen:
                for u, v, _lab in chosen:
                    if nodes & {u, v}:
                        nodes |= {u, v}
            if all(u in nodes for u, _v, _lab in chosen):
                nodes = sorted(nodes)
                found.add(_form([labels[i] for i in nodes],
                                [(nodes.index(u), nodes.index(v), lab)
                                 for u, v, lab in chosen]))
    return found


def test_frequent_subgraphs_match_all_connected_edge_sets():
    rng = np.random.RandomState(0)
    largest = 0
    for _ in range(6):
        graphs = []
        for _ in range(5):
            labels = [str(c) for c in rng.choice(["A", "B"], 5)]
            graphs.append((labels, [(u, v, str(rng.choice(["x", "y"])))
                                    for u, v in combinations(range(5), 2)
                                    if rng.rand() < 0.5]))
        counts = Counter(f for g in graphs for f in _connected_subgraphs(*g, 4))
        expected = {f: c for f, c in counts.items() if c >= 2}
        mined = frequent_subgraphs(graphs, min_support=0.4, max_edges=4)
        got = {_form(p.node_labels, [(i, j, lab) for (i, j), lab in p.edges.items()]): c
               for p, c in mined}
        assert got == expected and len(mined) == len(expected)
        largest = max([largest] + [len(p.edges) for p, _ in mined])
    assert largest == 4
