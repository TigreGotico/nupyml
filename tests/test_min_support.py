"""Every miner against brute force, down to a ``min_support`` of 0."""
import sys
from itertools import chain, combinations, permutations

import numpy as np
import pytest

from nupyml.patterns._support import min_count
from nupyml.patterns.frequent_subgraphs import frequent_subgraphs
from nupyml.patterns.gsp import gsp
from nupyml.patterns.prefixspan import prefixspan
from nupyml.patterns.rulegrowth import rulegrowth
from nupyml.patterns.rules import apriori, association_rules, eclat, fpgrowth

# (min_support, the number of rows of 4 that a pattern then needs)
THRESHOLDS = [(0, 1), (1e-12, 1), (0.25, 1), (0.3, 2), (0.5, 2), (0.75, 3), (1.0, 4)]


def random_rows(seed):
    """Four short rows over three items; a row can be empty and can repeat an item."""
    rng = np.random.RandomState(seed)
    return [[str(i) for i in rng.choice(list("abc"), rng.randint(0, 5))]
            for _ in range(4)]


def parts(row):
    """Each non-empty selection of positions of ``row``, in order."""
    return chain.from_iterable(combinations(row, r) for r in range(1, len(row) + 1))


def counted(patterns_of_each_row, need):
    """``{pattern: number of rows}`` for the patterns in ``need`` rows or more."""
    counts = {}
    for patterns in patterns_of_each_row:
        for pattern in patterns:
            counts[pattern] = counts.get(pattern, 0) + 1
    return {p: c for p, c in counts.items() if c >= need}


@pytest.mark.parametrize("min_support, need", THRESHOLDS)
@pytest.mark.parametrize("miner", [apriori, fpgrowth, eclat])
def test_itemset_miner_equals_brute_force(miner, min_support, need):
    for seed in range(20):
        rows = random_rows(seed)
        want = counted([{frozenset(p) for p in parts(row)} for row in rows], need)
        assert miner(rows, min_support) == {p: c / 4 for p, c in want.items()}, seed


@pytest.fixture
def bounded_gsp(monkeypatch):
    """Fail after a fixed number of row scans, so a search that does not end fails."""
    module = sys.modules["nupyml.patterns.gsp"]
    scans = [0]
    real = module._is_subsequence

    def scan(pattern, sequence):
        scans[0] += 1
        # four rows of length 4 over 3 items: below 200 candidates, 4 rows each
        assert scans[0] <= 5_000, "gsp grows patterns that are in no row"
        return real(pattern, sequence)

    monkeypatch.setattr(module, "_is_subsequence", scan)
    return scans


@pytest.mark.parametrize("min_support, need", THRESHOLDS)
@pytest.mark.parametrize("miner", [gsp, prefixspan])
def test_sequence_miner_equals_brute_force(bounded_gsp, miner, min_support, need):
    for seed in range(20):
        rows = random_rows(seed)
        bounded_gsp[0] = 0
        got = miner(rows, min_support)
        assert dict(got) == counted([set(parts(row)) for row in rows], need), seed
        assert len(got) == len(dict(got))


def rules_of(row):
    """Each ``(A, B)`` with all of A at or before a point and all of B after it."""
    return {(frozenset(a), frozenset(b))
            for cut in range(1, len(row))
            for a in parts(sorted(set(row[:cut])))
            for b in parts(sorted(set(row[cut:]) - set(a)))}


# rulegrowth refuses 0
@pytest.mark.parametrize("min_support, need", THRESHOLDS[1:])
def test_rulegrowth_equals_brute_force(min_support, need):
    for seed in range(20):
        rows = random_rows(seed)
        got = rulegrowth(rows, min_support, min_confidence=0)
        want = counted([rules_of(row) for row in rows], need)
        assert {(r["antecedent"], r["consequent"]): r["support"] for r in got} \
            == {rule: c / 4 for rule, c in want.items()}, seed


def canonical(labels, edges):
    """The same value for two labelled graphs that are isomorphic."""
    return min((tuple(labels[order.index(i)] for i in range(len(labels))),
                tuple(sorted((*sorted((order[u], order[v])), lab) for u, v, lab in edges)))
               for order in permutations(range(len(labels))))


def connected_subgraphs(graph, max_edges):
    labels, edges = graph
    found = set()
    for size in range(1, max_edges + 1):
        for chosen in combinations(edges, size):
            nodes = set(chosen[0][:2])
            for _round in chosen:
                for u, v, _lab in chosen:
                    if u in nodes or v in nodes:
                        nodes |= {u, v}
            if any(u not in nodes for u, _v, _lab in chosen):
                continue
            nodes = sorted(nodes)
            found.add(canonical([labels[n] for n in nodes],
                                [(nodes.index(u), nodes.index(v), lab) for u, v, lab in chosen]))
    return found


def random_graph(rng):
    edges = [(u, v, str(rng.choice(["-", "="])))
             for u, v in combinations(range(4), 2) if rng.rand() < 0.4]
    return [str(x) for x in rng.choice(["C", "O"], 4)], edges


@pytest.mark.parametrize("min_support, need", THRESHOLDS)
def test_frequent_subgraphs_equals_brute_force(min_support, need):
    for seed in range(5):
        rng = np.random.RandomState(seed)
        graphs = [random_graph(rng) for _ in range(4)]
        got = frequent_subgraphs(graphs, min_support, max_edges=3)
        found = {canonical(p.node_labels, [(u, v, lab) for (u, v), lab in p.edges.items()]): c
                 for p, c in got}
        assert found == counted([connected_subgraphs(g, 3) for g in graphs], need), seed
        assert len(got) == len(found)


def test_rules_from_a_support_of_zero():
    """An itemset in no row would divide by its support of 0."""
    rules = association_rules(apriori([["a", "b"], ["c"]], 0), min_confidence=0, min_lift=0)
    assert {(r["antecedent"], r["consequent"]) for r in rules} \
        == {(frozenset("a"), frozenset("b")), (frozenset("b"), frozenset("a"))}


@pytest.mark.parametrize("value", [2, 1.5, -0.1, -1, float("nan"), float("inf")])
@pytest.mark.parametrize("miner, data", [
    (apriori, [["a", "b"], ["c"]]),
    (fpgrowth, [["a", "b"], ["c"]]),
    (eclat, [["a", "b"], ["c"]]),
    (gsp, [["a", "b"], ["c"]]),
    (prefixspan, [["a", "b"], ["c"]]),
    (frequent_subgraphs, [(["C", "O"], [(0, 1, "-")])]),
    (rulegrowth, [["a", "b"], ["c"]]),
])
def test_a_min_support_that_is_no_fraction_is_refused(bounded_gsp, miner, data, value):
    with pytest.raises(ValueError, match=r"a fraction of the rows.*count / number_of_rows"):
        miner(data, value)


@pytest.mark.parametrize("miner", [apriori, fpgrowth, eclat, gsp, prefixspan, rulegrowth])
def test_a_rounding_error_beyond_the_range_is_accepted(miner):
    """A sweep of thresholds can end just above 1, and a difference just below 0."""
    top = np.arange(0.2, 1.05, 0.1)[-1]
    assert top > 1
    rows = [["a", "b"], ["a", "b"], ["a"]]
    assert miner(rows, top) == miner(rows, 1.0)
    assert min_count(top, 10 ** 8) == 10 ** 8        # the product is above 10 ** 8 by 1e-8
    if miner is not rulegrowth:
        assert miner(rows, 0.3 - 0.1 * 3) == miner(rows, 0)
