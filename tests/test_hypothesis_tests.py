"""Rank, variance, table and normality tests of nupyml.stats.

Stored values come from statsmodels 0.15.0 and scikit-posthocs 0.20.0. Exact
p-values are compared with a full enumeration of all arrangements.
"""
import math
from itertools import combinations, permutations, product

import numpy as np
import pytest
from scipy import stats

from nupyml import stats as ns

# ties on purpose
X = np.array([1.0, 2.0, 2.0, 4.0, 7.0, 7.0, 8.0])
Y = np.array([2.0, 3.0, 5.0, 6.0, 7.0, 9.0])
D = np.array([1.5, -0.5, 2.0, 2.0, -3.0, 4.0, 0.0, 0.5, -0.5, 5.0])


def _sides(null, observed):
    lower = np.mean(np.asarray(null) <= observed + 1e-9)
    upper = np.mean(np.asarray(null) >= observed - 1e-9)
    return {"less": lower, "greater": upper,
            "two-sided": min(1.0, 2 * min(lower, upper))}


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_wilcoxon_exact_with_ties_is_the_enumeration(alternative):
    d = D[D != 0]
    ranks = stats.rankdata(np.abs(d))
    null = [ranks[np.array(s, bool)].sum()
            for s in product([0, 1], repeat=len(d))]
    w, p = ns.wilcoxon(D, alternative=alternative)
    assert w == ranks[d > 0].sum()
    assert p == pytest.approx(_sides(null, w)[alternative])


@pytest.mark.parametrize("correction", [False, True])
def test_wilcoxon_asymptotic_matches_scipy(correction):
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 9, 80).astype(float), rng.integers(0, 9, 80) - 0.0
    ref = stats.wilcoxon(x, y, correction=correction, method="asymptotic",
                         alternative="greater")
    w, p = ns.wilcoxon(x, y, alternative="greater", method="asymptotic",
                       correction=correction)
    assert (w, p) == pytest.approx((ref.statistic, ref.pvalue))


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_mann_whitney_exact_with_ties_is_the_enumeration(alternative):
    both = np.concatenate([X, Y])
    ranks = stats.rankdata(both)
    offset = len(X) * (len(X) + 1) / 2
    null = [ranks[list(c)].sum() - offset
            for c in combinations(range(len(both)), len(X))]
    u, p = ns.mann_whitney_u(X, Y, alternative=alternative)
    assert u == sum((a > b) + 0.5 * (a == b) for a in X for b in Y)
    assert p == pytest.approx(_sides(null, u)[alternative])


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_mann_whitney_asymptotic_matches_scipy(alternative):
    ref = stats.mannwhitneyu(X, Y, alternative=alternative,
                             method="asymptotic")
    assert ns.mann_whitney_u(X, Y, alternative, method="asymptotic") == \
        pytest.approx((ref.statistic, ref.pvalue))


def test_kruskal_wallis():
    groups = [np.array([1.0, 2, 2]), np.array([2.0, 3, 5]),
              np.array([5.0, 6])]
    ref = stats.kruskal(*groups)
    assert ns.kruskal_wallis(*groups, method="asymptotic") == \
        pytest.approx((ref.statistic, ref.pvalue))
    both = np.concatenate(groups)
    h = [stats.kruskal(both[list(o[:3])], both[list(o[3:6])],
                       both[list(o[6:])]).statistic
         for o in permutations(range(8))]
    exact = np.mean(np.array(h) >= ref.statistic - 1e-9)
    assert ns.kruskal_wallis(*groups)[1] == pytest.approx(exact)
    assert ns.kruskal_wallis([1, 1], [1, 1]) == (0.0, 1.0)


def test_friedman_and_nemenyi():
    table = np.array([[31, 27, 24], [31, 28, 18], [45, 29, 46], [21, 18, 48],
                      [42, 36, 24], [32, 17, 40]], float)
    ref = stats.friedmanchisquare(*table.T)
    assert ns.friedman(table, method="asymptotic") == \
        pytest.approx((ref.statistic, ref.pvalue))
    ranks, p = ns.nemenyi(table)
    assert ranks == pytest.approx(stats.rankdata(table, axis=1).mean(axis=0))
    assert p == pytest.approx(np.array(
        [[1.0, 0.193225244219, 0.661763261136],
         [0.193225244219, 1.0, 0.661763261136],
         [0.661763261136, 0.661763261136, 1.0]]), abs=1e-9)


def test_friedman_exact_with_ties_is_the_enumeration():
    table = np.array([[1.0, 2, 3], [2, 2, 5], [1, 4, 3], [3, 5, 9]])
    ranks = stats.rankdata(table, axis=1)
    observed = (ranks.sum(axis=0) ** 2).sum()
    null = [(np.sum(rows, axis=0) ** 2).sum()
            for rows in product(*[list(permutations(r)) for r in ranks])]
    assert ns.friedman(table)[1] == pytest.approx(
        np.mean(np.array(null) >= observed - 1e-9))


def test_cochran_q():
    b = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 0, 0],
                  [1, 0, 1], [1, 1, 0], [1, 0, 0]])
    assert ns.cochran_q(b, method="asymptotic") == pytest.approx(
        (6.333333333333333, 0.042143843509276406))
    observed = (b.sum(axis=0) ** 2).sum()
    null = [(np.sum(rows, axis=0) ** 2).sum()
            for rows in product(*[list(permutations(r)) for r in b])]
    assert ns.cochran_q(b)[1] == pytest.approx(
        np.mean(np.array(null) >= observed))
    assert ns.cochran_q([[1, 1], [0, 0]]) == (0.0, 1.0)
    with pytest.raises(ValueError):
        ns.cochran_q([[0, 2], [1, 0]])


@pytest.mark.parametrize("center", ["mean", "median"])
def test_levene_matches_scipy(center):
    rng = np.random.default_rng(1)
    groups = [rng.exponential(s, size=m) for s, m in ((1, 9), (2, 14), (1, 6))]
    ref = stats.levene(*groups, center=center)
    assert ns.levene(*groups, center=center) == \
        pytest.approx((ref.statistic, ref.pvalue))


def test_bartlett_matches_scipy():
    ref = stats.bartlett(X, Y, D)
    assert ns.bartlett(X, Y, D) == pytest.approx((ref.statistic, ref.pvalue))
    assert ns.bartlett([1, 1], [1, 2]) == (np.inf, 0.0)


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_fisher_matches_scipy(alternative):
    for table in ([[3, 1], [1, 3]], [[8, 2], [1, 5]], [[0, 5], [6, 2]],
                  [[12, 7], [9, 15]]):
        ref = stats.fisher_exact(table, alternative=alternative)
        assert ns.fisher_exact(table, alternative) == \
            pytest.approx((ref.statistic, ref.pvalue))
    assert ns.fisher_exact([[0, 0], [1, 2]])[1] == 1.0


def test_anderson_darling_matches_statsmodels():
    cases = [
        ([2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 9.9, 3.0, 2.5, 4.1, 3.7],
         (0.9989898526958445, 0.00795844194829223)),
        (np.arange(12.0), (0.15302352885304238, 0.9415472601115651)),
        (np.exp([2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 9.9, 3.0, 2.5, 4.1, 3.7]),
         (3.9254725653968165, 1.634525115692118e-10)),
        # the middle two ranges of the p-value approximation
        ([15.5, 13.6, 12.5, 21.0, 16.9, 27.9, 8.5, 10.1, 14.9, 13.5, 22.5, 20.3],
         (0.246966027201017, 0.6903777105301248)),
        ([23.4, 15.4, 12.6, 18.3, 13.3, 16.3, 22.6, 13.9, 14.7, 23.1, 19.2, 20.7],
         (0.3778177220698211, 0.3484511949146636)),
    ]
    for x, ref in cases:
        assert ns.anderson_darling(x) == pytest.approx(ref)
    assert np.isnan(ns.anderson_darling(np.ones(10))[1])


def test_lilliefors():
    x = [2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 9.9, 3.0, 2.5, 4.1, 3.7]
    d, p = ns.lilliefors(x, n_resamples=40_000, random_state=0)
    assert d == pytest.approx(0.24006261283467434)
    # statsmodels interpolates a table: 0.054
    assert p == pytest.approx(0.054, abs=0.006)
    z = (np.sort(x) - np.mean(x)) / np.std(x, ddof=1)
    assert d == pytest.approx(stats.kstest(z, "norm").statistic)


@pytest.mark.parametrize("call", [
    lambda: ns.wilcoxon([1.0, np.nan]),
    lambda: ns.mann_whitney_u([], [1.0]),
    lambda: ns.kruskal_wallis([1.0, 2.0]),
    lambda: ns.levene([1.0, 2.0], [1.0]),
    lambda: ns.friedman([[1.0], [2.0]]),
])
def test_bad_input_raises(call):
    with pytest.raises(ValueError):
        call()


def test_no_information():
    assert ns.wilcoxon([1.0, 2.0], [1.0, 2.0]) == (0.0, 1.0)
    assert ns.mann_whitney_u([1, 1], [1, 1])[1] == 1.0
    assert ns.friedman([[1, 1], [2, 2]]) == (0.0, 1.0)


@pytest.mark.parametrize("k, q_alpha", [(2, 1.960), (3, 2.343), (5, 2.728),
                                        (10, 3.164)])
def test_nemenyi_gives_the_critical_values_of_demsar(k, q_alpha):
    # Demsar (2006), table 5(a): two treatments differ at 0.05 when their mean
    # ranks differ by q_alpha * sqrt(k (k + 1) / (6 n))
    # m rows rank column 0 before column 1, the others are split evenly, so
    # the mean ranks of the two columns differ by m / n
    n = 10_000
    m = 2 * int(round(q_alpha * np.sqrt(k * (k + 1) / (6 * n)) * n / 2))
    table = np.tile(np.arange(k, dtype=float), (n, 1))
    table[m:m + (n - m) // 2, :2] = [1, 0]
    ranks, p = ns.nemenyi(table)
    assert ranks[1] - ranks[0] == pytest.approx(m / n)
    assert p[0, 1] == pytest.approx(0.05, abs=0.001)


def test_levene_has_nothing_to_test_when_distances_are_equal():
    # both values of a pair lie at the same distance from their middle
    rng = np.random.default_rng(0)
    for _ in range(50):
        groups = rng.normal(size=(3, 2))
        for center in ("mean", "median"):
            assert np.isnan(ns.levene(*groups, center=center)).all()


def test_bartlett_constant_groups():
    # the variance of three times 0.1 rounds to a tiny positive number
    assert np.isnan(ns.bartlett([0.1] * 3, [0.7] * 3)).all()
    assert ns.bartlett([0.1] * 3, [1.0, 2.0, 4.0]) == (np.inf, 0.0)


@pytest.mark.parametrize("call", [
    lambda: ns.wilcoxon([1.0, 2.0], [1.0, 2.0], alternative="up"),
    lambda: ns.wilcoxon([np.inf, 1.0], [np.inf, 2.0], method="asymptotic"),
    lambda: ns.fisher_exact([[np.inf, 1], [1, 1]]),
])
def test_more_bad_input_raises(call):
    with pytest.raises(ValueError):
        call()


def test_exact_mann_whitney_has_a_size_limit():
    x = np.arange(300.0)
    with pytest.raises(ValueError, match="GB"):
        ns.mann_whitney_u(x, x + 0.5, method="exact")


def test_auto_method_builds_no_huge_integer(monkeypatch):
    def fail(*args):
        raise AssertionError("factorial of a large number")

    monkeypatch.setattr(math, "factorial", fail)
    monkeypatch.setattr(math, "comb", fail)
    table = np.random.default_rng(0).integers(0, 2, (500, 4))
    assert 0 <= ns.kruskal_wallis(*table.T)[1] <= 1
    assert 0 <= ns.friedman(table)[1] <= 1
    assert 0 <= ns.cochran_q(table)[1] <= 1


def test_friedman_corrects_for_ties():
    table = np.array([[1.0, 1, 2], [3, 4, 4], [1, 2, 3], [5, 5, 6], [2, 1, 1]])
    ref = stats.friedmanchisquare(*table.T)
    assert ns.friedman(table, method="asymptotic") == \
        pytest.approx((ref.statistic, ref.pvalue))


def test_lilliefors_counts_the_observed_sample():
    x = np.r_[np.zeros(30), 100.0]
    assert ns.lilliefors(x, n_resamples=99, random_state=0)[1] == 0.01


def test_fisher_infinite_odds_ratio():
    assert ns.fisher_exact([[2, 0], [1, 3]])[0] == np.inf


def test_fisher_counts_outcomes_of_equal_probability():
    # two outcomes are equally probable on paper and differ by rounding
    assert ns.fisher_exact([[1, 1], [6, 2]])[1] == pytest.approx(1.0)


def _rows(n, ones):
    """n rows of four answers with ``ones`` successes each."""
    rng = np.random.default_rng(0)
    return np.array([rng.permutation([1] * ones + [0] * (4 - ones))
                     for _ in range(n)])


@pytest.mark.parametrize("function, data, method", [
    # 13! / (4! 4! 5!) = 90090 splits, and 252252 with one value more
    (ns.kruskal_wallis, [[1, 2, 7, 9], [3, 4, 8, 12], [5, 6, 10, 11, 13]],
     "exact"),
    (ns.kruskal_wallis, [[1, 2, 7, 9], [3, 4, 8, 12, 14], [5, 6, 10, 11, 13]],
     "asymptotic"),
    # 6^7 = 279936 rank tables, 6^8 = 1679616
    (ns.friedman, [[[1, 2, 3]] * 5 + [[2, 1, 3], [3, 1, 2]]], "exact"),
    (ns.friedman, [[[1, 2, 3]] * 5 + [[2, 1, 3], [3, 1, 2], [1, 3, 2]]],
     "asymptotic"),
    # 4^9 = 262144 tables with the same row sums, 4^10 = 1048576
    (ns.cochran_q, [_rows(9, 1)], "exact"),
    (ns.cochran_q, [_rows(10, 1)], "asymptotic"),
    (ns.cochran_q, [_rows(7, 2)], "exact"),
    (ns.cochran_q, [_rows(8, 2)], "asymptotic"),
])
def test_auto_chooses_by_the_number_of_arrangements(function, data, method):
    other = {"exact": "asymptotic", "asymptotic": "exact"}[method]
    assert function(*data) == function(*data, method=method)
    assert function(*data) != function(*data, method=other)


def test_mann_whitney_auto_is_exact_at_fifty_against_fifty():
    x = np.arange(50.0)
    y = x + 7.5
    assert ns.mann_whitney_u(x, y) == ns.mann_whitney_u(x, y, method="exact")
    assert ns.mann_whitney_u(x, y) != ns.mann_whitney_u(x, y,
                                                        method="asymptotic")
