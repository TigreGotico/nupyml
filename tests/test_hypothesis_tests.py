"""Rank, variance, table and normality tests of nupyml.stats.

Stored values come from statsmodels 0.15.0 and scikit-posthocs 0.20.0. Exact
p-values are compared with a full enumeration of all arrangements.
"""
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
