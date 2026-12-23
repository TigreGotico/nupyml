"""Risk-controlling prediction sets and learn then test."""
import numpy as np
import pytest
from scipy import optimize, stats

from nupyml.calibration import (learn_then_test, rcps_threshold, risk_p_value,
                                risk_upper_bound)

METHODS = ["wsr", "hb", "hoeffding", "binomial"]


def h1(t, r):
    out = 0.0
    if t > 0:
        out += t * np.log(t / r)
    if t < 1:
        out += (1 - t) * np.log((1 - t) / (1 - r))
    return out


def hb_by_hand(total, n, risk):
    """Equation 1 of Learn then Test, one scalar at a time."""
    return min(1.0, np.exp(-n * h1(min(total / n, risk), risk)),
               np.e * stats.binom.cdf(np.ceil(total), n, risk))


def test_hoeffding_bound_closed_form():
    losses = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    expected = 0.1 + np.sqrt(np.log(1 / 0.05) / 20)
    assert risk_upper_bound(losses, 0.05, "hoeffding") == pytest.approx(expected)
    assert risk_upper_bound(np.ones(3), 0.05, "hoeffding") == 1.0


@pytest.mark.parametrize("delta", [0.01, 0.4])
def test_hoeffding_bound_uses_delta(delta):
    losses = np.r_[np.ones(2), np.zeros(48)]
    expected = 0.04 + np.sqrt(np.log(1 / delta) / 100)
    assert risk_upper_bound(losses, delta, "hoeffding") == pytest.approx(expected)


@pytest.mark.parametrize("k,n", [(0, 1), (0, 30), (3, 30), (29, 30), (30, 30)])
def test_binomial_bound_is_clopper_pearson(k, n):
    losses = np.r_[np.ones(k), np.zeros(n - k)]
    expected = stats.binomtest(k, n, alternative="less").proportion_ci(
        0.9, method="exact").high
    assert risk_upper_bound(losses, 0.1, "binomial") == pytest.approx(expected)


@pytest.mark.parametrize("k", [0, 2, 17])
def test_binomial_p_value_is_the_exact_test(k):
    losses = np.r_[np.ones(k), np.zeros(40 - k)]
    expected = stats.binomtest(k, 40, 0.2, alternative="less").pvalue
    assert risk_p_value(losses, 0.2, "binomial") == pytest.approx(expected)


@pytest.mark.parametrize("seed,alpha", [(0, 0.1), (1, 0.3), (2, 0.6), (3, 0.02)])
def test_hb_p_value_equation(seed, alpha):
    losses = np.random.default_rng(seed).beta(1, 5, size=60)
    expected = hb_by_hand(losses.sum(), 60, alpha)
    assert risk_p_value(losses, alpha) == pytest.approx(expected, rel=1e-12)


def test_hb_ceiling_ignores_round_off():
    # eleven items of loss 7/11 sum to 7.000000000000001, not to 8 errors
    losses = np.full(11, 7 / 11)
    assert losses.sum() > 7
    assert risk_p_value(losses, 0.9) == pytest.approx(
        hb_by_hand(7, 11, 0.9), rel=1e-12)


def test_hoeffding_p_value():
    losses = np.r_[np.ones(5), np.zeros(45)]
    assert risk_p_value(losses, 0.3, "hoeffding") == pytest.approx(
        np.exp(-100 * 0.2 ** 2))
    assert risk_p_value(losses, 0.05, "hoeffding") == 1.0


@pytest.mark.parametrize("seed", range(3))
def test_hb_bound_against_a_grid(seed):
    losses = np.random.default_rng(seed).beta(1, 8, size=40)
    grid = np.linspace(1e-6, 1 - 1e-6, 20001)
    expected = max(r for r in grid
                   if r < losses.mean() or hb_by_hand(losses.sum(), 40, r) >= 0.1)
    assert risk_upper_bound(losses, 0.1, "hb") == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("delta", [0.01, 0.4])
def test_hb_bound_uses_delta(delta):
    losses = np.random.default_rng(4).beta(1, 8, size=40)
    expected = optimize.brentq(
        lambda r: hb_by_hand(losses.sum(), 40, r) - delta, losses.mean(),
        1 - 1e-12, xtol=1e-13)
    assert risk_upper_bound(losses, delta, "hb") == pytest.approx(expected,
                                                                  abs=1e-9)


def wsr_by_hand(losses, delta, grid):
    """Proposition 5 of the RCPS paper with plain loops."""
    n = len(losses)
    bets = []
    previous = 0.25
    for i in range(1, n + 1):
        bets.append(min(1.0, np.sqrt(2 * np.log(1 / delta) / (n * previous))))
        squares = 0.25
        for j in range(1, i + 1):
            mean_j = (0.5 + sum(losses[:j])) / (1 + j)
            squares += (losses[j - 1] - mean_j) ** 2
        previous = squares / (1 + i)
    for risk in grid:
        capital, best = 1.0, 0.0
        for bet, loss in zip(bets, losses):
            capital *= 1 - bet * (loss - risk)
            best = max(best, capital)
        if best > 1 / delta:
            return risk
    return 1.0


@pytest.mark.parametrize("seed,binary", [(0, False), (1, False), (2, True)])
def test_wsr_bound_against_loops(seed, binary):
    rng = np.random.default_rng(seed)
    losses = ((rng.random(30) < 0.15).astype(float) if binary
              else rng.beta(2, 9, size=30))
    grid = np.linspace(0, 1, 5001)
    expected = wsr_by_hand(losses, 0.1, grid)
    assert risk_upper_bound(losses, 0.1, "wsr") == pytest.approx(expected,
                                                                 abs=3e-4)


def wsr_by_root(losses, delta):
    """Proposition 5 of the RCPS paper with plain loops and a root finder."""
    n = len(losses)
    bets, total, squares, variance = [], 0.0, 0.0, 0.25
    for i, loss in enumerate(losses, 1):
        bets.append(min(1.0, np.sqrt(2 * np.log(1 / delta) / (n * variance))))
        total += loss
        squares += (loss - (0.5 + total) / (1 + i)) ** 2
        variance = (0.25 + squares) / (1 + i)

    def excess(risk):
        capital, best = 1.0, 0.0
        for bet, loss in zip(bets, losses):
            capital *= 1 - bet * (loss - risk)
            best = max(best, capital)
        return best - 1 / delta

    return optimize.brentq(excess, 0, 1, xtol=1e-13)


@pytest.mark.parametrize("delta", [0.01, 0.3])
def test_wsr_bound_with_bets_below_one(delta):
    # 400 items keep the bets below their cap of 1, so each term of the bet counts
    losses = np.random.default_rng(5).beta(2, 3, size=400)
    assert risk_upper_bound(losses, delta, "wsr") == pytest.approx(
        wsr_by_root(losses.tolist(), delta), abs=1e-9)


def test_wsr_is_tighter_than_hb_for_small_variance():
    losses = np.full(200, 0.05)
    assert (risk_upper_bound(losses, 0.1, "wsr")
            < risk_upper_bound(losses, 0.1, "hb"))


@pytest.mark.parametrize("method", METHODS)
def test_columns_are_independent_and_one_item_works(method):
    table = (np.random.default_rng(0).random((25, 3)) < 0.2).astype(float)
    bound = risk_upper_bound(table, 0.1, method)
    assert bound.shape == (3,)
    for j in range(3):
        assert bound[j] == pytest.approx(
            risk_upper_bound(table[:, j], 0.1, method))
    assert 0 < risk_upper_bound([0.0], 0.1, method) <= 1
    assert risk_upper_bound([1.0], 0.1, method) == 1.0


def detector_losses(scores, lambdas):
    """Loss 1 for a wake word whose score is below the threshold 1 - lambda."""
    return (scores[:, None] < 1 - lambdas[None, :]).astype(float)


@pytest.mark.parametrize("method", METHODS)
def test_rcps_picks_the_first_bound_below_alpha(method):
    scores = np.random.default_rng(3).beta(8, 2, size=400)
    lambdas = np.linspace(0, 1, 51)
    losses = detector_losses(scores, lambdas)
    bounds = [risk_upper_bound(losses[:, j], 0.1, method) for j in range(51)]
    expected = next(lambdas[j] for j in range(51)
                    if all(b < 0.1 for b in bounds[j:]))
    assert rcps_threshold(losses, lambdas, 0.1, 0.1, method) == expected


def test_rcps_uses_delta():
    # column j has 40 - j errors in 200 items
    lambdas = np.arange(41)
    losses = (np.arange(200)[:, None] < 40 - lambdas[None, :]).astype(float)
    chosen = []
    for delta in (0.01, 0.5):
        high = [stats.binomtest(40 - j, 200, alternative="less").proportion_ci(
            1 - delta, method="exact").high for j in lambdas]
        expected = next(j for j in lambdas if high[j] < 0.1)
        assert rcps_threshold(losses, lambdas, 0.1, delta, "binomial") == expected
        chosen.append(expected)
    assert chosen[0] > chosen[1]


def test_rcps_needs_every_larger_lambda_to_pass():
    # the betting bound is not monotone in the losses: three items that improve
    # to 0 add variance and raise the bound, although the mean falls
    losses = np.full((1000, 2), 0.9)
    losses[:3, 1] = 0
    alpha = 0.901306
    grid = [alpha - 2e-5, alpha, alpha + 2e-5]
    assert wsr_by_hand(losses[:, 0].tolist(), 0.3, grid) < alpha
    assert wsr_by_hand(losses[:, 1].tolist(), 0.3, grid) > alpha
    with pytest.raises(ValueError, match="no lambda"):
        rcps_threshold(losses, [0, 1], alpha, 0.3, "wsr")


def test_rcps_is_strict_and_raises_when_nothing_passes():
    losses = np.zeros((10, 2))
    bound = risk_upper_bound(np.zeros(10), 0.1, "hoeffding")
    with pytest.raises(ValueError, match="no lambda"):
        rcps_threshold(losses, [0, 1], bound, 0.1, "hoeffding")
    assert rcps_threshold(losses, [0, 1], bound + 1e-9, 0.1, "hoeffding") == 0


@pytest.mark.parametrize("method", ["wsr", "hb", "binomial"])
def test_rcps_coverage_on_many_resamples(method):
    # score ~ uniform, so the true risk at lambda is exactly 1 - lambda
    rng = np.random.default_rng(0)
    lambdas = np.linspace(0, 1, 101)
    violations = 0
    for _ in range(400):
        losses = detector_losses(rng.random(150), lambdas)
        chosen = rcps_threshold(losses, lambdas, 0.2, 0.1, method)
        violations += 1 - chosen > 0.2 + 1e-12
    # 0.1 plus three standard errors of a share of 400
    assert violations / 400 <= 0.145


def test_bonferroni_compares_with_delta_over_columns():
    table = np.zeros((40, 4))
    table[:2, 1] = 1
    table[:6, 2] = 1
    table[:20, 3] = 1
    for delta in (0.01, 0.1, 0.4):
        expected = [j for j in range(4) if stats.binom.cdf(
            table[:, j].sum(), 40, 0.2) <= delta / 4]
        got = learn_then_test(table, 0.2, delta, method="binomial")
        assert got.tolist() == expected


def table_with_errors(errors, n=100):
    table = np.zeros((n, len(errors)))
    for j, k in enumerate(errors):
        table[:k, j] = 1
    return table


def test_fixed_sequence_stops_at_the_first_failure():
    # pass, pass, fail, pass, pass, fail at alpha 0.2
    table = table_with_errors([0, 1, 50, 0, 2, 60])
    run = lambda starts: learn_then_test(
        table, 0.2, 0.1, correction="fixed_sequence", starts=starts).tolist()
    assert run(None) == [0, 1]
    assert run([3]) == [3, 4]
    assert run([0, 1, 3]) == [0, 1, 3, 4]
    assert run([2]) == []
    assert run([4, 0]) == [0, 1, 4]
    assert learn_then_test(table, 0.2).tolist() == [0, 1, 3, 4]


def test_fixed_sequence_splits_delta_between_starts():
    table = table_with_errors([11, 0], n=100)
    p = risk_p_value(table[:, 0], 0.2, "binomial")
    args = dict(method="binomial", correction="fixed_sequence")
    assert learn_then_test(table, 0.2, 1.5 * p, **args).tolist() == [0, 1]
    assert learn_then_test(table, 0.2, 1.5 * p, starts=[0, 1],
                           **args).tolist() == [1]


def test_fixed_sequence_counts_a_repeated_start_once():
    table = table_with_errors([11, 0], n=100)
    p = risk_p_value(table[:, 0], 0.2, "binomial")
    assert learn_then_test(table, 0.2, 1.5 * p, method="binomial",
                           correction="fixed_sequence",
                           starts=[0, 0]).tolist() == [0, 1]


@pytest.mark.parametrize("correction,starts", [("bonferroni", None),
                                               ("fixed_sequence", None),
                                               ("fixed_sequence", [0, 5])])
def test_learn_then_test_family_wise_error(correction, starts):
    # every column has a true risk just above alpha, so any pass is an error
    rng = np.random.default_rng(1)
    errors = 0
    for _ in range(1000):
        table = (rng.random((100, 10)) < 0.2001).astype(float)
        errors += len(learn_then_test(table, 0.2, 0.1, "binomial", correction,
                                      starts)) > 0
    # 0.1 plus three standard errors of a share of 1000
    assert errors / 1000 <= 0.129


@pytest.mark.parametrize("bad", [[], [[]], [np.nan], [-0.1], [1.1],
                                 np.zeros((2, 2, 2))])
def test_bad_losses(bad):
    with pytest.raises(ValueError, match="losses"):
        risk_upper_bound(bad)
    with pytest.raises(ValueError, match="losses"):
        risk_p_value(bad, 0.1)


def test_bad_arguments():
    table = np.zeros((5, 2))
    for level in (0, 1, -1, np.nan):
        with pytest.raises(ValueError, match="delta"):
            risk_upper_bound(table, level)
        with pytest.raises(ValueError, match="delta"):
            learn_then_test(table, 0.1, level)
        with pytest.raises(ValueError, match="alpha"):
            risk_p_value(table, level)
        with pytest.raises(ValueError, match="alpha"):
            rcps_threshold(table, [0, 1], level)
    for call in (risk_upper_bound, lambda x, **k: risk_p_value(x, 0.1, **k)):
        with pytest.raises(ValueError, match="unknown method"):
            call(table, method="clt")
        with pytest.raises(ValueError, match="0 or 1"):
            call(table + 0.5, method="binomial")
    for lambdas in ([1, 0], [0, 0], [0, np.nan], [0, 1, 2]):
        with pytest.raises(ValueError, match="lambdas"):
            rcps_threshold(table, lambdas, 0.5)
    with pytest.raises(ValueError, match="must not rise"):
        rcps_threshold([[0, 1]], [0, 1], 0.5)
    with pytest.raises(ValueError, match="shape"):
        learn_then_test(np.zeros(5), 0.1)
    with pytest.raises(ValueError, match="correction"):
        learn_then_test(table, 0.1, correction="holm")
    with pytest.raises(ValueError, match="starts"):
        learn_then_test(table, 0.1, starts=[0])
    for starts in ([], [2], [-1], [0.5]):
        with pytest.raises(ValueError, match="starts"):
            learn_then_test(table, 0.1, correction="fixed_sequence",
                            starts=starts)


def test_same_input_gives_same_output():
    table = np.random.default_rng(0).random((50, 4))
    np.testing.assert_array_equal(risk_upper_bound(table),
                                  risk_upper_bound(table.copy()))
