"""SPRT and the betting confidence sequence.

The SPRT values are closed forms: Wald's limits, and the gambler's ruin
probability for a walk of equal steps. The interval values come from
``confseq.betting.hedged_cs`` of the authors, package confseq 0.0.11.
"""
import numpy as np
import pytest

from nupyml.persistence import load, save
from nupyml.stats import SPRT, BettingConfidenceSequence
from nupyml.utils.estimator_checks import check_estimator

STEP = np.log(1.5)          # |llr| of one 0/1 value for p0 = 0.4 against p1 = 0.6


def bernoulli_llr(x):
    return np.where(np.asarray(x) == 1, STEP, -STEP)


# log(19) / log(1.5) = 7.26, so the net count of ones must reach 8.
@pytest.mark.parametrize("value, decision", [(1, 1), (0, 0)])
def test_sprt_stops_at_the_first_crossing(value, decision):
    test = SPRT().update(bernoulli_llr([value] * 7))
    assert (test.decision_, test.n_) == (None, 7)
    test.update(bernoulli_llr([value] * 5))
    assert (test.decision_, test.n_) == (decision, 8)
    assert test.llr_ == pytest.approx(8 * STEP * (1 if value else -1))


@pytest.mark.parametrize("llr, decision", [
    (np.log(8) + 1e-9, 1), (np.log(8) - 1e-9, None),
    (np.log(2 / 9) - 1e-9, 0), (np.log(2 / 9) + 1e-9, None),
    # a sum equal to a limit stops the test
    (np.log((1 - 0.2) / 0.1), 1), (np.log(0.2 / (1 - 0.1)), 0),
])
def test_sprt_limits_are_wald_limits(llr, decision):
    # alpha = 0.1, beta = 0.2: log((1 - 0.2) / 0.1) and log(0.2 / (1 - 0.1))
    assert SPRT(alpha=0.1, beta=0.2).update(llr).decision_ == decision


@pytest.mark.parametrize("llr, decision", [([-10.0, 30.0], 0), ([10.0, -30.0], 1)])
def test_sprt_takes_the_first_crossing_of_a_batch(llr, decision):
    test = SPRT().update(llr)
    assert (test.decision_, test.n_, test.llr_) == (decision, 1, llr[0])


@pytest.mark.filterwarnings("error")
def test_sprt_huge_ratios_after_the_stop_do_not_warn():
    test = SPRT().update([-1e308, -1e308])
    assert (test.decision_, test.n_, test.llr_) == (0, 1, -1e308)


def test_sprt_decision_is_final_until_reset():
    test = SPRT().update(10.0)
    test.update(-100.0)
    assert (test.decision_, test.n_, test.llr_) == (1, 1, 10.0)
    test.reset().update(-10.0)
    assert (test.decision_, test.n_, test.llr_) == (0, 1, -10.0)


def test_sprt_error_rate_on_simulated_streams():
    # With the walk at +-8 steps, P(accept H1 | p = 0.4) = 1 / (1 + 1.5 ** 8).
    exact = 1 / (1 + 1.5 ** 8)
    rng = np.random.RandomState(0)
    runs = 4000
    wrong = sum(SPRT().update(bernoulli_llr(rng.rand(2000) < 0.4)).decision_ == 1
                for _ in range(runs))
    assert abs(wrong / runs - exact) < 4 * np.sqrt(exact * (1 - exact) / runs)
    assert exact < 0.05


@pytest.mark.parametrize("data, alpha, c, grid, expected", [
    (np.random.RandomState(0).beta(10, 30, 400), 0.05, 0.5, 1000,
     {1: (0.0, 1.0), 5: (0.073, 0.782), 30: (0.194, 0.41), 100: (0.218, 0.296),
      400: (0.234, 0.26)}),
    ((np.random.RandomState(1).rand(400) < 0.8).astype(float), 0.1, 0.75, 200,
     {1: (0.0, 1.0), 5: (0.475, 1.0), 30: (0.74, 0.98), 100: (0.74, 0.935),
      400: (0.74, 0.89)}),
])
def test_interval_matches_confseq(data, alpha, c, grid, expected):
    for n, (low, high) in expected.items():
        cs = BettingConfidenceSequence(alpha=alpha, c=c, grid=grid).update(data[:n])
        assert (cs.lower_, cs.upper_) == pytest.approx((low, high), abs=1e-9), n
        assert cs.n_ == n
        assert cs.mean_ == pytest.approx(data[:n].mean())


@pytest.mark.parametrize("make", [SPRT, BettingConfidenceSequence])
def test_one_at_a_time_equals_one_batch(make):
    data = np.random.RandomState(2).rand(60)
    if make is SPRT:
        data = data - 0.45
    single, batch = make(), make().update(data)
    for value in data:
        single.update(value)
    assert vars(single).keys() == vars(batch).keys()
    for name, value in vars(batch).items():
        if value is None:
            assert vars(single)[name] is None
        else:
            np.testing.assert_allclose(vars(single)[name], value, rtol=1e-12)


def test_long_batch_crosses_the_block_border():
    # grid 2 ** 19 gives blocks of one row, so each value is its own block.
    data = np.random.RandomState(3).rand(20)
    fine = BettingConfidenceSequence(grid=2 ** 19).update(data)
    coarse = BettingConfidenceSequence(grid=2 ** 10).update(data)
    assert coarse.lower_ <= fine.lower_ < coarse.lower_ + 2 ** -10
    assert coarse.upper_ - 2 ** -10 < fine.upper_ <= coarse.upper_


def test_true_mean_is_covered_at_all_times():
    rng = np.random.RandomState(4)
    missed = 0
    for _ in range(300):
        # running intersection: the last interval holds the mean only if each one did
        cs = BettingConfidenceSequence(alpha=0.1, grid=100).update(rng.rand(300) < 0.3)
        missed += not cs.lower_ <= 0.3 <= cs.upper_
    assert missed / 300 <= 0.1


def test_interval_narrows_and_stays_on_constant_input():
    cs = BettingConfidenceSequence()
    widths = []
    for n in (10, 100, 1000):
        cs.update(np.full(n, 0.5))
        assert cs.lower_ < 0.5 < cs.upper_
        widths.append(cs.upper_ - cs.lower_)
    assert widths[0] > widths[1] > widths[2]


@pytest.mark.parametrize("make", [SPRT, BettingConfidenceSequence])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, [], [[0.1, 0.2], [0.3, 0.4]]])
def test_bad_values(make, bad):
    with pytest.raises(ValueError):
        make().update(bad)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_interval_needs_values_in_unit_range(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        BettingConfidenceSequence().update([0.5, bad])


@pytest.mark.parametrize("test", [
    SPRT(alpha=0), SPRT(beta=0), SPRT(alpha=0.6, beta=0.5),
    BettingConfidenceSequence(alpha=1), BettingConfidenceSequence(c=1),
    BettingConfidenceSequence(grid=0),
])
def test_bad_parameters(test):
    with pytest.raises(ValueError):
        test.update(0.5)


def test_interval_needs_an_integer_grid():
    with pytest.raises(ValueError, match="grid must be an integer"):
        BettingConfidenceSequence(grid=10.0).update(0.5)


@pytest.mark.parametrize("grid", [5, 20])
def test_interval_grid_change_needs_reset(grid):
    cs = BettingConfidenceSequence(grid=10).update(0.5)
    cs.grid = grid
    with pytest.raises(ValueError, match="reset"):
        cs.update(0.5)
    assert cs.n_ == 1
    assert cs.reset().update(0.5).n_ == 1


@pytest.mark.parametrize("make", [SPRT, BettingConfidenceSequence])
def test_fit_starts_again(make):
    data = np.random.RandomState(6).rand(50) * 0.1
    refitted = make().update(data[::-1] + 0.5).fit(data)
    for name, value in vars(make().update(data)).items():
        np.testing.assert_array_equal(vars(refitted)[name], value)


@pytest.mark.parametrize("make", [SPRT, BettingConfidenceSequence])
def test_conformance_and_save_load(make, tmp_path):
    check_estimator(make())
    data = np.random.RandomState(5).rand(40) * 0.2
    est = make().update(data[:20])
    save(est, tmp_path / "model.npz")
    loaded = load(tmp_path / "model.npz")
    est.update(data[20:])
    loaded.update(data[20:])
    for name, value in vars(est).items():
        np.testing.assert_array_equal(vars(loaded)[name], value)
