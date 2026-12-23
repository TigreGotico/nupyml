"""select_tbats: the parts it finds, and that the compared models are not better.

``arma_order`` is compared with ``auto_arima(x, stationary=True, trend="n",
seasonal=False)`` of pmdarima. Two of the 15 series that were tried are left out: there
the exact likelihood and the plain AIC of pmdarima give another order.
"""
import numpy as np
import pytest
from scipy.signal import lfilter

from nupyml.timeseries import TBATS, select_tbats
from nupyml.timeseries.select_tbats import _arma_aicc, _significant_waves, arma_order

T = np.arange(120)


def wave(k, period, t=T):
    return np.sin(2 * np.pi * k * t / period)


def noise(seed, n=120):
    return np.random.RandomState(seed).randn(n)


def test_two_seasons_with_their_waves():
    y = 100 + 6 * wave(1, 7) + 4 * wave(2, 7) + 8 * wave(1, 20) + noise(0) * .3
    model = select_tbats(y, (7, 20), arma=False)
    assert model.periods == (7, 20)
    assert model.n_harmonics == (2, 1)


@pytest.mark.parametrize("seed, periods, waves, trend, aic", [
    (0, (7, 30), (3, 1), "linear", 1335.0),
    (1, (12,), (2,), None, 1308.4),
])
def test_against_the_choice_of_the_tbats_package(seed, periods, waves, trend, aic):
    """``TBATS(seasonal_periods=periods).fit(y)`` of ``tbats`` 1.2.1 chose these parts.

    It prefers no trend for the second series. Here a damped trend has a lower AIC.
    """
    t = np.arange(240)
    if seed == 0:
        y = 100 + .5 * t + 6 * wave(1, 7, t) + 8 * np.cos(2 * np.pi * t / 30)
    else:
        y = 100 + 6 * wave(1, 12, t) + 4 * np.cos(4 * np.pi * t / 12)
    model = select_tbats(np.round(y + noise(seed, 240), 3), periods)
    assert model.n_harmonics == waves
    assert model.arma_order == (0, 0)
    assert model.trend == ("linear" if trend else "damped")
    assert model.aic_ < aic


def test_noise_has_no_season():
    assert select_tbats(100 + noise(0)).periods == ()


def test_a_season_that_grows_with_the_level_gets_a_transform():
    y = np.exp(3 + .01 * T + .5 * wave(1, 12) + .05 * noise(0))
    model = select_tbats(y, arma=False)
    assert model.box_cox_lambda is None and model.lambda_ < .3
    assert model.trend in ("linear", "damped")


def test_a_series_with_negative_values_has_no_transform():
    model = select_tbats(5 * wave(1, 12) + noise(1) * .3, arma=False)
    assert model.box_cox_lambda == 1 and model.periods == (12,)


@pytest.fixture(scope="module")
def chosen():
    """A series with ARMA errors, and the model for it."""
    d = lfilter([1, .8], [1], np.random.RandomState(3).randn(120))
    y = 60 + 5 * wave(1, 12) + 3 * wave(2, 12) + d
    return y, select_tbats(y)


def test_no_other_trend_transform_or_season_gives_a_lower_aic(chosen):
    y, _ = chosen
    model = select_tbats(y, arma=False)
    others = [dict(trend=trend, box_cox_lambda=lam) for trend in (None, "linear", "damped")
              for lam in (1, None)]
    for other in others + [other | dict(periods=()) for other in others]:
        assert TBATS(**model.get_params() | other).fit(y).aic_ >= model.aic_, other


def test_arma_errors_lower_the_aic(chosen):
    y, model = chosen
    without = select_tbats(y, arma=False)
    assert model.arma_order == arma_order(without.resid_) != (0, 0)
    assert model.aic_ < without.aic_


def test_the_parameters_of_the_result_fit_the_same_model(chosen):
    y, model = chosen
    again = TBATS(**model.get_params()).fit(y)
    assert again.forecast(5) == pytest.approx(model.forecast(5))


def test_f_tests_find_the_waves():
    level = np.cumsum(noise(5)) * .05
    z = level + 3 * wave(1, 12) + 2 * wave(2, 12) + wave(3, 12) + noise(6) * .2
    assert _significant_waves(z, (12,)) == [3]
    assert _significant_waves(3 * wave(1, 7.5) + noise(7) * .2, (7.5,)) == [1]
    assert _significant_waves(noise(8), (12, 5)) == [1, 1]
    assert _significant_waves(np.zeros(120), (12,)) == [1]
    assert _significant_waves(3 * wave(1, 12)[:20] + noise(9, 20) * .1, (12,)) == [1]


def test_waves_of_a_shorter_season_are_not_found_again():
    """Period 12 divides 24, so the second wave of 24 is the first wave of 12."""
    z = 5 * wave(1, 12) + 3 * wave(1, 24) + noise(1) * .1
    assert _significant_waves(z, (12, 24)) == [1, 1]


@pytest.mark.parametrize("ar, ma, seed, order", [
    ([], [], 0, (0, 0)), ([], [], 1, (0, 0)), ([], [], 2, (0, 0)),
    ([.7], [], 0, (2, 1)), ([.7], [], 1, (1, 0)), ([.7], [], 2, (1, 0)),
    ([], [.6], 0, (1, 2)), ([], [.6], 1, (0, 1)), ([], [.6], 2, (0, 1)),
    ([.5, -.4], [], 1, (3, 0)), ([.5, -.4], [], 2, (2, 0)),
    ([.7], [.5], 1, (1, 1)), ([.7], [.5], 2, (1, 1)),
])
def test_arma_order_equals_pmdarima(ar, ma, seed, order):
    assert arma_order(lfilter(np.r_[1, ma], np.r_[1, -np.array(ar)], noise(seed, 300))) == order


def test_the_aicc_of_an_ar_model_has_a_closed_form():
    x = lfilter([1], [1, -.6], noise(0, 200))
    phi = x[1:] @ x[:-1] / (x[:-1] @ x[:-1])
    squares = x[0] ** 2 + np.sum((x[1:] - phi * x[:-1]) ** 2)
    expected = 200 * np.log(squares / 200) + 2 * 2 * 200 / (200 - 3)
    assert _arma_aicc(x, 1, 0) == pytest.approx(expected, abs=1e-5)
