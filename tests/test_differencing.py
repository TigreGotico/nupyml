"""Forecasts of series that differencing makes constant, for each ``d`` and ``D``.

A model with no AR and no MA terms forecasts the mean of the differenced series. A
polynomial of degree ``d + D`` plus a seasonal pattern has constant differences, so its
forecast is the series itself, continued.
"""
import numpy as np
import pytest

from nupyml.timeseries import ARIMA, SARIMA
from nupyml.timeseries.arima import integrate

SEASON = np.array([5.0, -2.0, 7.0, 0.5])


def test_sarima_continues_squares():
    forecast = SARIMA(order=(0, 2, 0)).fit(np.arange(30.0) ** 2).forecast(3)
    assert forecast == pytest.approx([900, 961, 1024])


@pytest.mark.parametrize("d, D", [(d, D) for d in range(4) for D in range(3) if d + D])
def test_sarima_continues_a_polynomial_with_a_season(d, D):
    t = np.arange(48.0)
    y = (t / 10) ** (d + D) + 3 * t ** min(d + D, 1)
    if D:
        y += SEASON[np.arange(48) % 4]
    model = SARIMA(order=(0, d, 0), seasonal_order=(0, D, 0, 4)).fit(y[:36])
    assert model.forecast(12) == pytest.approx(y[36:], rel=1e-8)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_arima_continues_a_polynomial(d):
    y = (np.arange(40.0) / 10) ** d
    assert ARIMA(p=1, d=d).fit(y[:30]).forecast(10) == pytest.approx(y[30:], rel=1e-6)


# statsmodels 0.15.0: SARIMAX(y, (0, d, 0), (0, D, 0, 4), trend="c"), smoothed with the
# least-squares constant of SARIMA: the mean of the differenced series without its first
# value, because the regression starts at the second one
Y = [3, 8, 5, 12, 9, 15, 11, 22, 14, 24, 21, 30, 28, 33, 35, 47, 41, 52, 50, 63]


@pytest.mark.parametrize("d, D, expected", [
    (2, 0, [76.941176, 91.823529, 107.647059, 124.411765, 142.117647]),
    (3, 0, [91.3125, 135.25, 195.125, 271.25, 363.9375]),
    (1, 1, [57.642857, 69.285714, 67.928571, 81.571429, 76.857143]),
    (2, 1, [58.153846, 70.461538, 69.923077, 84.538462, 81.461538]),
    (0, 2, [57.181818, 74.181818, 68.181818, 82.181818, 76.545455]),
    (1, 2, [52.7, 69.4, 63.1, 76.8, 61.9]),
])
def test_sarima_forecast_equals_statsmodels(d, D, expected):
    model = SARIMA(order=(0, d, 0), seasonal_order=(0, D, 0, 4)).fit(Y)
    assert model.forecast(5) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("d, D, m", [(0, 0, 4), (1, 0, 4), (2, 0, 4), (0, 1, 4), (2, 2, 3)])
def test_integrate_undoes_the_differences(d, D, m):
    y = np.random.RandomState(0).randn(40)
    z = np.diff(y, d)
    for _ in range(D):
        z = z[m:] - z[:-m]
    assert integrate(z[-8:], y[:-8], d, D, m) == pytest.approx(y[-8:], abs=1e-9)
