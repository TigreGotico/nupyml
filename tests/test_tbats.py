"""TBATS against the Python package ``tbats`` and the equations of the model.

The constants come from ``tbats`` 1.2.1: ``Model(ModelParams(...)).fit(y)`` at the given
parameters and at the first state that TBATS finds. ``likelihood`` is
``n log(sum of squares) - 2 (lambda - 1) sum(log y)``.
"""
import numpy as np
import pytest

import nupyml
from nupyml.timeseries import TBATS


def series(n=60):
    t = np.arange(n)
    y = 50 + .2 * t + 6 * np.sin(2 * np.pi * t / 7) + 4 * np.cos(2 * np.pi * t / 12.5)
    return np.round(y + np.random.RandomState(0).randn(n), 2)


def transformed(y, lam):
    return np.log(y) if lam == 0 else (y ** lam - 1) / lam


GAMMAS = ("gamma1_0", "gamma2_0", "gamma1_1", "gamma2_1")
SYSTEMS = [
    (dict(alpha=.2, beta=.03, gammas=(.01, -.02, .03, .005)), "linear", (0, 0), 1,
     [60.157124, 58.612006, 61.204645, 66.699397, 70.963444], 248.651336614),
    (dict(alpha=.3, beta=.02, phi=.9, gammas=(.02, .01, -.01, .02), ar_0=.5, ar_1=-.2, ma_0=.3),
     "damped", (2, 1), .4,
     [59.894924, 57.895268, 60.451438, 66.269238, 70.717436], 305.511083508),
    (dict(alpha=.4, gammas=(0, .05, .01, 0), ma_0=.4, ma_1=.1), None, (0, 2), 0,
     [59.218494, 57.104171, 59.961827, 66.699388, 71.669243], 280.323484081),
]


def at(params, trend, arma_order, lam):
    """The model at given parameters: ``(errors, first state, last state, w, F, g)``."""
    model = TBATS((7, 12.5), (2, 1), lam, trend, arma_order)
    params = dict(zip(GAMMAS, params["gammas"])) | params
    w, F, g = model._system(params)
    return *model._errors(transformed(series(), lam), w, F, g), w, F, g


@pytest.mark.parametrize("params, trend, arma_order, lam, forecasts, likelihood", SYSTEMS)
def test_likelihood_and_forecasts_equal_the_tbats_package(
        params, trend, arma_order, lam, forecasts, likelihood):
    e, _, x, w, F, _ = at(params, trend, arma_order, lam)
    y = series()
    assert 60 * np.log(e @ e) - 2 * (lam - 1) * np.log(y).sum() == pytest.approx(likelihood)
    z = [w @ np.linalg.matrix_power(F, h) @ x for h in range(5)]
    assert z == pytest.approx(transformed(np.array(forecasts), lam), abs=1e-6)


@pytest.mark.parametrize("params, trend, arma_order, lam, forecasts, likelihood", SYSTEMS)
def test_the_first_state_is_the_best_one(params, trend, arma_order, lam, forecasts, likelihood):
    e, first, _, w, F, g = at(params, trend, arma_order, lam)
    z = transformed(series(), lam)

    def errors(start):
        x, out = np.concatenate([start, np.zeros(sum(arma_order))]), []
        for value in z:
            out.append(value - w @ x)
            x = F @ x + g * out[-1]
        return np.array(out)

    assert errors(first) == pytest.approx(e, abs=1e-8)
    for i in range(len(first)):
        for step in (1e-2, -1e-2):
            other = first.copy()
            other[i] += step
            assert np.sum(errors(other) ** 2) > e @ e


def test_one_step_by_the_equations():
    """Level, slope, one wave and ARMA(1, 1), written out as in the docstring."""
    a, b, phi, g1, g2, ar, ma = .3, .1, .9, .05, -.02, .6, .4
    params = dict(alpha=a, beta=b, phi=phi, gamma1_0=g1, gamma2_0=g2, ar_0=ar, ma_0=ma)
    w, F, g = TBATS((5,), 1, None, "damped", (1, 1))._system(params)
    level, slope, s1, s2, d1, e1, e = 10., 2., 3., -1., .5, .25, .7
    d = ar * d1 + ma * e1 + e
    x = np.array([level, slope, s1, s2, d1, e1])
    assert w @ x + e == pytest.approx(level + phi * slope + s1 + d)
    c, s = np.cos(2 * np.pi / 5), np.sin(2 * np.pi / 5)
    assert F @ x + g * e == pytest.approx([
        level + phi * slope + a * d, phi * slope + b * d,
        c * s1 + s * s2 + g1 * d, -s * s1 + c * s2 + g2 * d, d, e])


def test_fit_is_at_least_as_likely_as_the_tbats_package():
    """``tbats`` 1.2.1 reaches 1272.885 with the same parts (two waves for each season)."""
    r = np.random.RandomState(0)
    level, slope, waves, y = 100., .1, np.array([[8., 0], [5., 3]]), []
    for _ in range(200):
        d = r.randn() * 1.5
        y.append(level + slope + waves[:, 0].sum() + d)
        level, slope = level + slope + .2 * d, slope + .01 * d
        for i, p in enumerate((7, 30.5)):
            c, s = np.cos(2 * np.pi / p), np.sin(2 * np.pi / p)
            waves[i] = np.array([[c, s], [-s, c]]) @ waves[i] + .05 * d
    model = TBATS((7, 30.5), 2).fit(np.round(y, 3))
    assert model.aic_ < 1272.885
    assert model.sigma2_ == pytest.approx(np.mean(model.resid_ ** 2))


def test_a_change_of_level_moves_the_forecast():
    t = np.arange(120)
    y = np.where(t < 80, 50., 80.) + 4 * np.sin(2 * np.pi * t / 12)
    y += np.random.RandomState(0).randn(120) * .3
    future = np.arange(120, 132)
    expected = 80 + 4 * np.sin(2 * np.pi * future / 12)
    forecast = TBATS((12,), 1, trend=None).fit(y).forecast(12)
    assert abs(forecast - expected).max() < 2
    static = TBATS((12,), 1, method="regression").fit(y).forecast(12)
    assert abs(static - expected).max() > 4


def test_a_line_with_a_fixed_season_continues():
    t = np.arange(72)
    curve = 5 + .3 * t + 2 * np.cos(2 * np.pi * t / 6) + np.sin(4 * np.pi * t / 6)
    model = TBATS((6,), 2, box_cox_lambda=1).fit(curve[:60])
    assert model.forecast(12) == pytest.approx(curve[60:], abs=1e-4)


def test_the_unit_of_the_series_scales_the_forecast():
    y = series()
    forecast = TBATS((7,), 2, box_cox_lambda=1).fit(y).forecast(5)
    assert TBATS((7,), 2, box_cox_lambda=1).fit(y * 1000).forecast(5) / 1000 == pytest.approx(
        forecast, rel=1e-3)


def test_waves_faster_than_half_the_period_are_left_out():
    assert TBATS((4, 7.5), 5)._harmonics() == [(4, 2), (7.5, 3)]
    assert TBATS((4, 7.5), (1, 2))._harmonics() == [(4, 1), (7.5, 2)]


def test_a_series_with_zeros_is_not_transformed():
    y = series() - 50
    model = TBATS((7,), 1).fit(y)
    assert model.lambda_ == 1 and np.isfinite(model.forecast(3)).all()


@pytest.mark.parametrize("params", [dict(method="ols"), dict(trend="log")])
def test_unknown_options_raise(params):
    with pytest.raises(ValueError, match="must be"):
        TBATS(**params).fit(series())


def test_regression_is_least_squares_on_fixed_waves():
    y, t = series(), np.arange(65.)
    waves = [f(2 * np.pi * k * t / 7) for k in (1, 2) for f in (np.sin, np.cos)]
    A = np.column_stack([np.ones(65), t, *waves])
    coef = np.linalg.solve(A[:60].T @ A[:60], A[:60].T @ np.log(y))
    model = TBATS((7,), (2,), method="regression").fit(y)
    assert model.forecast(5) == pytest.approx(np.exp(A[60:] @ coef))


def test_save_and_a_model_saved_before_the_parameters(tmp_path):
    model = TBATS((7,), 1).fit(series())
    nupyml.save(model, tmp_path / "model.npz")
    assert (nupyml.load(tmp_path / "model.npz").forecast(4) == model.forecast(4)).all()
    old = TBATS((7,), 1, method="regression").fit(series())
    forecast = old.forecast(4)
    for name in ("method", "trend", "arma_order", "lambda_"):
        del old.__dict__[name]
    assert old.get_params()["method"] == "regression"
    assert (old.forecast(4) == forecast).all() and (old.fit(series()).forecast(4) == forecast).all()
