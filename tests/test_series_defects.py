"""Time series defects: each expected value comes from a brute force written
here, a closed form or a published table."""
import numpy as np
import pytest

from nupyml.changepoint import bocpd
from nupyml.stats import kpss_test
from nupyml.timeseries import (SPOT, AutoETS, ProphetForecaster,
                               convergent_cross_mapping)


def _cross_map(x, y, L, E=3, theiler=0):
    """Simplex cross-mapping of x from the delays of y, one point at a time."""
    n = len(y) - (E - 1)
    M = [np.array([y[i + j] for j in range(E)]) for i in range(n)]
    target = [x[i + E - 1] for i in range(n)]
    pred = []
    for i in range(n):
        near = sorted((np.sqrt(np.sum((M[i] - M[j]) ** 2)), j)
                      for j in range(L) if abs(i - j) > theiler)[:E + 1]
        w = [np.exp(-d / (near[0][0] + 1e-9)) for d, _ in near]
        pred.append(sum(wk * target[j] for wk, (_, j) in zip(w, near)) / sum(w))
    return np.corrcoef(pred, target)[0, 1]


@pytest.mark.xfail(strict=True, reason="a point is its own neighbour in convergent_cross_mapping")
def test_cross_mapping_of_independent_noise_has_no_skill():
    rng = np.random.RandomState(0)
    x, y = rng.randn(300), rng.randn(300)
    libs, skill = convergent_cross_mapping(x, y)
    np.testing.assert_allclose(skill, [_cross_map(x, y, L) for L in libs])
    assert np.abs(skill).max() < 0.25


@pytest.mark.xfail(strict=True, reason="a point is its own neighbour in convergent_cross_mapping")
def test_cross_mapping_theiler_window():
    rng = np.random.RandomState(1)
    x, y = rng.randn(80).cumsum(), rng.randn(80).cumsum()
    libs, skill = convergent_cross_mapping(x, y, lib_sizes=[30, 78], theiler=5)
    np.testing.assert_allclose(
        skill, [_cross_map(x, y, L, theiler=5) for L in libs])
    with pytest.raises(ValueError):
        convergent_cross_mapping(x, y, lib_sizes=[10], theiler=5)


@pytest.mark.xfail(strict=True, reason="a point is its own neighbour in convergent_cross_mapping")
def test_cross_mapping_keeps_the_direction_of_a_coupled_logistic_map():
    n = 400
    x, y = np.full(n, 0.4), np.full(n, 0.2)
    for i in range(1, n):                            # x drives y, not y x
        x[i] = x[i - 1] * (3.8 - 3.8 * x[i - 1])
        y[i] = y[i - 1] * (3.5 - 3.5 * y[i - 1] - 0.1 * x[i - 1])
    _, x_from_y = convergent_cross_mapping(x, y)
    _, y_from_x = convergent_cross_mapping(y, x)
    assert x_from_y[-1] > 0.9 and x_from_y[-1] > x_from_y[0] + 0.1
    assert x_from_y[-1] > y_from_x[-1] + 0.1


@pytest.mark.parametrize("regression", ["c", pytest.param("ct", marks=pytest.mark.xfail(
    strict=True, reason="kpss_test ct uses the critical values of the test with no trend"))])
def test_kpss_rejects_a_stationary_series_at_the_stated_rate(regression):
    rng = np.random.RandomState(0)
    p = np.array([kpss_test(rng.randn(200), regression)[1]
                  for _ in range(3000)])
    assert abs(np.mean(p <= 0.10) - 0.10) < 0.02
    assert abs(np.mean(p <= 0.05) - 0.05) < 0.015


@pytest.mark.xfail(strict=True, reason="AutoETS forecasts from season 0 and has no damped trend")
def test_autoets_forecast_starts_at_the_season_after_the_last_point():
    pattern = np.array([10.0, 20.0, 30.0, 40.0])
    y = pattern[np.arange(42) % 4]
    fc = AutoETS(season_length=4).fit(y).forecast(6)
    np.testing.assert_allclose(fc, pattern[np.arange(42, 48) % 4], atol=0.1)


@pytest.mark.xfail(strict=True, reason="AutoETS forecasts from season 0 and has no damped trend")
def test_autoets_damped_trend():
    y = 100 - 50 * 0.9 ** np.arange(40)          # closed form: levels off at 100
    model = AutoETS().fit(y[:20])
    assert model.trend_ and model.phi_ < 1
    assert np.abs(model.forecast(20) - y[20:]).max() < 1.0


def _spot_threshold(peaks, n, q, t):
    """Method-of-moments GPD fit, then equation 1 of Siffer et al. (2017)."""
    from scipy.stats import genpareto
    m, v = np.mean(peaks), np.var(peaks) + 1e-9
    gamma, sigma = 0.5 * (1 - m * m / v), 0.5 * m * (m * m / v + 1)
    return t + genpareto.isf(q * n / len(peaks), gamma, scale=sigma)


@pytest.mark.xfail(strict=True, reason="SPOT has no streaming update")
def test_spot_update_follows_algorithm_2():
    rng = np.random.RandomState(0)
    first, stream = rng.exponential(1.0, 1000), 2 * rng.exponential(1.0, 2000)
    spot = SPOT(q=1e-3, init_quantile=0.95).fit(first)
    t = np.quantile(first, 0.95)
    peaks, n = list(first[first > t] - t), len(first)
    z = _spot_threshold(peaks, n, 1e-3, t)
    expected = []
    for value in stream:
        expected.append(int(value > z))
        if value > z:
            continue                                 # anomalies teach nothing
        n += 1
        if value > t:
            peaks.append(value - t)
            z = _spot_threshold(peaks, n, 1e-3, t)
    flags = np.concatenate([spot.update(stream[:700]), spot.update(stream[700:])])
    np.testing.assert_array_equal(flags, expected)
    assert spot.threshold_ == pytest.approx(z, rel=1e-9)


@pytest.mark.xfail(strict=True, reason="SPOT has no streaming update")
def test_spot_update_needs_the_peaks():
    spot = SPOT().fit(np.random.RandomState(0).randn(500))
    del spot.peaks_, spot.n_seen_                    # as a model saved before
    with pytest.raises(ValueError, match="fit again"):
        spot.update([0.0])
    assert spot.predict([100.0]) == [1]


@pytest.mark.xfail(strict=True, reason="ProphetForecaster does not accept gaps")
def test_prophet_ignores_gaps():
    rng = np.random.RandomState(0)
    t = np.arange(100.0)
    y = 0.5 * t + 3 * np.sin(2 * np.pi * t / 7) + rng.randn(100)
    y[[3, 20, 21, 22, 77]] = np.nan
    model = ProphetForecaster(n_changepoints=3, seasonality=7,
                              fourier_order=1).fit(y)
    cols = [np.ones(100), t] + [np.maximum(t - c, 0) for c in (25, 50, 75)]
    cols += [np.sin(2 * np.pi * t / 7), np.cos(2 * np.pi * t / 7)]
    X, seen = np.column_stack(cols), ~np.isnan(y)
    coef = np.linalg.solve(X[seen].T @ X[seen], X[seen].T @ y[seen])
    np.testing.assert_allclose(model.predict(t), X @ coef)


def _run_lengths(x, hazard):
    """Adams and MacKay (2007), Algorithm 1, with the Normal-Gamma posterior of
    each run computed from its own points."""
    from scipy.stats import t as student
    R, best = np.array([1.0]), []
    for i, value in enumerate(x):
        pred = []
        for r in range(i + 1):
            run = x[i - r:i]
            mean = run.mean() if r else 0.0
            kappa, alpha = 1.0 + r, 1.0 + r / 2
            mu = r * mean / kappa
            beta = 1.0 + 0.5 * np.sum((run - mean) ** 2) + r * mean ** 2 / (2 * kappa)
            pred.append(student.pdf(value, 2 * alpha, mu,
                                    np.sqrt(beta * (kappa + 1) / (alpha * kappa))))
        joint = R * np.array(pred)
        R = np.concatenate([[joint.sum() * hazard], joint * (1 - hazard)])
        R /= R.sum()
        best.append(int(np.argmax(R)))
    return np.array(best)


@pytest.mark.xfail(strict=True, reason="bocpd has no pruning, so a step costs the run length")
def test_bocpd_pruning_keeps_the_run_lengths():
    rng = np.random.RandomState(0)
    x = np.concatenate([rng.normal(0, 1, 60), rng.normal(6, 1, 60)])
    expected = _run_lengths(x, 1 / 100)
    np.testing.assert_array_equal(bocpd(x), expected)
    np.testing.assert_array_equal(bocpd(x, prune=1e-4), expected)


@pytest.mark.xfail(strict=True, reason="bocpd has no pruning, so a step costs the run length")
def test_bocpd_pruning_bounds_the_work_of_a_step(monkeypatch):
    from scipy.stats import t as student
    sizes, pdf = [], student.pdf

    def counting_pdf(x, **kwargs):
        sizes.append(len(kwargs["loc"]))
        return pdf(x, **kwargs)

    monkeypatch.setattr(student, "pdf", counting_pdf)
    x = np.random.RandomState(0).randn(3000)
    bocpd(x)
    assert max(sizes) == 3000                        # exact: grows with the data
    sizes.clear()
    bocpd(x, prune=1e-4)
    assert max(sizes) < 1500
    with pytest.raises(ValueError):
        bocpd(x, prune=0.01)
