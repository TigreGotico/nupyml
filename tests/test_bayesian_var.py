"""BayesianVAR against the posterior formula of the Minnesota prior."""
import numpy as np
import pytest

from nupyml.timeseries import VAR, BayesianVAR


def series(seed=0, T=40):
    noise = np.random.RandomState(seed).randn(T, 3)
    Y = np.zeros((T, 3))
    for t in range(1, T):
        Y[t] = [[0.9, 0.2, 0.0], [0.0, 0.7, 0.1], [0.1, 0.0, 0.5]] @ Y[t - 1] + noise[t]
    return Y


def posterior_mean(Y, p, lam, theta):
    """The textbook form, all equations at once: V (V0^-1 b0 + (S^-1 x X') vec Y)."""
    T, k = Y.shape
    X = np.column_stack([np.ones(T - p)] + [Y[p - l:T - l] for l in range(1, p + 1)])
    target = Y[p:]
    variance = []
    for j in range(k):
        A = np.column_stack([np.ones(T - p)] + [Y[p - l:T - l, j] for l in range(1, p + 1)])
        e = target[:, j] - A @ np.linalg.solve(A.T @ A, A.T @ target[:, j])
        variance.append(e @ e / (T - p))
    precision, mean = [], []
    for i in range(k):
        precision.append(0.0); mean.append(0.0)               # the intercept is free
        for l in range(1, p + 1):
            for j in range(k):
                v = (lam / l) ** 2 if i == j else \
                    (lam * theta / l) ** 2 * variance[i] / variance[j]
                precision.append(1 / v); mean.append(float(i == j and l == 1))
    S_inv = np.diag(1 / np.array(variance))
    A = np.diag(precision) + np.kron(S_inv, X.T @ X)
    b = np.array(precision) * mean + np.kron(S_inv, X.T) @ target.T.ravel()
    return np.linalg.solve(A, b).reshape(k, -1).T


@pytest.mark.parametrize("p, lam, theta", [(1, 0.1, 0.5), (2, 0.2, 0.5), (3, 1.0, 0.1)])
def test_coefficients_equal_the_posterior_mean(p, lam, theta):
    Y = series()
    model = BayesianVAR(p=p, lam=lam, theta=theta).fit(Y)
    assert model.coef_ == pytest.approx(posterior_mean(Y, p, lam, theta), abs=1e-9)


@pytest.mark.parametrize("units", [(1, 1000, 0.01), (1e13, 1, 1), (1, 1e-13, 1e6)])
def test_forecasts_do_not_depend_on_the_units(units):
    Y = series()
    forecast = BayesianVAR(p=2).fit(Y).forecast(4)
    assert BayesianVAR(p=2).fit(Y * units).forecast(4) / units == pytest.approx(forecast)


@pytest.mark.parametrize("unit", [1e13, 1e-13])
def test_ridge_forecasts_with_one_other_unit(unit):
    Y = series()
    forecast = BayesianVAR(p=2, prior="ridge").fit(Y).forecast(4)
    scaled = BayesianVAR(p=2, lam=0.1 / unit, prior="ridge").fit(Y * unit)
    assert scaled.forecast(4) / unit == pytest.approx(forecast)


def test_too_few_rows_for_the_residual_variance():
    """An AR(3) has 4 coefficients, so it needs 5 equations, which are 8 rows."""
    Y = series(T=8)
    assert BayesianVAR(p=3).fit(Y).coef_ == pytest.approx(posterior_mean(Y, 3, 0.1, 0.5))
    with pytest.raises(ValueError, match="at least 8 rows"):
        BayesianVAR(p=3).fit(Y[1:])
    assert np.isfinite(BayesianVAR(p=3, prior="ridge").fit(Y[1:]).forecast(2)).all()


def test_limits_of_the_tightness():
    Y = series()
    tight = BayesianVAR(p=2, lam=1e-6).fit(Y).coef_
    assert tight[1:4] == pytest.approx(np.eye(3), abs=1e-6)
    assert tight[4:] == pytest.approx(np.zeros((3, 3)), abs=1e-6)
    loose = BayesianVAR(p=2, lam=1e6).fit(Y)
    assert loose.forecast(5) == pytest.approx(VAR(p=2).fit(Y).forecast(5), abs=1e-6)
    alone = BayesianVAR(p=1, lam=1e3, theta=1e-9).fit(Y).coef_       # one AR(1) for each
    for j in range(3):
        slope, intercept = np.polyfit(Y[:-1, j], Y[1:, j], 1)
        assert alone[[0, 1 + j], j] == pytest.approx([intercept, slope], abs=1e-4)


def test_ridge_prior_is_one_penalty():
    Y = series()
    X = np.column_stack([np.ones(38), Y[1:-1], Y[:-2]])
    penalty = np.diag([0] + [1 / 0.3 ** 2] * 6)
    expected = np.linalg.solve(X.T @ X + penalty, X.T @ Y[2:] + penalty @ np.eye(7, 3, -1))
    model = BayesianVAR(p=2, lam=0.3, prior="ridge").fit(Y)
    assert model.coef_ == pytest.approx(expected, abs=1e-10)


def test_a_constant_series_stays_constant():
    Y = np.column_stack([series()[:, 0], np.full(40, 5.0)])
    assert BayesianVAR(p=2).fit(Y).forecast(3)[:, 1] == pytest.approx(5.0)


def test_an_unknown_prior_raises():
    with pytest.raises(ValueError, match="minnesota"):
        BayesianVAR(prior="flat").fit(series())


def test_a_model_saved_before_the_parameters():
    old = BayesianVAR(p=2, prior="ridge").fit(series())
    forecast = old.forecast(3)
    del old.__dict__["prior"], old.__dict__["theta"]
    assert old.get_params() == {"p": 2, "lam": 0.1, "theta": 0.5, "prior": "ridge"}
    assert old.fit(series()).forecast(3) == pytest.approx(forecast)
