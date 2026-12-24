"""Least squares on tables whose columns have very different sizes."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import lstsq
from scipy.stats import chi2

from nupyml.stats.diagnostics import (adf_test, breusch_pagan, granger_causality,
                                      white_test)
from nupyml.stats.regression import GLM, OLS, WLS, Probit

COVARIANCES = ["nonrobust", "HC0", "HC1", "HC2", "HC3"]


def inverse_exactly(A):
    """Gauss-Jordan elimination in fractions."""
    n = len(A)
    rows = [row + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for i in range(n):
        pivot = next(k for k in range(i, n) if rows[k][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(n):
            if k != i:
                rows[k] = [a - rows[k][i] * b for a, b in zip(rows[k], rows[i])]
    return [row[n:] for row in rows]


def times(A, B):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def exact_fit(X, y, w, cov_type):
    """Weighted least squares with an intercept, in exact arithmetic."""
    A = [[Fraction(1)] + [Fraction(float(v)) for v in row] for row in X]
    y = [[Fraction(float(v))] for v in y]
    w = [Fraction(float(v)) for v in w]
    n, p = len(A), len(A[0])
    At = [list(col) for col in zip(*A)]
    weigh = lambda M, d: [[d[i] * v for v in row] for i, row in enumerate(M)]
    bread = inverse_exactly(times(At, weigh(A, w)))
    params = times(bread, times(At, weigh(y, w)))
    resid = [y[i][0] - sum(a * b[0] for a, b in zip(A[i], params)) for i in range(n)]
    squares = [w[i] * resid[i] ** 2 for i in range(n)]
    if cov_type == "nonrobust":
        scale = sum(squares) / (n - p)
        cov = [[scale * v for v in row] for row in bread]
    else:
        leverage = times(A, times(bread, At))
        h = [w[i] * leverage[i][i] for i in range(n)]
        meat = {"HC0": lambda i: squares[i], "HC1": lambda i: squares[i] * n / (n - p),
                "HC2": lambda i: squares[i] / (1 - h[i]),
                "HC3": lambda i: squares[i] / (1 - h[i]) ** 2}[cov_type]
        cov = times(times(bread, times(At, weigh(A, [w[i] * meat(i) for i in range(n)]))), bread)
    mean = sum(w[i] * y[i][0] for i in range(n)) / sum(w)
    total = sum(w[i] * (y[i][0] - mean) ** 2 for i in range(n))
    r2 = 1 - sum(squares) / total
    if cov_type == "nonrobust":
        f = r2 / (p - 1) / ((1 - r2) / (n - p))
    else:
        slopes = [row[1:] for row in cov[1:]]
        b = params[1:]
        f = times([list(c) for c in zip(*b)], times(inverse_exactly(slopes), b))[0][0] / (p - 1)
    return (np.array([float(v[0]) for v in params]),
            np.sqrt([float(cov[i][i]) for i in range(p)]), float(r2), float(f))


def table(size, offset=0.0):
    rng = np.random.RandomState(0)
    X = rng.randn(12, 2)
    y = 5.0 + X @ [2.0, -1.0] + 0.3 * rng.randn(12)
    return X * [size, 1.0] + [offset, 0.0], y


# (size, offset) of the first column: ordinary, large, a level far above the spread
TABLES = [(1.0, 0.0), (1e8, 0.0), (1e-8, 0.0), (1e15, 0.0), (1.0, 1e8)]


@pytest.mark.parametrize("cov_type", COVARIANCES)
@pytest.mark.parametrize("size, offset", TABLES)
@pytest.mark.parametrize("cls", [OLS, WLS])
def test_a_fit_equals_exact_arithmetic(cls, size, offset, cov_type):
    X, y = table(size, offset)
    w = np.arange(1.0, 13.0) if cls is WLS else np.ones(12)
    weights = {"sample_weight": w} if cls is WLS else {}
    model = cls(cov_type=cov_type).fit(X, y, **weights)
    params, errors, r2, f = exact_fit(X, y, w, cov_type)
    # with a level of 1e8 over a spread of 1 the columns are nearly collinear
    rtol = 1e-5 if offset else 1e-9
    np.testing.assert_allclose(model.params_, params, rtol=rtol)
    np.testing.assert_allclose(model.bse_, errors, rtol=rtol)
    assert model.rsquared_ == pytest.approx(r2, rel=rtol)
    assert model.fvalue_ == pytest.approx(f, rel=10 * rtol)


@pytest.mark.parametrize("cov_type", COVARIANCES)
def test_a_column_that_repeats_adds_no_degree_of_freedom(cov_type):
    X, y = table(1.0)
    one = OLS(cov_type=cov_type).fit(X, y)
    twice = OLS(cov_type=cov_type).fit(np.column_stack([X, X[:, 0]]), y)
    assert twice.df_resid_ == one.df_resid_ == 9
    for name in ("rsquared_adj_", "fvalue_", "f_pvalue_", "aic_", "bic_", "scale_"):
        assert getattr(twice, name) == pytest.approx(getattr(one, name)), name
    # of all solutions, the shortest one, as lstsq gives it
    Z = np.column_stack([np.ones(12), X, X[:, 0]])
    np.testing.assert_allclose(twice.params_, lstsq(Z, y)[0], rtol=1e-10)


def test_a_constant_that_is_a_sum_of_columns_has_no_robust_f_test():
    X, y = table(1.0)
    dummies = np.arange(12) % 2
    Z = np.column_stack([dummies, 1 - dummies, X])
    assert np.isnan(OLS(fit_intercept=False, cov_type="HC1").fit(Z, y).fvalue_)
    assert np.isfinite(OLS(fit_intercept=False).fit(Z, y).fvalue_)
    ones = np.column_stack([np.ones(12), X])
    assert OLS(fit_intercept=False, cov_type="HC1").fit(ones, y).fvalue_ == \
        pytest.approx(OLS(cov_type="HC1").fit(X, y).fvalue_)


@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson", "gamma"])
def test_glm_does_not_depend_on_the_units_of_a_column(family):
    X, _ = table(1.0)
    y = {"gaussian": X @ [1.0, 2.0], "binomial": (X[:, 0] + X[:, 1] ** 2 > 0.5) * 1.0,
         "poisson": np.round(np.exp(0.5 * X[:, 1]) * 3),
         "gamma": np.exp(0.5 * X[:, 1]) + 0.1}[family] + (0.1 * X[:, 0] ** 2
                                                        if family == "gaussian" else 0)
    plain = GLM(family=family).fit(X, y)
    large = GLM(family=family).fit(X * [1e8, 1.0], y)
    np.testing.assert_allclose(large.params_ * [1, 1e8, 1], plain.params_, rtol=1e-6)
    np.testing.assert_allclose(large.bse_ * [1, 1e8, 1], plain.bse_, rtol=1e-6)


def test_probit_does_not_depend_on_the_units_of_a_column():
    X, _ = table(1.0)
    rng = np.random.RandomState(1)
    X = rng.randn(60, 2)
    y = (X[:, 0] - X[:, 1] + rng.randn(60) > 0) * 1.0      # classes that overlap
    plain, large = Probit().fit(X, y), Probit().fit(X * [1e8, 1.0], y)
    np.testing.assert_allclose(large.params_ * [1, 1e8, 1], plain.params_, rtol=1e-6)
    np.testing.assert_allclose(large.bse_ * [1, 1e8, 1], plain.bse_, rtol=1e-6)


def test_the_tests_of_the_residuals_do_not_depend_on_the_units():
    rng = np.random.RandomState(2)
    X, resid = rng.randn(40, 2), rng.randn(40)
    for test in (breusch_pagan, white_test):
        np.testing.assert_allclose(test(resid, X * [1e8, 1.0]), test(resid, X), rtol=1e-6)
    # a flag is equal to its square, which adds nothing
    flag = (rng.randn(40) > 0) * 1.0
    stat, p = white_test(resid, flag[:, None])
    assert p == pytest.approx(chi2.sf(stat, 1))


def test_the_series_tests_do_not_depend_on_the_level():
    rng = np.random.RandomState(3)
    x, y = rng.randn(60).cumsum(), rng.randn(60).cumsum()
    np.testing.assert_allclose(adf_test(x + 1e8)[0], adf_test(x)[0], rtol=1e-5)
    np.testing.assert_allclose(granger_causality(y + 1e8, x + 1e8),
                               granger_causality(y, x), rtol=1e-5)


@pytest.mark.parametrize("size", [1e-300, 1e300])
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC3"])
def test_a_column_near_the_limits_of_a_float(size, cov_type):
    X, y = table(1.0)
    plain = OLS(cov_type=cov_type).fit(X, y)
    model = OLS(cov_type=cov_type).fit(X * [size, 1.0], y)
    units = np.array([1.0, size, 1.0])
    np.testing.assert_allclose(model.params_ * units, plain.params_, rtol=1e-9)
    np.testing.assert_allclose(model.bse_ * units, plain.bse_, rtol=1e-9)
    assert model.fvalue_ == pytest.approx(plain.fvalue_)


@pytest.mark.parametrize("cls", [OLS, WLS])
def test_float32_columns_that_add_up_to_a_constant(cls):
    X = (np.random.RandomState(0).dirichlet([1, 1, 1], 12) * 3).astype(np.float32)
    y = table(1.0)[1]
    model = cls(fit_intercept=False).fit(X, y)
    full = y - X @ np.linalg.lstsq(X.astype(float), y, rcond=None)[0]
    assert model.rsquared_ == pytest.approx(1 - full @ full / ((y - y.mean()) ** 2).sum())


def test_a_column_that_is_1_in_the_rows_with_a_weight_is_a_constant():
    X, y = table(1.0)
    w = np.r_[np.ones(9), np.zeros(3)]
    ones = np.r_[np.ones(9), 2.0, 3.0, 4.0]
    model = WLS(fit_intercept=False).fit(np.column_stack([ones, X]), y, sample_weight=w)
    plain = WLS().fit(X, y, sample_weight=w)
    assert model.rsquared_ == pytest.approx(plain.rsquared_)


@pytest.mark.parametrize("noise, constant", [(0.0, True), (1e-9, False)])
def test_the_search_for_a_constant_on_a_tall_table(noise, constant):
    rng = np.random.RandomState(5)
    X = np.column_stack([1 + noise * rng.randn(200000), rng.randn(200000)])
    y = 3.0 + rng.randn(200000)
    model = OLS(fit_intercept=False).fit(X, y)
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    reference = (y - y.mean()) if constant else y
    assert model.rsquared_ == pytest.approx(1 - resid @ resid / (reference @ reference),
                                            abs=1e-9)
