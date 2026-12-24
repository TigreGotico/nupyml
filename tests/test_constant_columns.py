"""A column of equal values counts as constant, whatever the value.

``np.std`` of seven times 0.1 is 1.4e-17, not 0, and the mean of equal values can
differ from them, so a test for an exact 0 misses such a column.
"""
import numpy as np
import pytest

from nupyml.autograd import Tensor
from nupyml.discriminant import LinearDiscriminantAnalysis
from nupyml.explain.attribution import LIME
from nupyml.meta import extract_meta_features
from nupyml.metrics import explained_variance_score, r2_score
from nupyml.nn.init import lsuv
from nupyml.preprocessing import PowerTransformer, StandardScaler
from nupyml.recommend import ItemBasedCF, UserBasedCF
from nupyml.stats.diagnostics import jarque_bera, white_test
from nupyml.stats.regression import OLS, WLS
from nupyml.tsclass.features import TSFeatureExtractor

VALUES = [0.1, 1e6, 1000000.1, 1e-300]
NOISE = np.random.RandomState(1).normal(size=7)


@pytest.mark.parametrize("value", VALUES)
def test_lime_gives_the_coefficients_of_a_linear_function(value):
    background = np.column_stack([np.full(7, value), NOISE])
    coef = LIME(n_samples=200, random_state=0).explain(
        lambda S: 5 * S[:, 0] + S[:, 1], [value, 0.0], background)
    np.testing.assert_allclose(coef, [5.0, 1.0], rtol=1e-4)


@pytest.mark.parametrize("value", VALUES)
def test_lda_auto_shrinkage_does_not_depend_on_the_constant(value):
    y = [0, 0, 0, 1, 1, 1, 1]

    def proba(constant):
        X = np.column_stack([np.full(7, constant), NOISE])
        model = LinearDiscriminantAnalysis(shrinkage="auto").fit(X, y)
        return model.predict_proba(X + [0.0, 0.1])

    np.testing.assert_allclose(proba(value), proba(0.0), atol=1e-3)


@pytest.mark.parametrize("score", [r2_score, explained_variance_score])
@pytest.mark.parametrize("value", VALUES[:3])
def test_score_of_a_constant_target_is_0_or_1(score, value):
    y = np.full(7, value)
    assert score(y, y) == 1.0
    assert score(y, y * (1 + 1e-3 * np.arange(7))) == 0.0


@pytest.mark.parametrize("value", VALUES)
def test_statistics_of_a_constant_sample(value):
    constant = np.full(7, value)
    assert OLS().fit(NOISE[:, None], constant).rsquared_ == 0.0
    assert white_test(constant, NOISE[:, None]) == (0.0, 1.0)
    assert np.isnan(jarque_bera(constant)).all()


@pytest.mark.parametrize("value", VALUES)
def test_a_flat_user_or_item_has_no_neighbour(value):
    flat_user = [(0, 0, value), (0, 1, value), (0, 2, value),
                 (1, 0, value), (1, 1, 3 * value), (1, 2, 5 * value), (1, 3, 4 * value),
                 (2, 0, 5 * value), (2, 1, 3 * value), (2, 2, value), (2, 3, 2 * value)]
    users = UserBasedCF().fit(flat_user)
    assert (users.sim_[0] == 0).all()
    assert users.predict(0, 3) == pytest.approx(value, rel=1e-12)

    flat_item = [(u, i, r) for i, u, r in flat_user]
    items = ItemBasedCF().fit(flat_item)
    assert (items.sim_[0] == 0).all()
    assert items.predict(3, 0) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("value", VALUES)
def test_lsuv_refuses_a_constant_output(value):
    X = np.full((7, 1), value)
    weight = Tensor(np.zeros((1, 1)))
    with pytest.raises(ValueError, match="constant"):
        lsuv([weight], lambda X: [X @ weight.data], X, rng=0)


@pytest.mark.parametrize("value", VALUES)
def test_series_features_of_a_constant_series(value):
    row = TSFeatureExtractor().fit_transform(np.full((1, 7), value))[0]
    assert row[0] == value and row[1] == 0.0
    # skew, kurtosis, points above the mean, longest run, autocorrelations
    assert (row[[6, 7, 11, 12, 15, 16, 17]] == 0).all()


@pytest.mark.parametrize("value", VALUES)
def test_meta_correlation_leaves_out_a_constant_column(value):
    a, b = np.arange(7.0), np.arange(7.0) ** 2
    features = extract_meta_features(np.column_stack([np.full(7, value), a, b]))
    assert features["mean_abs_correlation"] == pytest.approx(np.corrcoef(a, b)[0, 1])


# the variance of these values underflows to 0, but they are not constant
TINY = 1e-200 * np.arange(7.0)


def test_a_column_with_a_variance_that_underflows():
    table = np.column_stack([TINY, NOISE])
    coef = LIME(n_samples=200, random_state=0).explain(
        lambda S: 5 * S[:, 0] + S[:, 1], [0.0, 0.0], table)
    np.testing.assert_allclose(coef, [5.0, 1.0], rtol=1e-4)
    model = LinearDiscriminantAnalysis(shrinkage="auto").fit(table, [0, 0, 0, 1, 1, 1, 1])
    assert np.isfinite(model.predict_proba(table)).all()
    assert explained_variance_score(TINY, TINY * 1.001) == 1.0
    assert r2_score(TINY, TINY * 1.001) == 1.0
    with pytest.raises(ValueError, match="constant"):
        lsuv([Tensor(np.zeros((1, 1)))], lambda X: [X], TINY[:, None], rng=0)


def test_lime_accepts_a_boolean_background():
    background = np.array([[True, False], [False, False], [True, True]])
    coef = LIME(n_samples=200, random_state=0).explain(
        lambda S: 5 * S[:, 0] + S[:, 1], [1.0, 0.0], background)
    np.testing.assert_allclose(coef, [5.0, 1.0], rtol=1e-4)


def test_jarque_bera_of_an_empty_sample_is_nan():
    assert np.isnan(jarque_bera([])).all()


def test_r2_looks_at_the_rows_with_a_weight_only():
    y = np.r_[np.full(6, 0.1), 5.0]
    weights = np.r_[np.ones(6), 0.0]
    assert r2_score(y, y * 1.01, sample_weight=weights) == 0.0


def test_explained_variance_ignores_a_constant_error():
    # the variance of seven times 0.1 is not 0, but the error is constant
    assert explained_variance_score(np.full(7, 0.1), np.zeros(7)) == 1.0


def test_explained_variance_of_no_rows_is_nan():
    with pytest.warns(RuntimeWarning):
        assert np.isnan(explained_variance_score([], []))


@pytest.mark.parametrize("score", [r2_score, explained_variance_score])
@pytest.mark.parametrize("value", [0.1, 1.0])
def test_a_nan_prediction_of_a_constant_target_has_no_score(score, value):
    y = np.full(7, value)
    assert np.isnan(score(y, np.r_[np.nan, y[1:]]))


def test_r2_with_negative_weights_only():
    # the signs cancel: 1 - 1 / 0.5
    assert r2_score([1.0, 2.0], [1.0, 3.0], sample_weight=[-1.0, -1.0]) == -1.0


def test_white_test_and_meta_features_of_no_rows():
    assert white_test([], np.empty((0, 1))) == (0.0, 1.0)
    with pytest.warns(RuntimeWarning):
        assert extract_meta_features(np.empty((0, 3)))["mean_abs_correlation"] == 0.0


def test_a_wrong_prediction_with_negative_weights_is_not_perfect():
    y = np.full(7, 0.1)
    assert r2_score(y, y + 1 + np.arange(7), sample_weight=-np.ones(7)) == 0.0


@pytest.mark.parametrize("value", [1.0, 0.1, 1000000.1])
def test_ols_f_test_of_a_constant_target_is_nan(value):
    model = OLS().fit(np.arange(7.0)[:, None], np.full(7, value))
    assert np.isnan(model.fvalue_) and np.isnan(model.f_pvalue_)


@pytest.mark.parametrize("call, text", [
    (lambda: LIME().explain(lambda S: S[:, 0], [0.0], np.empty((0, 1))),
     "X_background has no rows"),
    (lambda: OLS().fit(np.empty((0, 1)), np.empty(0)), "X has no rows"),
    (lambda: TSFeatureExtractor().fit_transform(np.empty((2, 0))), "X has no columns"),
], ids=["LIME", "OLS", "series"])
def test_no_rows_give_an_error_that_says_so(call, text):
    with pytest.raises(ValueError, match=text):
        call()


@pytest.mark.parametrize("value", [1.0, 0.1, 1000000.1])
def test_wls_f_test_of_a_constant_target_is_nan(value):
    model = WLS().fit(NOISE[:, None], np.full(7, value), sample_weight=np.arange(1.0, 8.0))
    assert model.rsquared_ == 0.0
    assert np.isnan(model.fvalue_) and np.isnan(model.f_pvalue_)


@pytest.mark.parametrize("rows", [2, 1])
def test_a_fit_without_residual_degrees_of_freedom_has_no_f_test(rows):
    model = OLS().fit(np.arange(float(rows))[:, None], np.arange(float(rows)))
    assert np.isnan([model.fvalue_, model.f_pvalue_, model.rsquared_adj_, model.scale_]).all()


def test_wls_f_test_compares_the_fit_with_the_weighted_mean():
    X = np.column_stack([NOISE, NOISE ** 2])
    y, w = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 5.0]), np.arange(1.0, 8.0)
    model = WLS().fit(X, y, sample_weight=w)
    mean_only = w @ (y - (w @ y) / w.sum()) ** 2
    full = w @ (y - model.predict(X)) ** 2
    assert model.fvalue_ == pytest.approx(((mean_only - full) / 2) / (full / 4))
    assert model.rsquared_ == pytest.approx(1 - full / mean_only)
    ones, ols = WLS().fit(X, y), OLS().fit(X, y)
    assert ones.fvalue_ == pytest.approx(ols.fvalue_)


# Without a constant in the model, R^2 compares with 0 and not with the mean
# (statsmodels, RegressionResults.rsquared and rsquared_adj)
@pytest.mark.parametrize("weights", [np.ones(7), np.arange(1.0, 8.0)],
                         ids=["equal", "unequal"])
def test_without_an_intercept_r2_compares_with_0(weights):
    X = np.column_stack([NOISE, NOISE ** 2])
    y = np.array([11.0, 13.0, 12.0, 15.0, 14.0, 17.0, 15.0])
    model = WLS(fit_intercept=False).fit(X, y, sample_weight=weights)
    A = X * np.sqrt(weights)[:, None]
    coef = np.linalg.lstsq(A, y * np.sqrt(weights), rcond=None)[0]
    full = weights @ (y - X @ coef) ** 2
    zero = weights @ y ** 2
    assert model.rsquared_ == pytest.approx(1 - full / zero)
    assert model.rsquared_adj_ == pytest.approx(1 - 7 / 5 * full / zero)
    assert model.fvalue_ == pytest.approx(((zero - full) / 2) / (full / 5))
    if (weights == 1).all():
        ols = OLS(fit_intercept=False).fit(X, y)
        assert ols.rsquared_ == pytest.approx(1 - full / zero)
        assert ols.fvalue_ == pytest.approx(model.fvalue_)


@pytest.mark.parametrize("columns", [
    lambda x: [np.ones(7), x],                              # a column of ones
    lambda x: [x > 0, x <= 0, x],                           # ones as a sum of columns
], ids=["ones", "dummies"])
@pytest.mark.parametrize("cls", [OLS, WLS])
def test_a_constant_among_the_columns_counts_as_an_intercept(cls, columns):
    X = np.column_stack(columns(NOISE)).astype(float)
    y = np.array([11.0, 13.0, 12.0, 15.0, 14.0, 17.0, 15.0])
    model = cls(fit_intercept=False).fit(X, y)
    full = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    assert model.rsquared_ == pytest.approx(1 - full @ full / ((y - y.mean()) ** 2).sum())


def test_a_large_column_is_not_a_constant():
    """The rank of a table with values near 1e15 does not see a column of ones."""
    x = NOISE * 1e17
    y = np.array([11.0, 13.0, 12.0, 15.0, 14.0, 17.0, 15.0])
    model = OLS(fit_intercept=False).fit(x[:, None], y)
    assert model.rsquared_ == pytest.approx((x @ y) ** 2 / (x @ x) / (y @ y))


def test_wls_with_an_intercept_does_not_search_for_a_constant(monkeypatch):
    monkeypatch.setattr("nupyml.stats.regression._has_constant", None)
    WLS().fit(NOISE[:, None], NOISE ** 2)


# the mean of seven times 0.1 is not 0.1, so the computed standard deviation is not 0
X = np.column_stack([np.full(7, 0.1), np.arange(7.0)])
NEW = np.array([[1.1, 3.0]])


def test_standard_scaler_fit():
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(scaler.scale_, [1.0, 2.0])
    np.testing.assert_allclose(scaler.transform(NEW), [[1.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("value", [1.1, 123.4, 12345.678])
@pytest.mark.parametrize("cuts", [[], [1], [3, 5]])
def test_standard_scaler_partial_fit(value, cuts):
    data = np.column_stack([np.full(7, value), np.arange(7.0)])
    scaler = StandardScaler()
    for chunk in np.split(data, cuts):
        scaler.partial_fit(chunk)
    np.testing.assert_allclose(scaler.scale_, [1.0, 2.0])
    np.testing.assert_allclose(scaler.var_, [0.0, 4.0])
    np.testing.assert_allclose(scaler.transform([[value + 1, 3.0]]), [[1.0, 0.0]],
                               atol=1e-6)


def test_standard_scaler_partial_fit_sees_a_change_in_a_later_chunk():
    scaler = StandardScaler().partial_fit([[2.0], [2.0]]).partial_fit([[5.0], [5.0]])
    np.testing.assert_allclose(scaler.scale_, [1.5])


def test_standard_scaler_partial_fit_of_a_model_saved_without_the_record():
    scaler = StandardScaler().partial_fit([[1.0], [3.0]])
    del scaler._first, scaler._constant
    scaler.partial_fit([[5.0], [5.0]])
    np.testing.assert_allclose(scaler.scale_, [np.std([1.0, 3.0, 5.0, 5.0])])


def test_standard_scaler_partial_fit_takes_an_empty_first_chunk():
    scaler = StandardScaler()
    with np.errstate(invalid="ignore"):         # no rows, no mean
        scaler.partial_fit(np.zeros((0, 2)))
    scaler.partial_fit(X)
    np.testing.assert_allclose(scaler.scale_, [1.0, 2.0])
    np.testing.assert_allclose(scaler.transform(NEW), [[1.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("method", ["yeo-johnson", "box-cox"])
@pytest.mark.parametrize("value", [0.3, 1e6])
def test_power_transformer(method, value):
    """A constant column gets lambda 1, so its transform is linear."""
    data = np.column_stack([np.full(50, value), np.arange(1.0, 51.0)])
    model = PowerTransformer(method).fit(data)
    unit = value if method == "box-cox" else 1.0
    assert model.lambdas_[0] == 1.0
    np.testing.assert_allclose(model.transform([[value, 1.0], [1.5 * value, 1.0]])[:, 0],
                               [0.0, 0.5 * value / unit], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("value", [0.1, 1000000.1])
@pytest.mark.parametrize("n", [3, 7, 10, 1000])
def test_standard_scaler_gives_a_constant_column_exactly_0(value, n):
    data = np.full((n, 1), value)
    assert (StandardScaler().fit(data).transform(data) == 0).all()
    scaler = StandardScaler()
    for chunk in np.array_split(data, 3):
        scaler.partial_fit(chunk)
    assert (scaler.transform(data) == 0).all()


def test_standard_scaler_does_not_divide_by_0_when_a_variance_underflows():
    data = TINY[:, None]
    for scaler in (StandardScaler().fit(data), StandardScaler().partial_fit(data)):
        assert scaler.scale_ == [1.0]
        assert np.isfinite(scaler.transform(data)).all()
