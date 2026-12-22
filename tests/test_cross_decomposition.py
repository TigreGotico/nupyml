import itertools
import warnings

import numpy as np
import pytest
from sklearn.cross_decomposition import CCA as CCAReference
from sklearn.cross_decomposition import PLSCanonical as CanonicalReference
from sklearn.cross_decomposition import PLSRegression as Reference

from nupyml.cross_decomposition import CCA, PLSCanonical, PLSRegression


# scikit-learn stops its power iteration early at the default tolerance
TIGHT = dict(tol=1e-14, max_iter=5000)


def unequal_targets():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 8)) * rng.uniform(0.1, 10.0, size=8)
    Y = np.column_stack([X @ rng.normal(size=8), 100 * (X @ rng.normal(size=8))])
    return X, Y + rng.normal(size=Y.shape)


@pytest.mark.parametrize("scale", [True, False])
def test_pls_equals_scikit_learn_for_targets_of_unequal_deviation(scale):
    X, Y = unequal_targets()
    expected = Reference(n_components=2, scale=scale, **TIGHT).fit(X, Y).predict(X)
    ours = PLSRegression(n_components=2, scale=scale, **TIGHT).fit(X, Y).predict(X)
    assert np.abs(ours - expected).max() < 1e-6 * np.abs(expected).max()


def test_pls_scale_changes_the_fit_of_unequal_targets():
    X, Y = unequal_targets()
    scaled = PLSRegression(n_components=2).fit(X, Y).predict(X)
    centred = PLSRegression(n_components=2, scale=False).fit(X, Y).predict(X)
    assert np.abs(scaled - centred).max() > 1.0


def test_pls_keeps_a_constant_column():
    X, Y = unequal_targets()
    X[:, 3] = 2.0
    Y[:, 1] = 5.0
    prediction = PLSRegression(n_components=2).fit(X, Y).predict(X)
    assert np.isfinite(prediction).all()
    assert np.allclose(prediction[:, 1], 5.0)


def test_cca_transform_refuses_another_column_count():
    X, Y = unequal_targets()
    model = CCA(n_components=1).fit(X, Y)
    with pytest.raises(ValueError, match="Y has 1 columns; the fit had 2"):
        model.transform(X, Y[:, 0])


@pytest.mark.parametrize("unit", [1.0, 1e-9, 1e6])
def test_pls_without_scaling_does_not_depend_on_the_unit_of_x(unit):
    rng = np.random.RandomState(1)
    X = rng.normal(size=(200, 6))
    Y = X @ rng.normal(size=(6, 5)) + 0.5 * rng.normal(size=(200, 5))
    expected = Reference(n_components=2, scale=False, **TIGHT).fit(X * unit, Y).predict(X * unit)
    ours = PLSRegression(n_components=2, scale=False, **TIGHT).fit(X * unit, Y).predict(X * unit)
    assert np.abs(ours - expected).max() < 1e-5 * np.ptp(expected)


@pytest.mark.parametrize("scale", [True, False])
def test_pls_fits_with_a_constant_first_target(scale):
    X, Y = unequal_targets()
    Y[:, 0] = 5.0
    expected = Reference(n_components=2, scale=scale, **TIGHT).fit(X, Y).predict(X)
    ours = PLSRegression(n_components=2, scale=scale, **TIGHT).fit(X, Y).predict(X)
    assert np.abs(ours - expected).max() < 1e-5 * np.ptp(expected)


@pytest.mark.parametrize("scale", [True, False])
def test_pls_transform_gives_the_scores_of_scikit_learn(scale):
    X, Y = unequal_targets()
    model = PLSRegression(n_components=3, scale=scale, **TIGHT).fit(X, Y)
    scores = model.transform(X)
    np.testing.assert_allclose(scores, model.x_scores_, atol=1e-9 * np.abs(scores).max())
    expected = Reference(n_components=3, scale=scale, **TIGHT).fit(X, Y).transform(X)
    np.testing.assert_allclose(np.abs(scores), np.abs(expected), rtol=1e-4, atol=1e-6 * np.abs(expected).max())


def three_targets():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 8)) * rng.uniform(0.1, 10.0, size=8)
    Y = X @ rng.normal(size=(8, 3)) + rng.normal(size=(300, 3))
    return X, Y * [1.0, 10.0, 0.5] + [3.0, -2.0, 7.0]


def assert_equal_up_to_sign(ours, expected):
    """Columns that agree up to one sign each."""
    signs = np.sign((ours * expected).sum(axis=0))
    np.testing.assert_allclose(ours * signs, expected, atol=1e-6 * np.abs(expected).max())


@pytest.mark.parametrize("scale", [True, False])
def test_canonical_mode_equals_scikit_learn(scale):
    X, Y = three_targets()
    model = PLSCanonical(n_components=3, scale=scale, tol=1e-12, max_iter=5000).fit(X, Y)
    reference = CanonicalReference(n_components=3, scale=scale, tol=1e-24, max_iter=5000).fit(X, Y)
    for name in ("x_weights_", "x_loadings_", "x_rotations_", "y_weights_", "y_loadings_"):
        assert_equal_up_to_sign(getattr(model, name), getattr(reference, name))
    x_scores, y_scores = reference.transform(X, Y)
    assert_equal_up_to_sign(model.x_scores_, x_scores)
    # the training y scores of scikit-learn come from the deflated blocks
    assert_equal_up_to_sign(model.y_scores_, reference._y_scores)
    np.testing.assert_allclose(model.predict(X), reference.predict(X), rtol=1e-6)


@pytest.mark.parametrize("scale", [True, False])
def test_regression_mode_y_attributes_equal_scikit_learn(scale):
    X, Y = three_targets()
    model = PLSRegression(n_components=3, scale=scale, tol=1e-12, max_iter=5000).fit(X, Y)
    reference = Reference(n_components=3, scale=scale, tol=1e-24, max_iter=5000).fit(X, Y)
    for name in ("y_weights_", "y_loadings_"):
        assert_equal_up_to_sign(getattr(model, name), getattr(reference, name))
    assert_equal_up_to_sign(model.y_scores_, reference._y_scores)


def test_canonical_mode_with_a_1d_target_equals_scikit_learn():
    X, Y = three_targets()
    expected = CanonicalReference(n_components=1).fit(X, Y[:, 0]).predict(X)
    ours = PLSCanonical(n_components=1).fit(X, Y[:, 0]).predict(X)
    assert ours.shape == expected.shape
    np.testing.assert_allclose(ours, expected, rtol=1e-8)


@pytest.mark.parametrize("model", [PLSRegression, PLSCanonical])
@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("values", [[5.0, 5.0], [0.1, 0.1], [0.1, 1e6 / 3]])
def test_pls_with_a_constant_target_predicts_the_means(model, scale, values):
    X = np.random.RandomState(0).normal(size=(300, 8))
    Y = np.tile(values, (300, 1))
    with pytest.warns(UserWarning, match="y residual is constant at iteration 0"):
        fitted = model(n_components=2, scale=scale).fit(X, Y)
    np.testing.assert_allclose(fitted.predict(X + 1.0), Y, rtol=1e-12)
    assert fitted.n_iter_ == []


@pytest.mark.parametrize("model,reference,n_targets,limit", [
    (PLSRegression, Reference, 2, 8),
    (PLSRegression, Reference, 1, 8),
    (PLSCanonical, CanonicalReference, 2, 2),
    (PLSCanonical, CanonicalReference, 1, 1),
])
def test_pls_refuses_more_components_than_scikit_learn(model, reference, n_targets, limit):
    X, Y = three_targets()
    Y = Y[:, :n_targets]
    with pytest.raises(ValueError, match=f"upper bound is {limit}"):
        reference(n_components=limit + 1).fit(X, Y)
    with pytest.raises(ValueError, match=f"between 1 and {limit}"):
        model(n_components=limit + 1).fit(X, Y)


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("offset", [0.0, 1e6])
def test_pls_on_rank_deficient_x_is_the_least_squares_fit(scale, offset):
    rng = np.random.RandomState(0)
    A = rng.normal(size=(300, 4))
    X = np.column_stack([A, A @ rng.normal(size=(4, 4))]) + offset
    Y = A @ rng.normal(size=(4, 2)) + rng.normal(size=(300, 2))
    with pytest.warns(UserWarning, match="x residual is zero at iteration 4"):
        model = PLSRegression(n_components=6, scale=scale, tol=1e-12, max_iter=5000).fit(X, Y)
    design = np.column_stack([np.ones(300), A])
    expected = design @ np.linalg.lstsq(design, Y, rcond=None)[0]
    np.testing.assert_allclose(model.predict(X), expected, atol=1e-6 * np.ptp(expected))
    assert len(model.n_iter_) == 4


def test_pls_on_constant_x_predicts_the_target_means():
    _, Y = three_targets()
    X = np.full((300, 3), 0.1)
    with pytest.warns(UserWarning, match="x residual is zero at iteration 0"):
        model = PLSRegression(n_components=2).fit(X, Y)
    np.testing.assert_allclose(model.predict(X + 1.0), np.tile(Y.mean(axis=0), (300, 1)), rtol=1e-12)


@pytest.mark.parametrize("model", [PLSRegression, PLSCanonical])
def test_pls_warns_when_the_power_iteration_does_not_converge(model):
    rng = np.random.RandomState(0)
    Q = rng.normal(size=(300, 8))
    Q = np.linalg.qr(Q - Q.mean(axis=0))[0]
    turn = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    Y = np.column_stack([Q[:, 0], 1.001 * Q[:, 1]]) @ turn
    with pytest.warns(UserWarning, match="component 1 did not converge in 50 iterations"):
        fitted = model(n_components=1, scale=False, max_iter=50).fit(Q, Y)
    assert fitted.n_iter_ == [50]


def test_pls_counts_the_iterations_of_each_component():
    X, Y = three_targets()
    expected = Reference(n_components=3, max_iter=2).fit(X, Y[:, 0]).n_iter_
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = PLSRegression(n_components=3, max_iter=2).fit(X, Y[:, 0])
    assert model.n_iter_ == expected == [1, 1, 1]


@pytest.mark.parametrize("n_samples,n_targets,n_components,limit", [
    (300, 2, 3, 2),
    (300, 1, 2, 1),
    (2, 3, 3, 2),
    (300, 3, 0, 3),
])
def test_cca_refuses_a_component_count_that_scikit_learn_refuses(n_samples, n_targets, n_components, limit):
    X, Y = three_targets()
    X, Y = X[:n_samples], Y[:n_samples, :n_targets]
    with pytest.raises(ValueError):
        CCAReference(n_components=n_components).fit(X, Y)
    with pytest.raises(ValueError, match=f"n_components={n_components} must be between 1 and {limit}"):
        CCA(n_components=n_components).fit(X, Y)


def r2(y, prediction):
    return 1 - ((y - prediction.ravel()) ** 2).sum() / ((y - y.mean()) ** 2).sum()


@pytest.mark.parametrize("n_samples,spread", [(20000, 1e-3), (200000, 1e-2)])
@pytest.mark.parametrize("scale", [True, False])
def test_pls_keeps_a_column_with_a_large_offset_and_a_small_spread(n_samples, spread, scale):
    z = np.random.RandomState(0).normal(size=(n_samples, 2))
    X = np.column_stack([1.7e9 + spread * z[:, 0], z[:, 1] * (1.0 if scale else spread)])
    y = 3 * z[:, 0] + z[:, 1]
    model = PLSRegression(n_components=2, scale=scale).fit(X, y)
    design = np.column_stack([np.ones(n_samples), X[:, 0] - 1.7e9, X[:, 1]])
    expected = r2(y, design @ np.linalg.lstsq(design, y, rcond=None)[0])
    assert expected > 0.999
    assert r2(y, model.predict(X)) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("n_samples", [20000, 200000])
def test_pls_sees_a_constant_column_in_many_rows(n_samples):
    X = np.random.RandomState(0).normal(size=(n_samples, 2))
    Y = np.tile([0.1, 1.7e9 + 0.1], (n_samples, 1))
    with pytest.warns(UserWarning, match="y residual is constant at iteration 0"):
        model = PLSRegression(n_components=2).fit(X, Y)
    np.testing.assert_allclose(model.predict(X), Y, rtol=1e-15)


def test_pls_counts_a_column_of_a_few_ulps_as_constant():
    X = np.random.RandomState(0).normal(size=(300, 2))
    y = np.full(300, 5.0)
    y[::2] = np.nextafter(5.0, 6.0)
    with pytest.warns(UserWarning, match="y residual is constant at iteration 0"):
        PLSRegression(n_components=2).fit(X, y)


@pytest.mark.parametrize("model", [PLSRegression, PLSCanonical])
@pytest.mark.parametrize("n_samples", [30, 2000])
def test_pls_does_not_fit_the_noise_of_a_large_offset_column(model, n_samples):
    rng = np.random.RandomState(0)
    t, b = np.sort(rng.uniform(0, 3600, n_samples)), rng.normal(size=n_samples)
    X = np.column_stack([1.7e9 + t, t, b])
    Y = np.column_stack([t / 3600 + b, t / 3600 - b, b]) + 0.3 * rng.normal(size=(n_samples, 3))
    with pytest.warns(UserWarning, match="x residual is zero at iteration 2"):
        fitted = model(n_components=3).fit(X, Y)
    assert len(fitted.n_iter_) == 2
    design = np.column_stack([np.ones(n_samples), t, b])
    expected = design @ np.linalg.lstsq(design, Y, rcond=None)[0]
    if model is PLSRegression:
        np.testing.assert_allclose(fitted.predict(X), expected, atol=1e-6 * np.ptp(expected))


FACTORS = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))


def test_pls_stops_when_the_residuals_have_no_covariance():
    x0, x1, _ = FACTORS.T
    with pytest.warns(UserWarning, match="no covariance at iteration 1"):
        fitted = PLSRegression(n_components=3).fit(FACTORS, x0 + 2 * x1 + x0 * x1)
    np.testing.assert_allclose(fitted.predict(FACTORS), x0 + 2 * x1, atol=1e-12)


def test_canonical_mode_stops_when_the_residuals_have_no_covariance():
    x0 = FACTORS[:, 0]
    Y = np.column_stack([x0, x0 * FACTORS[:, 1]])
    with pytest.warns(UserWarning, match="no covariance at iteration 1"):
        fitted = PLSCanonical(n_components=2).fit(FACTORS, Y)
    np.testing.assert_allclose(fitted.predict(FACTORS), np.column_stack([x0, 0 * x0]), atol=1e-12)


def test_pls_starts_from_a_target_that_x_can_predict():
    x0, x1, _ = FACTORS.T
    Y = np.column_stack([10 * x0 * x1, x0])
    model = PLSRegression(n_components=1, scale=False).fit(FACTORS, Y)
    np.testing.assert_allclose(model.predict(FACTORS), np.column_stack([0 * x0, x0]), atol=1e-12)


def test_canonical_mode_stops_when_y_is_exhausted():
    X, Y = three_targets()
    with pytest.warns(UserWarning, match="y residual is constant at iteration 1"):
        model = PLSCanonical(n_components=2).fit(X, Y[:, [0, 0]])
    assert len(model.n_iter_) == 1


def test_canonical_mode_does_not_fit_the_noise_of_a_large_offset_target():
    rng = np.random.RandomState(0)
    t, b = rng.uniform(0, 3600, 30), rng.normal(size=30)
    X = rng.normal(size=(30, 3))
    with pytest.warns(UserWarning, match="y residual is constant at iteration 2"):
        model = PLSCanonical(n_components=3).fit(X, np.column_stack([1.7e9 + t, t, b]))
    assert len(model.n_iter_) == 2


def test_pls_stops_when_only_the_noise_of_x_is_left_in_y():
    z = np.random.RandomState(0).normal(size=(200, 3))
    Q = np.linalg.qr(z - z.mean(axis=0))[0]
    X = np.column_stack([1.7e9 + 1e3 * Q[:, 0], Q[:, 1], Q[:, 2]])
    with pytest.warns(UserWarning, match="y residual is constant at iteration 1"):
        PLSRegression(n_components=3).fit(X, Q[:, 0])


@pytest.mark.parametrize("offset_block", ["x", "y"])
def test_pls_finds_no_covariance_in_the_noise_of_a_large_offset_block(offset_block):
    z = np.random.RandomState(0).normal(size=(200, 3))
    Q = np.linalg.qr(z - z.mean(axis=0))[0]
    X, y = Q[:, :2], Q[:, 2]
    if offset_block == "x":
        X = 1.7e9 + 1e3 * X
    else:
        y = 1.7e9 + 1e3 * y
    with pytest.warns(UserWarning, match="no covariance at iteration 0"):
        model = PLSRegression(n_components=2).fit(X, y)
    np.testing.assert_allclose(model.predict(X), np.full(200, y.mean()), rtol=1e-12, atol=1e-15)


@pytest.mark.xfail(strict=True, reason="#29")
def test_pls_fits_many_components_of_collinear_features_with_an_offset():
    rng = np.random.RandomState(0)
    peaks = np.exp(-(np.linspace(0, 1, 200) - rng.rand(8)[:, None]) ** 2 / .02)
    C = rng.rand(100, 8)
    X = C @ peaks + 1e-3 * rng.normal(size=(100, 200))
    y = C @ rng.normal(size=8) + .01 * rng.normal(size=100)
    expected = r2(y, Reference(n_components=60).fit(X, y).predict(X))
    model = PLSRegression(n_components=60).fit(X + 1e6, y)
    assert len(model.n_iter_) == 60
    assert r2(y, model.predict(X + 1e6)) == pytest.approx(expected, abs=1e-6)
