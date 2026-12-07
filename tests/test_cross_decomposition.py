import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression as Reference

from nupyml.cross_decomposition import CCA, PLSRegression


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
