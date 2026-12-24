"""StreamingLinearDiscriminantAnalysis against batch LDA.

The expected values come from a closed form, from a direct batch computation
written here, and from scikit-learn.
"""
import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA

import nupyml
from nupyml.discriminant import (LinearDiscriminantAnalysis,
                                 StreamingLinearDiscriminantAnalysis as SLDA)
from nupyml.utils.estimator_checks import check_estimator


def _data(n=60, d=4, k=3, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(k, size=n)
    X = rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + 2.0 * rng.normal(size=(k, d))[y]
    return X, y


def _batch(X, y, reg):
    """Means, covariance, weights and offsets of LDA, computed from all rows."""
    classes = np.unique(y)
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    R = X - means[np.searchsorted(classes, y)]
    cov = R.T @ R / max(len(X) - len(classes), 1) + reg * np.eye(X.shape[1])
    priors = np.array([(y == c).mean() for c in classes])
    mean = X.mean(axis=0)
    coef = np.linalg.solve(cov, (means - mean).T).T
    intercept = -0.5 * (coef * (means - mean)).sum(axis=1) + np.log(priors) - coef @ mean
    return classes, means, cov, coef, intercept


def test_one_dimension_closed_form():
    # class 0: mean 1, scatter 2; class 1: mean 12, scatter 8; covariance 10 / 2
    model = SLDA(reg=0.0)
    for x, label in [(0, 0), (10, 1), (2, 0), (14, 1)]:
        model.partial_fit([[x]], [label])
    np.testing.assert_allclose(model.means_, [[1.0], [12.0]])
    np.testing.assert_allclose(model.covariance_, [[5.0]])
    # the mean of all samples is 6.5, so the class means are at -5.5 and 5.5
    np.testing.assert_allclose(model.coef_, [[-1.1], [1.1]])
    np.testing.assert_allclose(model.intercept_,
                               np.array([4.125, -10.175]) + np.log(0.5))
    # the scores meet where -1.1 x + 4.125 = 1.1 x - 10.175, at x = 6.5
    np.testing.assert_array_equal(model.predict([[6.4], [6.6]]), [0, 1])
    p = 1.0 / (1.0 + np.exp(2.4 * 7 - 14.4 - (0.2 * 7 - 0.1)))
    np.testing.assert_allclose(model.predict_proba([[7.0]]), [[p, 1 - p]])


def test_equals_batch_lda_after_each_sample():
    X, y = _data()
    y = np.sort(y)[::-1]          # the classes arrive one after the other
    model = SLDA(reg=0.1)
    for i in range(len(X)):
        model.partial_fit(X[i:i + 1], y[i:i + 1])
        classes, means, cov, coef, intercept = _batch(X[:i + 1], y[:i + 1], 0.1)
        np.testing.assert_array_equal(model.classes_, classes)
        np.testing.assert_allclose(model.means_, means, atol=1e-10)
        np.testing.assert_allclose(model.covariance_, cov, atol=1e-9)
        np.testing.assert_allclose(model.coef_, coef, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(model.intercept_, intercept, rtol=1e-8, atol=1e-8)
    batch = LinearDiscriminantAnalysis(reg=0.1).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), batch.predict_proba(X), atol=1e-9)


@pytest.mark.parametrize("size", [1, 7, 60])
def test_batch_size_does_not_change_the_model(size):
    X, y = _data(seed=1)
    model = SLDA()
    for start in range(0, len(X), size):
        model.partial_fit(X[start:start + size], y[start:start + size])
    _, means, cov, coef, intercept = _batch(X, y, 1e-6)
    np.testing.assert_allclose(model.means_, means, atol=1e-10)
    np.testing.assert_allclose(model.covariance_, cov, atol=1e-9)
    np.testing.assert_allclose(model.coef_, coef, rtol=1e-6)
    np.testing.assert_allclose(model.intercept_, intercept, rtol=1e-6)


def test_statistics_equal_scikit_learn():
    X, y = _data(seed=2)
    ref = SkLDA(solver="lsqr", store_covariance=True).fit(X, y)
    model = SLDA(reg=0.0).fit(X, y)
    np.testing.assert_allclose(model.means_, ref.means_)
    np.testing.assert_allclose(model.priors_, ref.priors_)
    # scikit-learn divides the pooled scatter by n, this model by n - k
    np.testing.assert_allclose(model.covariance_ * (60 - 3) / 60, ref.covariance_)


def test_new_class_with_a_longer_text_label():
    model = SLDA().fit([[0.0, 0.0], [1.0, 0.0]], ["b", "b"])
    model.partial_fit([[9.0, 9.0]], ["a longer label"])
    np.testing.assert_array_equal(model.classes_, ["a longer label", "b"])
    np.testing.assert_allclose(model.means_, [[9.0, 9.0], [0.5, 0.0]])
    np.testing.assert_array_equal(model.class_count_, [1, 2])
    np.testing.assert_array_equal(model.predict([[9.0, 9.0]]), ["a longer label"])


def test_solution_follows_an_update():
    X, y = _data(seed=3)
    model = SLDA().fit(X[:30], y[:30])
    model.predict(X)              # solves the weights of the first 30 rows
    model.partial_fit(X[30:], y[30:])
    np.testing.assert_allclose(model.coef_, _batch(X, y, 1e-6)[3], rtol=1e-6)


def test_fit_forgets_and_partial_fit_first_equals_fit():
    X, y = _data(seed=4)
    a = SLDA().fit(X + 5.0, y + 7).fit(X, y)
    b = SLDA().partial_fit(X, y)
    np.testing.assert_array_equal(a.classes_, [0, 1, 2])
    np.testing.assert_array_equal(a.decision_function(X), b.decision_function(X))


def test_one_sample_one_class():
    model = SLDA().partial_fit([[1.0, 2.0]], [5])
    np.testing.assert_array_equal(model.predict([[100.0, -3.0]]), [5])
    np.testing.assert_allclose(model.predict_proba([[0.0, 0.0]]), [[1.0]])
    np.testing.assert_allclose(model.covariance_, 1e-6 * np.eye(2))


def test_constant_feature_and_ties():
    X = [[1.0, 3.0], [1.0, 3.0]]
    model = SLDA().fit(X, ["y", "x"])
    np.testing.assert_allclose(model.predict_proba(X), 0.5)
    np.testing.assert_array_equal(model.predict(X), ["x", "x"])


def test_singular_covariance_without_reg():
    model = SLDA(reg=0.0).fit([[1.0, 3.0], [2.0, 3.0]], [0, 1])
    with pytest.raises(ValueError, match="reg > 0"):
        model.predict([[1.0, 3.0]])


@pytest.mark.parametrize("X, y", [
    (np.zeros((0, 2)), np.zeros(0)),
    ([[np.nan, 0.0]], [0]),
    ([[np.inf, 0.0]], [0]),
    ([0.0, 1.0], [0, 1]),
    ([[0.0, 1.0]], [0, 1]),
    ([[0.0, 1.0]], [np.nan]),
])
def test_bad_input_leaves_the_model_unchanged(X, y):
    model = SLDA().fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    for method in (model.fit, model.partial_fit):
        with pytest.raises(ValueError):
            method(X, y)
    np.testing.assert_array_equal(model.class_count_, [1, 1])
    np.testing.assert_allclose(model.means_, [[0.0, 0.0], [1.0, 1.0]])


def test_wrong_features_label_kind_and_reg():
    model = SLDA().fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    with pytest.raises(ValueError, match="features"):
        model.partial_fit([[1.0]], [0])
    with pytest.raises(ValueError, match="features"):
        model.predict([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="text labels"):
        model.partial_fit([[1.0, 1.0]], ["a"])
    with pytest.raises(ValueError, match="reg"):
        SLDA(reg=-1.0).fit([[0.0]], [0])
    with pytest.raises(RuntimeError):
        SLDA().predict([[0.0]])


def test_estimator_checks():
    assert check_estimator(SLDA())


@pytest.mark.parametrize("solve_first", [False, True])
def test_save_load_and_continue(tmp_path, solve_first):
    X, y = _data(seed=5)
    model = SLDA().fit(X[:40], y[:40])
    if solve_first:
        model.predict(X)
    nupyml.save(model, tmp_path / "m.npz")
    loaded = nupyml.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(loaded.decision_function(X), model.decision_function(X))
    loaded.partial_fit(X[40:], y[40:])
    model.partial_fit(X[40:], y[40:])
    np.testing.assert_array_equal(loaded.decision_function(X), model.decision_function(X))
