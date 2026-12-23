"""Linear regressors with a target of several columns, against scikit-learn."""
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import linear_model as sk
from sklearn.model_selection import KFold as SkKFold

import nupyml.linear_model as lm
from nupyml.persistence import load, save

TIGHT = dict(tol=1e-12, max_iter=20000)
ALPHAS = (0.1, 1.0, 10.0)

# name -> (our model, the scikit-learn model), each from ``fit_intercept``
PAIRS = {
    "LinearRegression": (lm.LinearRegression, sk.LinearRegression),
    "Ridge": (lm.Ridge, sk.Ridge),
    "RidgeCV": (
        lambda **kw: lm.RidgeCV(alphas=ALPHAS, **kw),
        lambda **kw: sk.RidgeCV(alphas=ALPHAS, cv=SkKFold(5),
                                scoring="neg_mean_squared_error", **kw)),
    "Lasso": (lambda **kw: lm.Lasso(alpha=0.1, **TIGHT, **kw),
              lambda **kw: sk.Lasso(alpha=0.1, **TIGHT, **kw)),
    "ElasticNet": (lambda **kw: lm.ElasticNet(alpha=0.1, **TIGHT, **kw),
                   lambda **kw: sk.ElasticNet(alpha=0.1, **TIGHT, **kw)),
    "Lars": (lm.Lars, sk.Lars),
    "LassoLars": (lm.LassoLars, lambda **kw: sk.LassoLars(alpha=0.0, **kw)),
    "OrthogonalMatchingPursuit": (
        lambda **kw: lm.OrthogonalMatchingPursuit(n_nonzero_coefs=2, **kw),
        lambda **kw: sk.OrthogonalMatchingPursuit(n_nonzero_coefs=2, **kw)),
}
WEIGHTED = ["LinearRegression", "Ridge"]
SINGLE_TARGET = [
    lm.ARDRegression, lm.BayesianRidge, lm.ElasticNetCV, lm.GammaRegressor, lm.HuberRegressor,
    lm.LassoCV, lm.LinearSVR, lm.PoissonRegressor, lm.QuantileRegressor, lm.SGDRegressor,
    lm.TheilSenRegressor, lm.TweedieRegressor,
]


def problem(n=60, seed=0):
    """Three targets; each uses the first two of five features."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 5) * (rng.rand(n, 5) < 0.8)
    W = np.zeros((3, 5))
    W[:, :2] = [[3.0, -2.0], [-4.0, 1.5], [2.0, 5.0]]
    Y = X @ W.T + [1.0, -2.0, 0.5] + 0.05 * rng.randn(n, 3)
    return X, Y


def assert_matches(ours, theirs, X, X_input):
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-8)
    np.testing.assert_allclose(ours.intercept_, theirs.intercept_, atol=1e-8)
    predicted = ours.predict(X_input)
    expected = theirs.predict(X)
    assert predicted.shape == expected.shape
    np.testing.assert_allclose(predicted, expected, atol=1e-8)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix, sp.csr_array])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("name", PAIRS)
def test_several_targets_match_scikit_learn(name, fit_intercept, to_input):
    X, Y = problem()
    ours, theirs = (make(fit_intercept=fit_intercept) for make in PAIRS[name])
    theirs.fit(X, Y)
    ours.fit(to_input(X), Y)
    assert ours.coef_.shape == (3, 5)
    assert_matches(ours, theirs, X, to_input(X))
    np.testing.assert_allclose(ours.score(to_input(X), Y), theirs.score(X, Y), atol=1e-8)


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("name", WEIGHTED)
def test_several_targets_with_sample_weight(name, fit_intercept):
    X, Y = problem()
    weight = np.random.RandomState(1).rand(len(X)) * 3
    ours, theirs = (make(fit_intercept=fit_intercept) for make in PAIRS[name])
    theirs.fit(X, Y, sample_weight=weight)
    ours.fit(X, Y, sample_weight=weight)
    assert_matches(ours, theirs, X, X)


@pytest.mark.parametrize("shape", [(-1,), (-1, 1)])
@pytest.mark.parametrize("name", PAIRS)
def test_one_column_keeps_the_1d_result(name, shape):
    X, Y = problem()
    ours, theirs = (make() for make in PAIRS[name])
    theirs.fit(X, Y[:, 0])
    ours.fit(X, Y[:, 0].reshape(shape))
    assert ours.coef_.shape == (5,)
    assert np.ndim(ours.intercept_) == 0
    assert_matches(ours, theirs, X, X)


@pytest.mark.parametrize("name", PAIRS)
def test_saved_several_target_model_predicts_the_same(name, tmp_path):
    X, Y = problem()
    model = PAIRS[name][0]().fit(X, Y)
    save(model, tmp_path / "model.nupy")
    expected = PAIRS[name][1]().fit(X, Y).predict(X)
    for copy in (load(tmp_path / "model.nupy"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_allclose(copy.predict(X), expected, atol=1e-8)


@pytest.mark.parametrize("bad", [[0, 1], [1]], ids=["both targets", "second target"])
@pytest.mark.parametrize("estimator", [None, lm.Ridge(alpha=1e-8)])
def test_ransac_finds_the_coefficients_of_each_target(estimator, bad):
    X, _ = problem()
    W = np.array([[3.0, -2.0, 0.0, 1.0, 0.0], [0.0, 1.0, 4.0, 0.0, -1.0]])
    Y = X @ W.T + [1.0, -1.0]
    Y[np.ix_(np.arange(0, len(X), 7), bad)] += 50.0
    model = lm.RANSACRegressor(estimator=estimator, residual_threshold=0.5,
                               random_state=0).fit(X, Y)
    np.testing.assert_allclose(model.coef_, W, atol=1e-6)
    np.testing.assert_allclose(model.intercept_, [1.0, -1.0], atol=1e-6)
    np.testing.assert_array_equal(model.inlier_mask_, np.arange(len(X)) % 7 != 0)
    assert model.predict(X).shape == (len(X), 2)


@pytest.mark.parametrize("cls", SINGLE_TARGET, ids=lambda c: c.__name__)
def test_single_target_models_refuse_two_columns(cls):
    X, Y = problem()
    with pytest.raises(ValueError, match="1d array"):
        cls().fit(X, np.abs(Y[:, :2]) + 1)


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("name", PAIRS)
def test_onnx_export_of_several_targets(name, fit_intercept):
    onnx_models = pytest.importorskip("onnx_models")
    from nupyml.export import to_onnx

    X, Y = problem()
    model = PAIRS[name][0](fit_intercept=fit_intercept).fit(X, Y)
    out, = onnx_models.run(to_onnx(model, dtype=np.float64), [X])
    expected = PAIRS[name][1](fit_intercept=fit_intercept).fit(X, Y).predict(X)
    np.testing.assert_allclose(out, expected, atol=1e-8)


@pytest.mark.parametrize("cls,attribute", [(lm.Lars, "coef_path_"), (lm.Lasso, "n_iter_")])
def test_a_solver_record_has_one_entry_for_each_target(cls, attribute):
    X, Y = problem()
    records = getattr(cls().fit(X, Y), attribute)
    assert isinstance(records, list) and len(records) == 3
    for column, record in enumerate(records):
        np.testing.assert_allclose(record, getattr(cls().fit(X, Y[:, column]), attribute))


def test_ridge_cv_builds_its_alphas_from_each_target_mean():
    X, Y = problem()
    Y = Y + [100.0, -100.0, 0.0]
    alphas = lm.RidgeCV(alphas=None).fit(X, Y).alphas_
    largest = np.abs(X.T @ (Y - Y.mean(axis=0))).max() / len(X)
    np.testing.assert_allclose(alphas, np.geomspace(largest, largest * 1e-3, len(alphas)))
