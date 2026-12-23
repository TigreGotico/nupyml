"""Poisson, gamma and Tweedie regression on features of very different scales.

The reference is scikit-learn's Newton solver, which minimises the same
penalised mean deviance with another algorithm.
"""
import itertools
import tracemalloc
import warnings

import numpy as np
import pytest
from sklearn import datasets
from sklearn import linear_model as sk

import nupyml.linear_model as lm

MODELS = {
    "Poisson": (lm.PoissonRegressor, sk.PoissonRegressor, {}),
    "Gamma": (lm.GammaRegressor, sk.GammaRegressor, {}),
    "Tweedie": (lm.TweedieRegressor, sk.TweedieRegressor,
                {"power": 1.5, "link": "log"}),
    "Tweedie-identity": (lm.TweedieRegressor, sk.TweedieRegressor, {"power": 0}),
}
LOG_MODELS = ["Poisson", "Gamma", "Tweedie"]
DATA_SETS = {"iris": datasets.load_iris, "wine": datasets.load_wine,
             "breast_cancer": datasets.load_breast_cancer}


def assert_matches_reference(name, X, y, alpha=1.0, sample_weight=None):
    ours, theirs, params = MODELS[name]
    reference = theirs(alpha=alpha, solver="newton-cholesky", tol=1e-10,
                       max_iter=1000, **params)
    reference.fit(X, y, sample_weight=sample_weight)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = ours(alpha=alpha, **params)
        model.fit(X, y, sample_weight=sample_weight)
    np.testing.assert_allclose(model.predict(X), reference.predict(X), rtol=2e-5)


@pytest.mark.parametrize("data", ["wine", "breast_cancer"])
@pytest.mark.parametrize("name", LOG_MODELS)
def test_fit_on_raw_features(name, data):
    X, y = DATA_SETS[data](return_X_y=True)
    assert_matches_reference(name, X, y + 1.0)


@pytest.mark.parametrize("name", LOG_MODELS)
def test_fit_on_iris(name):
    X, y = DATA_SETS["iris"](return_X_y=True)
    assert_matches_reference(name, X, y + 1.0)


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
@pytest.mark.parametrize("name", LOG_MODELS)
def test_fit_without_penalty_and_with_weights(name, scale):
    X, y = DATA_SETS["wine"](return_X_y=True)
    weights = np.random.RandomState(0).rand(len(y))
    assert_matches_reference(name, X, (y + 1.0) * scale, alpha=0.0,
                             sample_weight=weights)


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_identity_link_on_raw_features(scale):
    X, y = DATA_SETS["wine"](return_X_y=True)
    assert_matches_reference("Tweedie-identity", X, (y + 1.0) * scale)


@pytest.mark.parametrize("name", LOG_MODELS)
def test_stop_at_the_iteration_limit_warns(name):
    X, y = DATA_SETS["wine"](return_X_y=True)
    ours, _, params = MODELS[name]
    with pytest.warns(UserWarning, match="did not converge in 2 iterations"):
        ours(max_iter=2, **params).fit(X, y + 1.0)


XFAIL = pytest.mark.xfail(strict=True, reason="review of PR 89")
CONSTANTS = [1e-12, 1e-8, 0.1, 7.7, 1e5]


@XFAIL
@pytest.mark.parametrize("link", ["log", "identity"])
@pytest.mark.parametrize("power", [0, 1, 1.5, 2, 3])
def test_constant_target_gives_that_constant_and_no_warning(power, link):
    X = np.random.RandomState(0).randn(40, 3)
    some_weights = np.random.RandomState(1).rand(40)
    # with the identity link a tiny target has no scale for the gradient test
    constants = CONSTANTS if link == "log" else CONSTANTS[2:]
    for value, alpha, weights in itertools.product(constants, [0.0, 1.0],
                                                   [None, some_weights]):
        case = f"{value=} {alpha=} weighted={weights is not None}"
        y = np.full(40, value)
        model = lm.TweedieRegressor(power=power, link=link, alpha=alpha)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model.fit(X, y, sample_weight=weights)
        np.testing.assert_allclose(model.predict(X), y, rtol=1e-6, err_msg=case)


@XFAIL
@pytest.mark.parametrize("power", [1, 1.5, 2, 3])
def test_almost_constant_target(power):
    rng = np.random.RandomState(0)
    X = rng.randn(40, 3)
    for value in [0.1, 7.7, 1e5]:
        y = value * (1 + 1e-12 * rng.rand(40))
        model = lm.TweedieRegressor(power=power, link="log").fit(X, y)
        np.testing.assert_allclose(model.predict(X), y, rtol=1e-6)


@XFAIL
def test_dense_fit_makes_no_copy_of_the_data():
    X = np.random.RandomState(0).rand(200, 20_000)
    y = np.arange(200) % 3 + 1.0
    tracemalloc.start()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            lm.PoissonRegressor(max_iter=2).fit(X, y)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < X.nbytes / 2, f"peak {peak} bytes"


def test_stop_at_the_limit_warns_even_with_a_small_gradient():
    X, y = DATA_SETS["wine"](return_X_y=True)
    needed = lm.PoissonRegressor().fit(X, y + 1.0).n_iter_
    with pytest.warns(UserWarning, match="did not converge"):
        lm.PoissonRegressor(max_iter=needed - 2).fit(X, y + 1.0)


def test_failed_line_search_warns(monkeypatch):
    right = lm.PoissonRegressor._deviance_grad

    def wrong_gradient(self, theta, X, y, w, d):
        loss, grad = right(self, theta, X, y, w, d)
        return loss, -grad

    monkeypatch.setattr(lm.PoissonRegressor, "_deviance_grad", wrong_gradient)
    X, y = DATA_SETS["iris"](return_X_y=True)
    with pytest.warns(UserWarning, match="did not converge"):
        model = lm.PoissonRegressor().fit(X, y + 1.0)
    assert model.n_iter_ < model.max_iter
