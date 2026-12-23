"""Poisson, gamma and Tweedie regression on features of very different scales.

The reference is scikit-learn's Newton solver, which minimises the same
penalised mean deviance with another algorithm.
"""
import warnings

import numpy as np
import pytest
from sklearn import datasets
from sklearn import linear_model as sk

import nupyml.linear_model as lm

XFAIL = pytest.mark.xfail(strict=True, reason="the GLM solver stops at its start")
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


@XFAIL
@pytest.mark.parametrize("data", ["wine", "breast_cancer"])
@pytest.mark.parametrize("name", LOG_MODELS)
def test_fit_on_raw_features(name, data):
    X, y = DATA_SETS[data](return_X_y=True)
    assert_matches_reference(name, X, y + 1.0)


@XFAIL
@pytest.mark.parametrize("name", LOG_MODELS)
def test_fit_on_iris(name):
    X, y = DATA_SETS["iris"](return_X_y=True)
    assert_matches_reference(name, X, y + 1.0)


@XFAIL
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
@pytest.mark.parametrize("name", LOG_MODELS)
def test_fit_without_penalty_and_with_weights(name, scale):
    X, y = DATA_SETS["wine"](return_X_y=True)
    weights = np.random.RandomState(0).rand(len(y))
    assert_matches_reference(name, X, (y + 1.0) * scale, alpha=0.0,
                             sample_weight=weights)


@XFAIL
def test_identity_link_on_raw_features():
    X, y = DATA_SETS["wine"](return_X_y=True)
    assert_matches_reference("Tweedie-identity", X, y + 1.0)


@XFAIL
@pytest.mark.parametrize("name", LOG_MODELS)
def test_stop_at_the_iteration_limit_warns(name):
    X, y = DATA_SETS["wine"](return_X_y=True)
    ours, _, params = MODELS[name]
    with pytest.warns(UserWarning, match="did not converge in 2 iterations"):
        ours(max_iter=2, **params).fit(X, y + 1.0)
