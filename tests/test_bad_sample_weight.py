"""A ``sample_weight`` with no meaning is a ``ValueError`` in each ``fit`` that takes it.

The registry gives the estimators. The rules for a negative weight and for a
weight of 0 follow scikit-learn.
"""
import inspect

import numpy as np
import pytest
import sklearn.isotonic

from nupyml.cluster import KMeans
from nupyml.isotonic import IsotonicRegression
from nupyml.linear_model import (LinearRegression, LogisticRegression, PoissonRegressor,
                                 QuantileRegressor, Ridge, SGDRegressor)
from nupyml.naive_bayes import GaussianNB, MultinomialNB
from nupyml.registry import all_estimators
from nupyml.svm import SVC
from nupyml.tree import DecisionTreeRegressor

N = 40
X = np.abs(np.random.RandomState(0).normal(size=(N, 3))) + 0.1
LABELS = (X[:, 0] > X[:, 1]).astype(int)
TARGET = X @ [1.0, 2.0, 0.5]
SENTENCES = [np.array([[0], [1], [0]]), np.array([[1], [0]])] * 3
TAGS = [np.array([0, 1, 0]), np.array([1, 0])] * 3

WEIGHTED = [(name, cls, method) for name, cls in all_estimators()
            for method in ("fit", "partial_fit")
            if hasattr(cls, method)
            and "sample_weight" in inspect.signature(getattr(cls, method)).parameters]


def _fit(name, cls, method, weight):
    required = [p for p in inspect.signature(cls).parameters.values()
                if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD]
    est = cls(LogisticRegression()) if required else cls()
    x, y, kwargs = X, LABELS, {}
    if name.startswith("sequence."):
        x, y = SENTENCES, TAGS
        if "Triangular" in name:
            y = [(i % 2, tags) for i, tags in enumerate(TAGS)]
        ends = np.cumsum([len(s) for s in SENTENCES])[:-1]
        weight = np.split(weight, ends)
    elif name.startswith("isotonic."):
        x, y = X[:, 0], TARGET
    elif "Regress" in name or "SVR" in name or "WLS" in name:
        y = TARGET
    if method == "partial_fit" and "classes" in inspect.signature(est.partial_fit).parameters:
        kwargs["classes"] = [0, 1]
    getattr(est, method)(x, y, sample_weight=weight, **kwargs)


def _with(value):
    weight = np.ones(N)
    weight[3] = value
    return weight


def test_the_registry_has_the_weighted_estimators():
    assert len(WEIGHTED) >= 44


@pytest.mark.parametrize("name, cls, method", WEIGHTED,
                         ids=[f"{n}.{m}" for n, _, m in WEIGHTED])
@pytest.mark.parametrize("bad", ["nan", "inf", "zero"])
def test_a_weight_with_no_meaning_is_refused(name, cls, method, bad):
    n = 15 if name.startswith("sequence.") else N
    weight = np.ones(n)
    _fit(name, cls, method, weight)                      # the data itself is valid
    if bad == "zero":
        weight = np.zeros(n)
    else:
        weight[3] = float(bad)
    with pytest.raises(ValueError, match="sample.weight"):
        _fit(name, cls, method, weight)


@pytest.mark.parametrize("cls", [KMeans, LinearRegression, Ridge, QuantileRegressor])
def test_a_negative_weight_is_refused_where_scikit_learn_refuses_it(cls):
    with pytest.raises(ValueError, match="negative"):
        cls().fit(X, TARGET, sample_weight=_with(-1.0))


@pytest.mark.parametrize("cls, y", [
    (LogisticRegression, LABELS), (PoissonRegressor, TARGET), (GaussianNB, LABELS),
    (MultinomialNB, LABELS), (SVC, LABELS), (DecisionTreeRegressor, TARGET),
])
def test_a_negative_weight_is_kept_where_scikit_learn_takes_it(cls, y):
    cls().fit(X, y, sample_weight=_with(-0.5))


def test_svc_refuses_weights_that_leave_no_row():
    with pytest.raises(ValueError, match="above 0"):
        SVC().fit(X, LABELS, sample_weight=-np.ones(N))


def test_one_number_is_the_weight_of_each_row():
    np.testing.assert_allclose(Ridge().fit(X, TARGET, sample_weight=2.0).coef_,
                               Ridge().fit(X, TARGET, sample_weight=np.full(N, 2.0)).coef_)


def test_a_later_partial_fit_refuses_weights_that_are_all_0():
    model = SGDRegressor()
    model.partial_fit(X, TARGET)
    with pytest.raises(ValueError, match="0 for each row"):
        model.partial_fit(X, TARGET, sample_weight=np.zeros(N))


@pytest.mark.parametrize("increasing", [True, "auto"])
def test_isotonic_leaves_out_rows_with_a_weight_of_0_or_less(increasing):
    rng = np.random.RandomState(1)
    for _ in range(30):
        x = rng.randint(0, 12, size=20).astype(float)
        y, weight = x + 4 * rng.normal(size=20), rng.uniform(-1, 2, size=20)
        weight[:3] = 0.0
        grid = np.linspace(-1, 13, 57)
        ours = IsotonicRegression(increasing=increasing).fit(x, y, sample_weight=weight)
        reference = sklearn.isotonic.IsotonicRegression(
            increasing=increasing, out_of_bounds="clip").fit(x, y, sample_weight=weight)
        np.testing.assert_allclose(ours.predict(grid), reference.predict(grid), atol=1e-9)
    with pytest.raises(ValueError, match="above 0"):
        IsotonicRegression().fit(x, y, sample_weight=-np.ones(20))
