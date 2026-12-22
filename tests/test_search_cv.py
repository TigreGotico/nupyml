"""``cv``, ``scoring`` and the result tables of the searches, against scikit-learn."""
import numpy as np
import pytest
from sklearn import linear_model as sk_linear
from sklearn import model_selection as sk

import nupyml.model_selection as ms
from nupyml.base import BaseEstimator, RegressorMixin
from nupyml.evolutionary import GASearchCV
from nupyml.linear_model import Ridge

X = np.random.RandomState(0).randn(60, 4)
Y = X @ [1.0, -2.0, 0.0, 3.0] + np.random.RandomState(1).randn(60)
ALPHAS = [0.01, 10.0, 100.0]
GRID = {"alpha": ALPHAS}


def pairs():
    """Three folds that no integer ``cv`` gives."""
    return list(sk.KFold(3, shuffle=True, random_state=5).split(X))


CV_FORMS = {"list": pairs, "generator": lambda: (pair for pair in pairs()),
            "tuple of lists": lambda: tuple((a.tolist(), b.tolist()) for a, b in pairs())}

SEARCHES = {
    "grid": lambda cv: ms.GridSearchCV(Ridge(), GRID, cv=cv),
    "randomized": lambda cv: ms.RandomizedSearchCV(Ridge(), GRID, n_iter=4, cv=cv,
                                                   random_state=0),
    "halving": lambda cv: ms.HalvingGridSearchCV(Ridge(), GRID, cv=cv, random_state=0),
    "hyperband": lambda cv: ms.HyperbandSearchCV(Ridge(), GRID, min_resource=20, cv=cv,
                                                 random_state=0),
    "tpe": lambda cv: ms.TPESearchCV(Ridge(), GRID, n_iter=6, n_startup=3, cv=cv,
                                     random_state=0),
    # BOHB has no n_resources column, so each of its rounds here sees all rows
    "bohb": lambda cv: ms.BOHBSearchCV(Ridge(), GRID, min_resource=len(X), cv=cv,
                                       random_state=0),
    "genetic": lambda cv: GASearchCV(Ridge(), GRID, cv=cv, population_size=6,
                                     n_generations=3, random_state=0),
}


def sk_scores(alpha, **kwargs):
    return sk.cross_val_score(sk_linear.Ridge(alpha=alpha), X, Y, cv=pairs(), **kwargs)


@pytest.mark.parametrize("form", CV_FORMS)
@pytest.mark.parametrize("name", SEARCHES)
def test_search_takes_pairs_as_cv(name, form):
    model = SEARCHES[name](CV_FORMS[form]()).fit(X, Y)
    results = model.cv_results_
    n_resources = results.get("n_resources", np.full(len(results["params"]), len(X)))
    full = np.flatnonzero(n_resources == len(X))
    assert len(full)
    for i in full:
        np.testing.assert_allclose(results["mean_test_score"][i],
                                   sk_scores(results["params"][i]["alpha"]).mean())
    if name not in ("halving", "hyperband"):   # their best can come from a small round
        tried = [params["alpha"] for params in results["params"]]
        assert model.best_params_["alpha"] == max(tried, key=lambda a: sk_scores(a).mean())


def test_bohb_rounds_on_sampled_rows_take_pairs():
    model = ms.BOHBSearchCV(Ridge(), GRID, min_resource=20, cv=pairs(), random_state=0).fit(X, Y)
    assert len(model.cv_results_["params"]) > 1
    assert np.all(np.isfinite(model.cv_results_["mean_test_score"]))


@pytest.mark.parametrize("form", CV_FORMS)
def test_functions_take_pairs_as_cv(form):
    cv = CV_FORMS[form]
    ours, theirs = Ridge(), sk_linear.Ridge()
    np.testing.assert_allclose(ms.cross_val_score(ours, X, Y, cv=cv()), sk_scores(1.0))
    np.testing.assert_allclose(ms.cross_val_predict(ours, X, Y, cv=cv()),
                               sk.cross_val_predict(theirs, X, Y, cv=pairs()))
    sizes = [0.25, 0.5, 1.0]
    got = ms.learning_curve(ours, X, Y, train_sizes=sizes, cv=cv())
    expected = sk.learning_curve(theirs, X, Y, train_sizes=sizes, cv=pairs())
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b)
    got = ms.validation_curve(ours, X, Y, "alpha", ALPHAS, cv=cv())
    expected = sk.validation_curve(theirs, X, Y, param_name="alpha", param_range=ALPHAS,
                                   cv=pairs())
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b)


def test_a_used_generator_raises():
    cv = (pair for pair in pairs())
    ms.cross_val_score(Ridge(), X, Y, cv=cv)
    with pytest.raises(ValueError, match="no \\(train, test\\) pairs"):
        ms.cross_val_score(Ridge(), X, Y, cv=cv)


def test_cross_val_predict_refuses_folds_that_are_not_a_partition():
    with pytest.raises(ValueError, match="partition"):
        sk.cross_val_predict(sk_linear.Ridge(), X, Y, cv=pairs()[:2])
    with pytest.raises(ValueError, match="partition"):
        ms.cross_val_predict(Ridge(), X, Y, cv=pairs()[:2])


def test_cv_takes_a_numpy_integer():
    np.testing.assert_allclose(ms.cross_val_score(Ridge(), X, Y, cv=np.int64(3)),
                               sk.cross_val_score(sk_linear.Ridge(), X, Y, cv=3))


@pytest.mark.parametrize("shuffle", [False, True])
def test_learning_curve_shuffles_with_random_state(shuffle):
    kwargs = dict(train_sizes=[0.25, 0.5, 1.0], shuffle=shuffle, random_state=3)
    got = ms.learning_curve(Ridge(), X, Y, cv=ms.KFold(3), **kwargs)
    expected = sk.learning_curve(sk_linear.Ridge(), X, Y, cv=sk.KFold(3), **kwargs)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b)


class Scaled(BaseEstimator, RegressorMixin):
    """Predict ``factor * 1e7`` times the first column; ``fit`` learns nothing."""

    def __init__(self, factor=1.0):
        self.factor = factor

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return self.factor * 1e7 * X[:, 0]


def test_genetic_search_scores_two_small_values_apart():
    y = 2 * X[:, 0]
    search = GASearchCV(Scaled(), {"factor": [1e-7, 2e-7]}, cv=ms.KFold(3),
                        population_size=8, n_generations=3, random_state=0).fit(X, y)
    assert search.n_evaluations_ == 2
    assert search.best_params_ == {"factor": 2e-7}
    assert search.best_score_ == pytest.approx(1.0)


@pytest.mark.parametrize("scoring", [None, "neg_mean_squared_error"])
def test_grid_search_table_matches_scikit_learn(scoring):
    ours = ms.GridSearchCV(Ridge(), GRID, cv=ms.KFold(3), scoring=scoring).fit(X, Y)
    theirs = sk.GridSearchCV(sk_linear.Ridge(), GRID, cv=sk.KFold(3),
                             scoring=scoring).fit(X, Y)
    assert ours.cv_results_["params"] == theirs.cv_results_["params"]
    for key in ("mean_test_score", "std_test_score"):
        np.testing.assert_allclose(ours.cv_results_[key], theirs.cv_results_[key])
    assert ours.best_params_ == theirs.best_params_
    assert ours.best_score_ == pytest.approx(theirs.best_score_)


def test_genetic_search_history_is_in_generation_order():
    search = GASearchCV(Ridge(), {"alpha": (0.01, 100.0)}, cv=ms.KFold(3),
                        population_size=4, n_generations=8, random_state=2).fit(X, Y)
    history = search.history_
    assert np.all(np.diff(history) >= 0)      # the elite is never lost
    assert history[0] < history[-1] == search.best_score_
