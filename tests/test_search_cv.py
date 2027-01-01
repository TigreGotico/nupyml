"""``cv``, ``scoring`` and the result tables of the searches, against scikit-learn."""
import numpy as np
import pytest
from sklearn import feature_selection as sk_features
from sklearn import linear_model as sk_linear
from sklearn import model_selection as sk
from sklearn import neighbors as sk_neighbors
from sklearn.experimental import enable_halving_search_cv  # noqa: F401

import nupyml.model_selection as ms
from nupyml.base import BaseEstimator, RegressorMixin
from nupyml.causal import DoubleML
from nupyml.ensemble import StackingClassifier, StackingRegressor
from nupyml.evolutionary import GAFeatureSelector, GASearchCV
from nupyml.feature_selection import RFECV, SequentialFeatureSelector
from nupyml.inference import JackknifePlus
from nupyml.linear_model import Ridge
from nupyml.neighbors import KNeighborsClassifier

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
    "bohb": lambda cv: ms.BOHBSearchCV(Ridge(), GRID, min_resource=20, cv=cv,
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
    tried = [results["params"][i]["alpha"] for i in full]
    assert model.best_params_["alpha"] == max(tried, key=lambda a: sk_scores(a).mean())
    assert model.best_score_ == pytest.approx(sk_scores(model.best_params_["alpha"]).mean())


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


# -- callers that score many times with one cv ---------------------------------

Y_EXACT = X @ [1.0, -2.0, 0.0, 3.0]
SELECTORS = {
    "rfecv": lambda cv: RFECV(Ridge(alpha=1e-6), cv=cv),
    "sequential": lambda cv: SequentialFeatureSelector(Ridge(alpha=1e-6), n_features_to_select=3,
                                                       cv=cv),
    "genetic": lambda cv: GAFeatureSelector(Ridge(alpha=1e-6), cv=cv, population_size=8,
                                            n_generations=6, random_state=0),
}


@pytest.mark.parametrize("form", CV_FORMS)
@pytest.mark.parametrize("name", SELECTORS)
def test_feature_selectors_take_pairs_as_cv(name, form):
    model = SELECTORS[name](CV_FORMS[form]()).fit(X, Y_EXACT)
    np.testing.assert_array_equal(model.support_, [True, True, False, True])


def test_scikit_learn_selects_the_same_features():
    for theirs in (sk_features.RFECV(sk_linear.Ridge(alpha=1e-6), cv=pairs()),
                   sk_features.SequentialFeatureSelector(
                       sk_linear.Ridge(alpha=1e-6), n_features_to_select=3, cv=pairs())):
        np.testing.assert_array_equal(theirs.fit(X, Y_EXACT).support_, [True, True, False, True])


@pytest.mark.parametrize("form", CV_FORMS)
def test_jackknife_plus_takes_pairs_as_cv(form):
    model = JackknifePlus(Ridge(), cv=CV_FORMS[form]()).fit(X, Y)
    residuals = [np.abs(Y[test] - sk_linear.Ridge().fit(X[train], Y[train]).predict(X[test]))
                 for train, test in pairs()]
    np.testing.assert_allclose(model.residuals_, np.concatenate(residuals))


@pytest.mark.parametrize("form", CV_FORMS)
def test_double_ml_takes_pairs_as_cv(form):
    T = X[:, 0] + np.random.RandomState(2).randn(60)
    model = DoubleML(Ridge(), Ridge(), cv=CV_FORMS[form]()).fit(X, T, Y)
    residual_t = T - sk.cross_val_predict(sk_linear.Ridge(), X, T, cv=pairs())
    residual_y = Y - sk.cross_val_predict(sk_linear.Ridge(), X, Y, cv=pairs())
    assert model.effect_ == pytest.approx(residual_t @ residual_y / (residual_t @ residual_t))


@pytest.mark.parametrize("make", [
    lambda cv: StackingRegressor([("r", Ridge())], cv=cv),
    lambda cv: StackingClassifier([("k", KNeighborsClassifier())], cv=cv),
    lambda cv: JackknifePlus(Ridge(), cv=cv),
    lambda cv: DoubleML(Ridge(), Ridge(), cv=cv),
], ids=["stacking-regressor", "stacking-classifier", "jackknife", "double-ml"])
@pytest.mark.parametrize("cv", [lambda: pairs()[:2], lambda: ms.ShuffleSplit(n_splits=1)],
                         ids=["pairs", "shuffle-split"])
def test_out_of_fold_estimators_refuse_folds_that_are_not_a_partition(make, cv):
    y = np.arange(60) % 2
    model = make(cv())
    args = (X, Y, Y) if isinstance(model, DoubleML) else (X, y)
    with pytest.raises(ValueError, match="partition"):
        model.fit(*args)


# -- rounds on a sample of the rows ----------------------------------------------

def holdout(size):
    return [(np.arange(60 - size), np.arange(60 - size, 60))]


HOLDOUTS = {"3 rows": holdout(3), "6 rows": holdout(6), "3 folds": pairs()}
HALVING = dict(min_resources=20, factor=3, scoring="neg_mean_squared_error")


# the last round of the schedule has all 60 rows from 20, and a sample of 30 from 10
SCHEDULES = [("3 rows", 20), ("6 rows", 20), ("6 rows", 10), ("3 folds", 10)]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("name,min_resources", SCHEDULES)
def test_halving_samples_the_folds_as_scikit_learn_does(name, min_resources, seed):
    cv = HOLDOUTS[name]
    params = {**HALVING, "min_resources": min_resources}
    ours = ms.HalvingGridSearchCV(Ridge(), GRID, cv=cv, random_state=seed, **params).fit(X, Y)
    theirs = sk.HalvingGridSearchCV(sk_linear.Ridge(), GRID, cv=cv, random_state=seed,
                                    **params).fit(X, Y)
    # the cv_results_ of scikit-learn can hold the last round only
    rows = len(theirs.cv_results_["params"])
    assert ours.cv_results_["params"][-rows:] == theirs.cv_results_["params"]
    for key in ("n_resources", "mean_test_score", "std_test_score"):
        np.testing.assert_allclose(ours.cv_results_[key][-rows:], theirs.cv_results_[key])
    assert ours.best_params_ == theirs.best_params_
    assert ours.best_score_ == pytest.approx(theirs.best_score_)


def test_a_full_round_uses_the_folds_of_the_splitter():
    ours = ms.HalvingGridSearchCV(Ridge(), GRID, cv=ms.KFold(3), random_state=0, **HALVING).fit(X, Y)
    theirs = sk.HalvingGridSearchCV(sk_linear.Ridge(), GRID, cv=sk.KFold(3), random_state=0,
                                    **HALVING).fit(X, Y)
    assert ours.best_score_ == pytest.approx(theirs.best_score_)


@pytest.mark.parametrize("cls", [ms.HyperbandSearchCV, ms.BOHBSearchCV])
def test_brackets_take_a_small_holdout_for_each_seed(cls):
    for seed in range(20):
        model = cls(Ridge(), GRID, min_resource=20, cv=holdout(3), random_state=seed,
                    scoring="neg_mean_squared_error").fit(X, Y)
        assert np.isfinite(model.cv_results_["mean_test_score"]).all()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="nupyml#200")
@pytest.mark.parametrize("cls", [ms.HyperbandSearchCV, ms.BOHBSearchCV])
def test_search_starts_at_the_smallest_resource(cls):
    rng = np.random.default_rng(0)
    X_big = rng.normal(size=(2430, 2))
    # 2430 rows / 10 rows = 3 ** 5: the first bracket starts at 10 rows
    model = cls(Ridge(), {"alpha": [0.1, 1.0]}, min_resource=10, eta=3,
                cv=2, random_state=0).fit(X_big, X_big[:, 0])
    assert min(model.cv_results_["n_resources"]) == 10


@pytest.mark.parametrize("cls", [ms.HalvingGridSearchCV, ms.HyperbandSearchCV, ms.BOHBSearchCV])
def test_a_round_without_a_row_says_so(cls):
    floor = "min_resources" if cls is ms.HalvingGridSearchCV else "min_resource"
    with pytest.raises(ValueError, match="no row"):
        cls(Ridge(), GRID, cv=holdout(1), **{floor: 20}).fit(X, Y)


class Recorder(BaseEstimator, RegressorMixin):
    """Keeps the training rows and the predicted rows of each fold."""

    seen = []

    def __init__(self, a=1):
        self.a = a

    def fit(self, X, y):
        self.rows_ = set(X[:, 0])
        return self

    def predict(self, X):
        self.seen.append((self.rows_, set(X[:, 0])))
        return X[:, 0]


ROWS = np.arange(60.0)[:, None]


@pytest.mark.parametrize("cv", [[(np.arange(40), np.arange(40, 60))],
                                ms.PredefinedSplit(np.r_[np.full(40, -1), np.zeros(20)])],
                         ids=["pairs", "predefined"])
def test_a_sampled_round_takes_a_third_of_each_part(cv):
    Recorder.seen.clear()
    ms.HalvingGridSearchCV(Recorder(), {"a": [1, 2, 3]}, cv=cv, min_resources=20,
                           random_state=0).fit(ROWS, ROWS[:, 0])
    train, test = Recorder.seen[0]
    assert (len(train), len(test)) == (13, 6)
    assert max(train) < 40 <= min(test)


def test_a_splitter_still_samples_rows_and_splits_them():
    """A test fold of one row would give no row as a third of a fold."""
    model = ms.HalvingGridSearchCV(Ridge(), GRID, cv=ms.LeaveOneOut(), random_state=0,
                                   **HALVING).fit(X, Y)
    assert model.cv_results_["n_resources"][0] == 20


def test_boolean_masks_give_the_folds_of_their_indices():
    masks = [(np.isin(np.arange(60), train), np.isin(np.arange(60), test))
             for train, test in pairs()]
    tables = [ms.HalvingGridSearchCV(Ridge(), GRID, cv=cv, random_state=0, **HALVING).fit(X, Y)
              .cv_results_["mean_test_score"] for cv in (masks, pairs())]
    np.testing.assert_allclose(*tables)
    np.testing.assert_allclose(ms.cross_val_score(Ridge(), X, Y, cv=masks), sk_scores(1.0))


@pytest.mark.parametrize("cls", [ms.HyperbandSearchCV, ms.BOHBSearchCV])
def test_the_best_score_is_a_score_on_the_full_budget(cls):
    rng = np.random.RandomState(0)
    X_big = rng.randn(200, 4)
    y = X_big @ [1.0, -2.0, 0.0, 3.0] + 3 * rng.randn(200)
    for seed in range(6):
        model = cls(Ridge(), GRID, min_resource=20, cv=ms.KFold(3), random_state=seed).fit(X_big, y)
        results = model.cv_results_
        full = np.asarray(results["n_resources"]) == 200
        # eta=3 gives brackets of 9, 5 and 3 candidates, and each ends on all 200 rows
        assert list(results["n_resources"]) == [22] * 9 + [66] * 3 + [200] + [66] * 5 + [200] * 4
        assert model.best_score_ == results["mean_test_score"][full].max()
        theirs = sk.cross_val_score(sk_linear.Ridge(**model.best_params_), X_big, y, cv=3)
        assert model.best_score_ == pytest.approx(theirs.mean())


@pytest.mark.parametrize("cls", [ms.HyperbandSearchCV, ms.BOHBSearchCV])
def test_a_small_eta_stays_inside_the_budget(cls):
    model = cls(Ridge(), GRID, eta=1.4, min_resource=30, cv=3, random_state=0).fit(X[:40], Y[:40])
    assert set(model.cv_results_["n_resources"]) == {30, 40}


# -- folds, stratification and sizes ---------------------------------------------

@pytest.mark.parametrize("tests", [[range(30), range(29, 59)], [range(30), range(29, 60)]],
                         ids=["a row twice and a row missing", "a row twice"])
def test_folds_with_an_overlap_are_not_a_partition(tests):
    cv = [(np.setdiff1d(np.arange(60), test), np.array(test)) for test in tests]
    with pytest.raises(ValueError, match="partition"):
        ms.cross_val_predict(Ridge(), X, Y, cv=cv)


def test_a_search_stratifies_the_folds_of_an_integer_cv():
    y = np.repeat([0, 1, 2], 20)
    # the stratified folds of nupyml deal the rows of each class to the folds in turn
    folds = sk.PredefinedSplit(np.arange(60) % 20 % 3)
    grid = {"n_neighbors": [3, 7]}
    ours = ms.GridSearchCV(KNeighborsClassifier(), grid, cv=3).fit(X, y)
    theirs = sk.GridSearchCV(sk_neighbors.KNeighborsClassifier(), grid, cv=folds).fit(X, y)
    np.testing.assert_allclose(ours.cv_results_["mean_test_score"],
                               theirs.cv_results_["mean_test_score"])


@pytest.mark.parametrize("sizes", [None, np.float32([0.5, 1.0]), [0.001, 0.0011, 0.999],
                                   [66, 3, 3]], ids=["default", "float32", "ends", "counts"])
def test_learning_curve_sizes_match_scikit_learn(sizes):
    rng = np.random.RandomState(0)
    X_big = rng.randn(100, 4)
    y = X_big @ [1.0, -2.0, 0.0, 3.0] + rng.randn(100)
    # a mean squared error, because the R^2 of one row is not defined
    kwargs = {"scoring": "neg_mean_squared_error"}
    if sizes is not None:
        kwargs["train_sizes"] = sizes
    got = ms.learning_curve(Ridge(), X_big, y, cv=ms.KFold(3), **kwargs)
    expected = sk.learning_curve(sk_linear.Ridge(), X_big, y, cv=sk.KFold(3), **kwargs)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("sizes", [[0.0, 0.5], [0.5, 1.5], [0, 3], [3, 41]])
def test_learning_curve_refuses_a_size_outside_the_fold(sizes):
    with pytest.raises(ValueError):
        sk.learning_curve(sk_linear.Ridge(), X, Y, train_sizes=sizes, cv=sk.KFold(3))
    with pytest.raises(ValueError, match="train_sizes"):
        ms.learning_curve(Ridge(), X, Y, train_sizes=sizes, cv=ms.KFold(3))


class ByType(BaseEstimator, RegressorMixin):
    """Predict ``x`` if ``a`` is an int and ``3 x`` if it is not."""

    def __init__(self, a=1):
        self.a = a

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return X[:, 0] * (1 if type(self.a) is int else 3)


@pytest.mark.parametrize("other", [1.0, True])
def test_genetic_search_scores_equal_values_of_two_types(other):
    search = GASearchCV(ByType(), {"a": [1, other]}, cv=ms.KFold(3), population_size=8,
                        n_generations=3, random_state=0).fit(X, X[:, 0])
    assert search.n_evaluations_ == 2
    assert type(search.best_params_["a"]) is int
    assert search.best_score_ == pytest.approx(1.0)


class Weighted(BaseEstimator, RegressorMixin):
    def __init__(self, w=(1.0,)):
        self.w = w

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return X[:, 0] * self.w[0]


def test_genetic_search_takes_lists_as_choices():
    search = GASearchCV(Weighted(), {"w": [[1.0], [2.0]]}, cv=ms.KFold(3), population_size=8,
                        n_generations=3, random_state=0).fit(X, 2 * X[:, 0])
    assert search.best_params_ == {"w": [2.0]}
    assert search.n_evaluations_ == 2


class Counted(ByType):
    fits = 0

    def fit(self, X, y):
        Counted.fits += 1
        return super().fit(X, y)


def test_genetic_search_fits_each_candidate_once():
    Counted.fits = 0
    GASearchCV(Counted(), {"a": [1, 2]}, cv=ms.KFold(3), population_size=8, n_generations=3,
               refit=False, random_state=0).fit(X, X[:, 0])
    assert Counted.fits == 2 * 3
