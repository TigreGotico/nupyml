"""Roadmap item 1.3: one registry, one search framework, tags in ``base``.

Expected values come from sources outside the registry: the PEP 8 rule for a
public name (``benchmarks/registry_count.py``), and the tags and search scores
of scikit-learn.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import sklearn.decomposition
import sklearn.linear_model
import sklearn.model_selection
import sklearn.naive_bayes
import sklearn.utils

import nupyml.decomposition
import nupyml.linear_model
import nupyml.naive_bayes
from nupyml.model_selection import GridSearchCV
from nupyml.model_selection._search import _BaseSearchCV
from nupyml.registry import all_estimators

ROOT = Path(__file__).parents[1]


def _count_script():
    path = ROOT / "benchmarks" / "registry_count.py"
    spec = importlib.util.spec_from_file_location("registry_count", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_count_equals_public_class_count(capsys):
    result = _count_script().compare()
    with capsys.disabled():
        print(f"\nregistry count {result['registry_count']}, "
              f"public class count {result['public_class_count']}")
    assert result["public_not_in_registry"] == []
    assert result["registry_not_public"] == []
    assert result["registry_count"] == result["public_class_count"]


def test_committed_count_matches_the_code():
    committed = json.loads((ROOT / "benchmarks" / "results" / "registry_count.json").read_text())
    assert committed == _count_script().compare()


TAG_CASES = [
    (nupyml.decomposition.NMF(), sklearn.decomposition.NMF()),
    (nupyml.naive_bayes.MultinomialNB(), sklearn.naive_bayes.MultinomialNB()),
    (nupyml.naive_bayes.ComplementNB(), sklearn.naive_bayes.ComplementNB()),
    (nupyml.linear_model.PoissonRegressor(), sklearn.linear_model.PoissonRegressor()),
    (nupyml.linear_model.GammaRegressor(), sklearn.linear_model.GammaRegressor()),
    (nupyml.linear_model.LinearRegression(), sklearn.linear_model.LinearRegression()),
    *[(nupyml.linear_model.TweedieRegressor(power=p), sklearn.linear_model.TweedieRegressor(power=p))
      for p in (0.0, 1.0, 1.5, 3.0)],
]


@pytest.mark.parametrize("ours,theirs", TAG_CASES, ids=lambda e: repr(e))
def test_base_get_tags_agrees_with_scikit_learn(ours, theirs):
    from nupyml.base import get_tags

    tags = get_tags(ours)
    expected = sklearn.utils.get_tags(theirs)
    assert tags["requires_positive_X"] == expected.input_tags.positive_only
    assert tags["requires_positive_y"] == expected.target_tags.positive_only


def test_estimator_checks_keeps_no_tag_code():
    import nupyml.utils.estimator_checks as checks

    assert not hasattr(checks, "_tags")


def test_every_search_estimator_uses_one_search_base():
    searches = {n: c for n, c in all_estimators() if n.endswith("SearchCV")}
    assert set(searches) == {
        "evolutionary.GASearchCV", "model_selection.BOHBSearchCV",
        "model_selection.GridSearchCV", "model_selection.HalvingGridSearchCV",
        "model_selection.HyperbandSearchCV", "model_selection.RandomizedSearchCV",
        "model_selection.TPESearchCV"}
    assert [n for n, c in searches.items() if not issubclass(c, _BaseSearchCV)] == []


def test_ga_search_has_the_shared_search_results():
    from nupyml.evolutionary import GASearchCV
    from nupyml.datasets import make_blobs

    X, y = make_blobs(n_samples=60, centers=3, random_state=0)
    search = GASearchCV(nupyml.linear_model.LogisticRegression(), {"C": (0.01, 1.0)},
                        population_size=4, n_generations=2, random_state=0).fit(X, y)
    assert len(search.cv_results_["mean_test_score"]) == search.n_evaluations_
    assert search.best_score_ == np.nanmax(search.cv_results_["mean_test_score"])
    np.testing.assert_array_equal(search.predict_proba(X),
                                  search.best_estimator_.predict_proba(X))


def test_grid_search_scores_equal_scikit_learn():
    X = np.random.default_rng(0).normal(size=(60, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.1 * np.random.default_rng(1).normal(size=60)
    grid = {"alpha": [0.01, 1.0, 100.0]}
    ours = GridSearchCV(nupyml.linear_model.Ridge(), grid, cv=3).fit(X, y)
    theirs = sklearn.model_selection.GridSearchCV(sklearn.linear_model.Ridge(), grid, cv=3).fit(X, y)
    np.testing.assert_allclose(ours.cv_results_["mean_test_score"],
                               theirs.cv_results_["mean_test_score"], rtol=1e-9)
    assert ours.best_params_ == theirs.best_params_

def test_ga_search_positional_arguments_keep_their_order():
    from nupyml.evolutionary import GASearchCV

    search = GASearchCV(nupyml.linear_model.Ridge(), {"alpha": (0.01, 1.0)},
                        3, None, 4, 2, 0)
    assert (search.population_size, search.n_generations,
            search.random_state, search.refit) == (4, 2, 0, True)


def _regression_data():
    X = np.random.default_rng(0).normal(size=(60, 4))
    return X, X @ np.array([1.0, -2.0, 0.5, 0.0])


def _ga(estimator, space=None, **kwargs):
    from nupyml.evolutionary import GASearchCV

    kwargs = {"population_size": 4, "n_generations": 2, "random_state": 0, **kwargs}
    return GASearchCV(estimator, space or {"alpha": (0.1, 1.0)}, **kwargs)


class _FailingRidge(nupyml.linear_model.Ridge):
    def fit(self, X, y):
        raise ValueError("the fit of this candidate failed")


def test_ga_search_without_refit_rejects_an_unknown_parameter():
    X, y = _regression_data()
    with pytest.raises(ValueError, match="Invalid parameter 'alhpa'"):
        _ga(nupyml.linear_model.Ridge(), {"alhpa": (0.1, 1.0)}, refit=False).fit(X, y)


def test_ga_search_raises_when_every_candidate_fails():
    X, y = _regression_data()
    with pytest.raises(ValueError, match="the fit of this candidate failed"):
        _ga(_FailingRidge(), refit=False).fit(X, y)


def test_ga_search_raises_when_every_score_is_nan():
    X, y = _regression_data()
    with pytest.raises(ValueError, match="every candidate"):
        _ga(nupyml.linear_model.Ridge(), scoring=lambda est, X, y: np.nan,
            refit=False).fit(X, y)


def test_ga_search_rejects_a_misspelled_scoring():
    X, y = _regression_data()
    with pytest.raises(ValueError, match="^Unknown scoring 'r3'"):
        _ga(nupyml.linear_model.Ridge(), scoring="r3", refit=False).fit(X, y)


@pytest.mark.parametrize("name", [
    "GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
    "HyperbandSearchCV", "TPESearchCV", "BOHBSearchCV", "GASearchCV"])
def test_search_without_refit_names_refit_as_the_reason(name):
    from nupyml.datasets import make_blobs

    X, y = make_blobs(n_samples=60, centers=2, random_state=0)
    estimator = nupyml.linear_model.LogisticRegression()
    grid = {"C": [0.1, 1.0]}
    if name == "GASearchCV":
        search = _ga(estimator, grid, refit=False)
    else:
        kwargs = {"n_iter": 3} if name in ("RandomizedSearchCV", "TPESearchCV") else {}
        search = dict(all_estimators())[f"model_selection.{name}"](
            estimator, grid, refit=False, **kwargs)
    search.fit(X, y)
    for call in (lambda: search.predict(X), lambda: search.predict_proba(X),
                 lambda: search.score(X, y)):
        with pytest.raises(RuntimeError, match="refit=False"):
            call()


class _PartlyFailingRidge(nupyml.linear_model.Ridge):
    def fit(self, X, y):
        if self.alpha > 0.5:
            raise ValueError("boom")
        return super().fit(X, y)


@pytest.mark.parametrize("refit", [True, False])
def test_ga_search_never_selects_a_failed_candidate(refit):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 4)), 3e5 * rng.normal(size=60)
    search = _ga(_PartlyFailingRidge(), scoring="neg_mean_squared_error", refit=refit,
                 population_size=6, n_generations=3).fit(X, y)
    assert np.isnan(search.cv_results_["mean_test_score"]).any()
    assert search.best_params_["alpha"] <= 0.5
    assert search.best_score_ == np.nanmax(search.cv_results_["mean_test_score"])


SEARCHES = ["GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
            "HyperbandSearchCV", "TPESearchCV", "BOHBSearchCV", "GASearchCV"]


def _search(name, **kwargs):
    """A search of ``name`` over two values of ``C``, on two blobs."""
    from nupyml.datasets import make_blobs

    X, y = make_blobs(n_samples=300, centers=2, random_state=0)
    estimator = nupyml.linear_model.LogisticRegression()
    grid = {"C": [0.1, 1.0]}
    if name == "GASearchCV":
        return _ga(estimator, grid, **kwargs), X, y
    if name in ("RandomizedSearchCV", "TPESearchCV"):
        kwargs["n_iter"] = 10
    if name not in ("GridSearchCV", "HalvingGridSearchCV"):
        kwargs["random_state"] = 0
    return dict(all_estimators())[f"model_selection.{name}"](estimator, grid, **kwargs), X, y


@pytest.mark.parametrize("refit", [True, False])
@pytest.mark.parametrize("name", SEARCHES)
def test_search_raises_when_no_candidate_has_a_score(name, refit):
    search, X, y = _search(name, scoring=lambda est, X, y: np.nan, refit=refit)
    with pytest.raises(ValueError, match="every candidate failed"):
        search.fit(X, y)


@pytest.mark.parametrize("name", SEARCHES)
def test_search_never_selects_a_nan_score(name):
    search, X, y = _search(name, scoring=lambda est, X, y: np.nan if est.C < 0.5 else 0.25,
                           refit=False)
    search.fit(X, y)
    assert search.best_params_ == {"C": 1.0}
    assert search.best_score_ == 0.25


@pytest.mark.parametrize("name", SEARCHES)
def test_search_selects_a_candidate_when_each_score_is_minus_infinity(name):
    search, X, y = _search(name, scoring=lambda est, X, y: -np.inf, refit=False)
    search.fit(X, y)
    assert search.best_params_["C"] in (0.1, 1.0)
    assert search.best_score_ == -np.inf


def test_ga_search_with_only_minus_infinity_scores_skips_failed_candidates():
    X, y = _regression_data()
    search = _ga(_PartlyFailingRidge(), scoring=lambda est, X, y: -np.inf, refit=False,
                 population_size=6, n_generations=3).fit(X, y)
    assert np.isnan(search.cv_results_["mean_test_score"]).any()
    assert search.best_params_["alpha"] <= 0.5


@pytest.mark.xfail(strict=True, reason="gatekeeper review of #55, F1")
def test_ga_search_saved_without_refit_still_works():
    from nupyml.base import clone

    X, y = _regression_data()
    search = _ga(nupyml.linear_model.Ridge()).fit(X, y)
    expected = search.predict(X)
    del search.__dict__["refit"]        # the state of a search saved before it had refit
    np.testing.assert_array_equal(search.predict(X), expected)
    assert search.get_params()["refit"] is True
    assert clone(search).refit is True
    assert "GASearchCV" in repr(search)
    np.testing.assert_array_equal(search.fit(X, y).predict(X), expected)


@pytest.mark.parametrize("name", SEARCHES)
def test_search_refits_with_the_best_parameters(name):
    kwargs = {"population_size": 10} if name == "GASearchCV" else {}
    search, X, y = _search(name, scoring=lambda est, X, y: -est.C, **kwargs)
    search.fit(X, y)
    assert search.best_params_ == {"C": 0.1}     # the default of C is 1.0
    assert search.best_estimator_.C == 0.1


class _NonDeterministic(nupyml.base.BaseEstimator, nupyml.base.RegressorMixin):
    """Predicts a different value after each fit, whatever the seed."""

    _estimator_tags = {"non_deterministic": True}
    fits = 0

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        type(self).fits += 1
        self.value_ = float(type(self).fits)
        return self

    def predict(self, X):
        nupyml.base.check_is_fitted(self, "value_")
        return np.full(len(X), self.value_)


@pytest.mark.xfail(strict=True, reason="gatekeeper review of #55, F3")
def test_check_estimator_accepts_different_results_with_the_non_deterministic_tag():
    from nupyml.utils.estimator_checks import check_estimator

    check_estimator(_NonDeterministic())


@pytest.mark.xfail(strict=True, reason="gatekeeper review of #55, notes")
def test_library_map_alt_text_names_every_area_in_a_tie():
    path = ROOT / "docs" / "img" / "plot_library_map.py"
    spec = importlib.util.spec_from_file_location("plot_library_map", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    areas = [{"area": a, "classes": n} for a, n in (("Trees", 9), ("Export", 3), ("Vision", 3))]
    text = module.alt({"areas": areas, "classes": 15, "subpackages": 3})
    assert "Trees has the most at 9, and Export and Vision have the fewest at 3." in text
