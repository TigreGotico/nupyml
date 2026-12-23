"""``classes_`` of a pipeline and of a search, as in scikit-learn."""
import numpy as np
import pytest
from sklearn import linear_model as sk_linear
from sklearn import model_selection as sk_ms
from sklearn import pipeline as sk_pipeline
from sklearn import preprocessing as sk_preprocessing

import nupyml.linear_model as lm
import nupyml.model_selection as ms
from nupyml import ensemble
from nupyml.pipeline import Pipeline, make_pipeline
from nupyml.preprocessing import StandardScaler

X = np.random.default_rng(1).standard_normal((36, 3))
Y = np.tile(["a", "b", "c"], 12)

MODELS = {
    "pipeline": lambda: make_pipeline(StandardScaler(), lm.LogisticRegression()),
    "grid": lambda: ms.GridSearchCV(lm.LogisticRegression(), {"C": [0.1, 1]}, cv=3),
    "randomized": lambda: ms.RandomizedSearchCV(lm.LogisticRegression(), {"C": [0.1, 1]},
                                                n_iter=2, cv=3),
    "halving": lambda: ms.HalvingGridSearchCV(lm.LogisticRegression(), {"C": [0.1, 1]}, cv=3),
}


@pytest.mark.parametrize("name", MODELS)
def test_classes_are_those_of_the_final_classifier(name):
    model = MODELS[name]()
    assert not hasattr(model, "classes_")
    np.testing.assert_array_equal(model.fit(X, Y).classes_, ["a", "b", "c"])


@pytest.mark.parametrize("model", [
    make_pipeline(StandardScaler(), lm.Ridge()),
    make_pipeline(StandardScaler(), "passthrough"),
    ms.GridSearchCV(lm.Ridge(), {"alpha": [1.0]}, cv=3),
    ms.GridSearchCV(lm.LogisticRegression(), {"C": [1.0]}, cv=3, refit=False),
], ids=["regressor", "passthrough", "regression-search", "no-refit"])
def test_there_are_no_classes_without_a_fitted_classifier(model):
    y = np.arange(36.0) if "Ridge" in repr(model) else Y
    assert not hasattr(model.fit(X, y), "classes_")


def test_neg_log_loss_of_a_pipeline_equals_scikit_learn():
    theirs = sk_pipeline.make_pipeline(sk_preprocessing.StandardScaler(),
                                       sk_linear.LogisticRegression(tol=1e-10, max_iter=1000))
    ours = make_pipeline(StandardScaler(), lm.LogisticRegression(tol=1e-10, max_iter=1000))
    np.testing.assert_allclose(
        ms.cross_val_score(ours, X, Y, cv=ms.KFold(3), scoring="neg_log_loss"),
        sk_ms.cross_val_score(theirs, X, Y, cv=sk_ms.KFold(3), scoring="neg_log_loss"), atol=1e-5)


class Keeps(lm.LogisticRegression):
    seen = None

    def fit(self, X, y):
        Keeps.seen = X
        return super().fit(X, y)


@pytest.mark.parametrize("name", ["pipeline", "grid"])
def test_stacking_keeps_the_columns_of_a_pipeline_that_lacks_a_class(name):
    lacks = np.repeat(np.arange(3), 12)     # fold k trains without the label k
    labels = np.array(["a", "b", "c"])

    class Folds:
        def split(self, X=None, y=None):
            return ((np.flatnonzero((lacks != k) & (Y != labels[k])),
                     np.flatnonzero(lacks == k)) for k in range(3))

    ensemble.StackingClassifier([("m", MODELS[name]())], final_estimator=Keeps(),
                                cv=Folds()).fit(X, Y)
    for k in range(3):
        np.testing.assert_array_equal(Keeps.seen[lacks == k, k], 0)


def test_stacking_takes_a_pipeline_around_a_one_class_two_column_model():
    y = np.repeat([0, 1], 12)

    class Halves:
        def split(self, X=None, y=None):
            first, second = np.arange(12), np.arange(12, 24)
            return [(first, second), (second, first)]

    member = make_pipeline(StandardScaler(),
                           ensemble.HistGradientBoostingClassifier(max_iter=3))
    ensemble.StackingClassifier([("m", member)], final_estimator=Keeps(),
                                cv=Halves()).fit(X[:24], y)
    np.testing.assert_array_equal(Keeps.seen, (y == 0)[:, None])


def test_a_search_without_refit_drops_the_model_of_an_older_fit():
    search = MODELS["grid"]().fit(X, Y)
    search.set_params(refit=False)
    assert not hasattr(search, "classes_")
    search.fit(X, np.tile(["n", "p"], 18))
    assert not hasattr(search, "classes_")
    assert not hasattr(search, "best_estimator_")


def test_an_empty_pipeline_has_no_classes():
    assert not hasattr(Pipeline([]), "classes_")
