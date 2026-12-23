"""A pipeline and a search have a method only when their estimator has it, as
in scikit-learn."""
import numpy as np
import pytest
from sklearn import decomposition as sk_decomposition
from sklearn import linear_model as sk_linear
from sklearn import model_selection as sk_ms
from sklearn import pipeline as sk_pipeline
from sklearn import preprocessing as sk_preprocessing
from sklearn import svm as sk_svm
from sklearn import tree as sk_tree

import nupyml.linear_model as lm
import nupyml.model_selection as ms
from nupyml import decomposition, naive_bayes, svm, tree
from nupyml.explain.attribution import permutation_importance
from nupyml.multiclass import OutputCodeClassifier
from nupyml.pipeline import Pipeline, make_pipeline
from nupyml.preprocessing import StandardScaler

X = np.random.default_rng(1).standard_normal((60, 3))
Y = np.arange(60) % 3
X[:, 0] += 4 * Y

METHODS = ("predict", "predict_proba", "decision_function", "transform", "fit_transform")
SEARCHED = ("predict", "predict_proba", "predict_log_proba", "decision_function",
            "score_samples", "transform", "inverse_transform")

PAIRS = {
    "logistic": (lm.LogisticRegression, sk_linear.LogisticRegression),
    "ridge": (lm.Ridge, sk_linear.Ridge),
    "tree": (tree.DecisionTreeClassifier, sk_tree.DecisionTreeClassifier),
    "svc": (svm.SVC, sk_svm.SVC),
    "svc-proba": (lambda: svm.SVC(probability=True), lambda: sk_svm.SVC(probability=True)),
    "nusvc": (svm.NuSVC, sk_svm.NuSVC),
    "pca": (decomposition.PCA, sk_decomposition.PCA),
    "scaler": (StandardScaler, sk_preprocessing.StandardScaler),
    "passthrough": (lambda: "passthrough",) * 2,
}


@pytest.mark.parametrize("name", PAIRS)
def test_a_pipeline_has_the_methods_of_scikit_learn(name):
    mine, theirs = PAIRS[name]
    ours = make_pipeline(StandardScaler(), mine())
    ref = sk_pipeline.make_pipeline(sk_preprocessing.StandardScaler(), theirs())
    assert [hasattr(ours, m) for m in METHODS] == [hasattr(ref, m) for m in METHODS]


@pytest.mark.parametrize("name", ["logistic", "ridge", "tree", "svc"])
def test_a_search_has_the_methods_of_scikit_learn(name):
    mine, theirs = PAIRS[name]
    ours = ms.GridSearchCV(mine(), {}, cv=3)
    ref = sk_ms.GridSearchCV(theirs(), {}, cv=3)
    plain, sk_plain = mine().fit(X, Y), theirs().fit(X, Y)
    # nupyml lacks some methods of scikit-learn, predict_log_proba of a tree for one
    both = [m for m in SEARCHED if hasattr(plain, m) == hasattr(sk_plain, m)]
    for _ in range(2):      # before and after fit
        for m in both:
            assert hasattr(ours, m) == hasattr(ref, m), m
        ours.fit(X, Y), ref.fit(X, Y)


def test_an_empty_pipeline_has_no_methods():
    assert not any(hasattr(Pipeline([]), m) for m in METHODS)


@pytest.mark.parametrize("make", [tree.DecisionTreeClassifier, naive_bayes.GaussianNB])
def test_output_codes_take_a_pipeline_without_a_decision_function(make):
    model = OutputCodeClassifier(make_pipeline(StandardScaler(), make()), random_state=0)
    plain = OutputCodeClassifier(make(), random_state=0)
    np.testing.assert_array_equal(model.fit(X, Y).predict(X), plain.fit(X, Y).predict(X))


def test_permutation_importance_scores_a_regression_pipeline_with_r2():
    y = 3 * X[:, 0] + X[:, 1]
    model = make_pipeline(StandardScaler(), lm.LinearRegression()).fit(X, y)
    found = permutation_importance(model, X, y, random_state=0)
    assert found["importances_mean"][0] > 1   # accuracy of real values gives 0


@pytest.mark.parametrize("name", ["logistic", "pca", "scaler"])
def test_a_search_gives_what_its_estimator_gives(name):
    mine, theirs = PAIRS[name]
    ours = ms.GridSearchCV(mine(), {}, cv=3, scoring=lambda est, X, y: 0.0)
    ref = sk_ms.GridSearchCV(theirs(), {}, cv=3, scoring=lambda est, X, y: 0.0)
    ours.fit(X, Y), ref.fit(X, Y)
    plain, sk_plain = mine().fit(X, Y), theirs().fit(X, Y)
    for m in SEARCHED:
        assert hasattr(ours, m) == hasattr(plain, m), m
        if hasattr(plain, m) == hasattr(sk_plain, m):
            assert hasattr(ours, m) == hasattr(ref, m), m
        if not hasattr(ours, m):
            continue
        given = ours.transform(X) if m == "inverse_transform" else X
        np.testing.assert_allclose(getattr(ours, m)(given),
                                   getattr(ours.best_estimator_, m)(given))


def test_a_search_without_refit_raises_from_each_method():
    search = ms.GridSearchCV(lm.LogisticRegression(), {}, cv=3, refit=False).fit(X, Y)
    for m in ("predict", "predict_proba", "decision_function"):
        with pytest.raises(RuntimeError, match="refit=False"):
            getattr(search, m)(X)


@pytest.mark.parametrize("make", [svm.SVC, svm.NuSVC])
def test_an_svc_without_probability_has_no_probability_methods(make):
    for m in ("predict_proba", "predict_log_proba"):
        assert not hasattr(make().fit(X, Y), m)
        assert hasattr(make(probability=True), m)
    with pytest.raises(AttributeError, match="probability=True"):
        make().predict_proba
