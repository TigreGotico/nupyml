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
from nupyml import decomposition, ensemble, naive_bayes, svm, tree
from nupyml.active import entropy_sampling, margin_sampling, uncertainty_sampling
from nupyml.base import BaseEstimator, ClassifierMixin, clone
from nupyml.calibration import CalibratedClassifierCV
from nupyml.explain.attribution import permutation_importance
from nupyml.explain.effects import h_statistic
from nupyml.multiclass import (OneVsOneClassifier, OneVsRestClassifier,
                               OutputCodeClassifier)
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


def test_a_fitted_search_has_the_methods_of_its_best_model():
    search = ms.GridSearchCV(svm.SVC(), {"probability": [True]}, cv=3)
    assert not hasattr(search, "predict_proba")
    assert hasattr(search.fit(X, Y), "predict_proba")


def test_a_pipeline_transforms_only_if_every_step_does():
    assert not hasattr(make_pipeline(lm.Ridge(), StandardScaler()), "transform")


@pytest.mark.parametrize("make", [svm.SVC, svm.NuSVC])
def test_an_svc_without_probability_has_no_probability_methods(make):
    for m in ("predict_proba", "predict_log_proba"):
        assert not hasattr(make().fit(X, Y), m)
        assert hasattr(make(probability=True), m)
    with pytest.raises(AttributeError, match="probability=True"):
        make().predict_proba


class OnlyProba(BaseEstimator, ClassifierMixin):
    """What a search of a logistic regression was before it had
    ``decision_function``: ``predict`` and ``predict_proba``."""

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y):
        self.model_ = clone(self.model or lm.LogisticRegression()).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def as_search(member):
    search = ms.GridSearchCV(lm.LogisticRegression(), {}, cv=3)
    search.best_estimator_ = member.model_
    return search


WRAPPERS = [lambda m: CalibratedClassifierCV(m, cv=3),
            lambda m: OutputCodeClassifier(m, random_state=0),
            OneVsOneClassifier, OneVsRestClassifier]
WRAPPER_NAMES = ["calibration", "output-code", "one-vs-one", "one-vs-rest"]


@pytest.mark.parametrize("wrap", WRAPPERS, ids=WRAPPER_NAMES)
def test_a_saved_wrapper_reads_the_probabilities_of_a_search(wrap):
    """A saved model has no ``_decision_first``. It was fitted when a search had
    no ``decision_function``."""
    y = Y if "Calibrated" not in repr(wrap(None)) else (Y > 0).astype(int)
    search = ms.GridSearchCV(lm.LogisticRegression(), {}, cv=3)
    saved, ref = wrap(search), wrap(OnlyProba()).fit(X, y)
    saved.__dict__.update({k: v for k, v in vars(ref).items() if k != "estimator"})
    if hasattr(ref, "calibrated_classifiers_"):
        saved.calibrated_classifiers_ = [(as_search(e), c)
                                         for e, c in ref.calibrated_classifiers_]
    elif isinstance(ref.estimators_, dict):
        saved.estimators_ = {k: as_search(e) for k, e in ref.estimators_.items()}
    else:
        saved.estimators_ = [as_search(e) for e in ref.estimators_]
    del saved._decision_first
    np.testing.assert_array_equal(saved.predict(X), ref.predict(X))
    if hasattr(ref, "predict_proba"):
        np.testing.assert_array_equal(saved.predict_proba(X), ref.predict_proba(X))


@pytest.mark.parametrize("wrap", WRAPPERS, ids=WRAPPER_NAMES)
@pytest.mark.parametrize("make", [lm.LogisticRegression, lambda: svm.SVC(probability=True),
                                  ensemble.GradientBoostingClassifier])
def test_a_wrapper_around_a_search_equals_one_around_its_estimator(wrap, make):
    y = (Y > 0).astype(int)
    ours = wrap(ms.GridSearchCV(make(), {}, cv=3)).fit(X, y)
    ref = wrap(make()).fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))


def test_output_codes_read_what_their_code_book_expects():
    search = ms.GridSearchCV(svm.SVC(), {"probability": [True]}, cv=3)
    ours = OutputCodeClassifier(search, random_state=0, code_size=3).fit(X, Y)
    ref = OutputCodeClassifier(svm.SVC(probability=True), random_state=0, code_size=3).fit(X, Y)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))


@pytest.mark.parametrize("name", ["roc_auc", "average_precision"])
def test_ranking_scores_of_a_search_with_two_decision_columns(name):
    y = (X[:, 1] > 0).astype(int)
    search = ms.GridSearchCV(ensemble.GradientBoostingClassifier(n_estimators=3), {}, cv=3)
    ref = OnlyProba(ensemble.GradientBoostingClassifier(n_estimators=3))
    np.testing.assert_allclose(ms.cross_val_score(search, X, y, cv=ms.KFold(3), scoring=name),
                               ms.cross_val_score(ref, X, y, cv=ms.KFold(3), scoring=name))


@pytest.mark.parametrize("make", [svm.SVC, svm.LinearSVC])
def test_permutation_importance_scores_a_search_of_labels_with_accuracy(make):
    names = np.array(["a", "b", "c"])[Y]       # R2 of strings fails
    search = ms.GridSearchCV(make(), {}, cv=3).fit(X, names)
    plain = make().fit(X, names)
    np.testing.assert_array_equal(
        permutation_importance(search, X, names, random_state=0)["importances"],
        permutation_importance(plain, X, names, random_state=0)["importances"])


@pytest.mark.parametrize("make", [lambda: svm.SVC(kernel="linear"), svm.LinearSVC])
def test_a_margin_gives_uncertainty_and_effects(make):
    y = (X[:, 0] > 4).astype(int)
    model = make().fit(X, y)
    near = np.argsort(np.abs(model.decision_function(X)))[:5]
    for query in (uncertainty_sampling, margin_sampling, entropy_sampling):
        assert set(query(model, X, 5)) == set(near)
    assert h_statistic(model, X, 0, 1) < 1e-10      # a linear score has no interaction


def test_calibration_takes_a_search_of_an_svc_without_probability():
    y = (Y > 0).astype(int)
    model = CalibratedClassifierCV(ms.GridSearchCV(svm.SVC(), {}, cv=3), cv=3).fit(X, y)
    ref = CalibratedClassifierCV(svm.SVC(), cv=3).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X))


def test_a_pipeline_scores_only_if_its_final_step_does():
    assert not hasattr(make_pipeline(StandardScaler(), "passthrough"), "score")


def test_a_delegated_method_is_a_function_on_the_class():
    assert Pipeline.predict.__name__ == "predict"
