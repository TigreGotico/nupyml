"""A pipeline and a search have a method only when their estimator has it, as
in scikit-learn."""
import pickle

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
from nupyml.persistence import load, save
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
    for m in ("predict_proba", "decision_function"):
        if hasattr(ref, m):
            np.testing.assert_array_equal(getattr(saved, m)(X), getattr(ref, m)(X))


# Saved and then read on dev 3dbf55d: the labels of all rows of X, and the scores of X[::5]
# of a wrapper around make_pipeline(StandardScaler(), GridSearchCV(LogisticRegression(), {}, cv=3))
FROM_DEV = {
    "calibration": (
        "011011011011011011011011011011011011111011011011011011011011",
        "predict_proba",
        [0.208974, 0.960937, 0.946589, 0.173345, 0.960879, 0.94322, 0.285829, 0.960817,
        0.948616, 0.102257, 0.961205, 0.945521]),
    "output-code": (
        "002002022022002022002012012012012022022012002012012012022012",
        None,
        None),
    "one-vs-one": (
        "012012011022012012012012012012012012012012012012012012012012",
        "decision_function",
        [[1.970446, 1.018775, 0.010779], [-0.219866, 1.004825, 2.215041], [-0.200756,
        1.047252, 2.153504], [1.976914, 1.013113, 0.009973], [-0.218832, 1.01215,
        2.206682], [-0.189152, 2.093489, 1.095663], [1.958101, 1.026946, 0.014952],
        [-0.219861, 1.009139, 2.210722], [-0.19999, 2.086861, 1.113129], [1.989417,
        1.004654, 0.005929], [-0.220876, 1.004722, 2.216154], [-0.1842, 2.092068,
        1.092132]]),
    "one-vs-rest": (
        "002012012022012012012012012012012022022012002012012012012012",
        "decision_function",
        [[0.766042, 0.312056, 0.007619], [0.002653, 0.308891, 0.907925], [0.037309,
        0.274717, 0.534031], [0.807241, 0.382003, 0.004767], [0.00289, 0.417548,
        0.822879], [0.047795, 0.471866, 0.196653], [0.692726, 0.334463, 0.010844],
        [0.002989, 0.425149, 0.847559], [0.032595, 0.542203, 0.245066], [0.903861,
        0.429686, 0.001809], [0.002127, 0.374483, 0.905742], [0.039712, 0.366462,
        0.238463]]),
}


def saved_around_a_pipeline(wrap, y, depth):
    """The state that dev saved: fitted on probabilities, with no ``_decision_first``."""
    def pipeline(last):
        for _ in range(depth):
            last = make_pipeline(StandardScaler(), last)
        return last

    def with_search(member):
        step = member
        for _ in range(depth - 1):
            step = step.steps[-1][1]
        step.steps[-1] = (step.steps[-1][0], as_search(step.steps[-1][1]))
        return member

    model = wrap(pipeline(OnlyProba())).fit(X, y)
    model.estimator = pipeline(ms.GridSearchCV(lm.LogisticRegression(), {}, cv=3))
    if hasattr(model, "calibrated_classifiers_"):
        model.calibrated_classifiers_ = [(with_search(e), c)
                                         for e, c in model.calibrated_classifiers_]
    elif isinstance(model.estimators_, dict):
        model.estimators_ = {k: with_search(e) for k, e in model.estimators_.items()}
    else:
        model.estimators_ = [with_search(e) for e in model.estimators_]
    del model._decision_first
    return model


@pytest.mark.parametrize("form", ["pickle", "nupyml"])
@pytest.mark.parametrize("depth", [1, 2], ids=["pipeline", "nested"])
@pytest.mark.parametrize("wrap,name", zip(WRAPPERS, WRAPPER_NAMES), ids=WRAPPER_NAMES)
def test_a_saved_wrapper_reads_the_probabilities_of_a_pipeline_of_a_search(
        wrap, name, depth, form, tmp_path):
    """A second scaler of scaled data changes nothing, so ``nested`` has the same values."""
    y = (Y > 0).astype(int) if name == "calibration" else Y
    model = saved_around_a_pipeline(wrap, y, depth)
    if form == "pickle":
        model = pickle.loads(pickle.dumps(model))
    else:
        save(model, tmp_path / "model.nupy")
        model = load(tmp_path / "model.nupy")
    labels, method, values = FROM_DEV[name]
    assert "".join(map(str, model.predict(X))) == labels
    if method:
        scores = getattr(model, method)(X[::5])
        if method == "predict_proba":
            scores = scores[:, 1]
        np.testing.assert_allclose(scores, values, rtol=0, atol=2e-6)


@pytest.mark.parametrize("wrap", WRAPPERS, ids=WRAPPER_NAMES)
def test_a_saved_wrapper_reads_the_decision_of_a_pipeline_without_a_search(wrap, tmp_path):
    """A saved model has no ``_decision_first``. A logistic regression had
    ``decision_function`` when it was fitted, so the wrapper still reads it."""
    calibrated = "Calibrated" in repr(wrap(None))
    y = (Y > 0).astype(int) if calibrated else Y
    model = wrap(make_pipeline(StandardScaler(), lm.LogisticRegression())).fit(X, y)
    methods = [m for m in METHODS[:3] if hasattr(model, m)]
    before = {m: getattr(model, m)(X) for m in methods}
    del model._decision_first
    save(model, tmp_path / "model.nupy")
    loaded = load(tmp_path / "model.nupy")
    assert "_decision_first" not in vars(loaded)
    for m in methods:
        np.testing.assert_array_equal(getattr(loaded, m)(X), before[m])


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
