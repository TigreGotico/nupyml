"""A classifier that is fitted on one class gives that class or refuses it.

A cross-validation part can hold one class, so a call that gave that class keeps
doing so. ``LogisticRegression`` and ``LogisticRegressionCV`` fit it. The models
that could not predict it raise ``ValueError`` in ``fit``.
"""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from registry_cases import ARGUMENTS
from sklearn import datasets
from sklearn import linear_model as sk
from sklearn import multiclass

import nupyml.linear_model as lm
import nupyml.model_selection as ms
from nupyml import ensemble, registry
from nupyml.active import margin_sampling
from nupyml.calibration import BetaCalibration
from nupyml.causal import DoublyRobust, InversePropensityWeighting, XLearner, propensity_score
from nupyml.ensemble import StackingClassifier
from nupyml.explain import ExplainableBoostingClassifier, ice, partial_dependence
from nupyml.fairness import ThresholdOptimizer
from nupyml.inference import ExpectationPropagationClassifier
from nupyml.multiclass import OneVsRestClassifier
from nupyml.ordinal import OrdinalLogistic
from nupyml.pipeline import make_pipeline
from nupyml.preprocessing import StandardScaler
from nupyml.semi_supervised import PUClassifier, TriTraining
from nupyml.svm import LinearSVC
from nupyml.tsclass import RocketClassifier

X = np.abs(np.random.default_rng(0).standard_normal((20, 3)))
Y = np.full(20, 7)

NEEDS_TWO = [lm.Perceptron, lm.SGDClassifier, ExpectationPropagationClassifier, ExplainableBoostingClassifier, OrdinalLogistic,
             LinearSVC]


@pytest.mark.parametrize("cls", NEEDS_TWO, ids=lambda c: f"{c.__module__}.{c.__name__}")
def test_fit_on_one_class_raises(cls):
    with pytest.raises(ValueError, match="at least two classes"):
        cls().fit(X, Y)


def test_sgd_partial_fit_with_one_class_raises():
    with pytest.raises(ValueError, match="at least two classes"):
        lm.SGDClassifier().partial_fit(X, Y, classes=[7])


def test_sgd_partial_fit_takes_a_chunk_with_one_label():
    model = lm.SGDClassifier().partial_fit(X, Y, classes=[3, 7])
    assert set(model.predict(X)) <= {3, 7}


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("label", [7, "yes"])
def test_ridge_classifier_gives_the_one_class(label, fit_intercept, to_input):
    y = np.full(20, label)
    model = lm.RidgeClassifier(fit_intercept=fit_intercept).fit(to_input(X), y)
    np.testing.assert_array_equal(model.predict(to_input(X + 5)), y)
    if fit_intercept:
        theirs = sk.RidgeClassifier().fit(X, y)
        np.testing.assert_allclose(model.decision_function(to_input(X)),
                                   theirs.decision_function(X), atol=1e-12)
        np.testing.assert_array_equal(theirs.predict(X), y)


@pytest.mark.parametrize("cls,coef", [(lm.RidgeClassifier, np.zeros((1, 3))),
                                      (lm.SGDClassifier, np.ones((1, 3)))])
def test_saved_one_class_model_gives_the_class(cls, coef):
    """The state that an older ``fit`` saved: a positive score for each row."""
    model = cls()
    model.classes_, model.coef_, model.intercept_ = np.array([7]), coef, np.array([1.0])
    model._mean = np.zeros(3)
    np.testing.assert_array_equal(model.predict(X), Y)


def test_one_vs_rest_gives_the_one_class():
    ours = OneVsRestClassifier(lm.LogisticRegression()).fit(X, Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = multiclass.OneVsRestClassifier(sk.LogisticRegression()).fit(X, Y)
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))
    np.testing.assert_array_equal(ours.predict_proba(X), np.ones((20, 1)))


def test_tri_training_draws_both_classes_of_a_rare_label():
    X_two = np.random.default_rng(0).standard_normal((20, 2))
    y = np.zeros(20, dtype=int)
    y[0] = 1
    for seed in range(5):
        model = TriTraining(random_state=seed).fit(X_two, y)
        assert [list(c.classes_) for c in model.clfs_] == [[0, 1]] * 3
        assert set(model.predict(X_two)) <= {0, 1}


def test_rocket_classifier_gives_the_one_class():
    series = np.random.default_rng(1).standard_normal((12, 40))
    model = RocketClassifier(n_kernels=20, random_state=0).fit(series, Y[:12])
    np.testing.assert_array_equal(model.predict(series), Y[:12])


# These need other data than a feature matrix and a label vector.
OTHER_DATA = {
    "embed.LabelGuidedEmbeddings", "fairness.ExponentiatedGradientReduction",
    "fairness.ThresholdOptimizer", "image.HOGDetector", "image.LBPFaceRecognizer",
    "multiclass.ClassifierChain", "multiclass.MultiOutputClassifier", "nn.AttentionMILClassifier",
    "text.GzipClassifier",
    "text.FastTextClassifier",
    "text.YarowskyDecisionList", "tsclass.BOSS", "tsclass.MiniRocketClassifier",
    "tsclass.ShapeletTransformClassifier",
}
CLASSIFIERS = [
    pytest.param(cls, ARGUMENTS.get(name, {}), id=name)
    for name, cls in registry.all_estimators()
    if getattr(cls, "_estimator_type", None) == "classifier" and name not in OTHER_DATA
]


@pytest.mark.parametrize("cls,arguments", CLASSIFIERS)
def test_each_classifier_raises_or_gives_the_one_class(cls, arguments):
    y = np.ones(20, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = cls(**arguments).fit(X, y)
        except ValueError as error:
            assert "class" in str(error) or "binary" in str(error)
            return
        np.testing.assert_array_equal(model.predict(X + 0.5), y)


S = np.arange(20) % 2                               # the sensitive group of each row
SERIES = np.random.default_rng(1).standard_normal((20, 40))
FACES = np.random.default_rng(2).standard_normal((20, 12, 12))
IMAGES = np.random.default_rng(1).standard_normal((20, 16, 16))
RECORDS = [{"a": str(i % 3), "b": str(i % 2)} for i in range(20)]
BAGS = [row[None] for row in X]
# name: data, more arguments of fit, more arguments of predict, targets for each row
OTHER_CALLS = {
    "embed.LabelGuidedEmbeddings": (RECORDS, (), (), 1),
    "fairness.ExponentiatedGradientReduction": (X, (S,), (), 1),
    "fairness.ThresholdOptimizer": (X, (S,), (S,), 1),
    "image.LBPFaceRecognizer": (FACES, (), (), 1),
    "multiclass.ClassifierChain": (X, (), (), 2),
    "multiclass.MultiOutputClassifier": (X, (), (), 2),
    "text.GzipClassifier": (["play a song", "stop"] * 10, (), (), 1),
    "text.FastTextClassifier": (["play a song", "stop"] * 10, (), (), 1),
    "image.HOGDetector": (IMAGES, (), (), 1),
    "text.YarowskyDecisionList": (["play a song", "stop"] * 10, (), (), 1),
    "nn.AttentionMILClassifier": (BAGS, (), (), 1),
    "tsclass.BOSS": (SERIES, (), (), 1),
    "tsclass.MiniRocketClassifier": (SERIES, (), (), 1),
    "tsclass.ShapeletTransformClassifier": (SERIES, (), (), 1),
}


def test_each_classifier_with_other_data_has_a_call():
    assert set(OTHER_CALLS) == OTHER_DATA


@pytest.mark.parametrize("label", [0, 1, 7, "yes"])
@pytest.mark.parametrize("name", sorted(OTHER_CALLS))
def test_each_classifier_with_other_data_raises_or_gives_the_one_class(name, label):
    data, fit_more, predict_more, width = OTHER_CALLS[name]
    y = np.full(20, label) if width == 1 else np.full((20, width), label)
    model = dict(registry.all_estimators())[name](**ARGUMENTS.get(name, {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.fit(data, y, *fit_more)
        except ValueError as error:
            assert "class" in str(error) or "binary" in str(error)
            return
        np.testing.assert_array_equal(model.predict(data, *predict_more), y)


# -- LogisticRegression keeps one class --------------------------------------

@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix])
@pytest.mark.parametrize("label", [7, "yes"])
@pytest.mark.parametrize("cls", [lm.LogisticRegression, lm.LogisticRegressionCV])
def test_logistic_regression_gives_the_one_class(cls, label, to_input):
    y = np.full(20, label)
    model = cls().fit(to_input(X), y)
    np.testing.assert_array_equal(model.predict(to_input(X + 5)), y)
    np.testing.assert_array_equal(model.predict_proba(to_input(X)), np.ones((20, 1)))


def test_onnx_export_of_a_one_class_logistic_regression():
    onnx_models = pytest.importorskip("onnx_models")
    from nupyml.export import to_onnx
    model = lm.LogisticRegression().fit(X, Y)
    labels, proba = onnx_models.run(to_onnx(model, dtype=np.float64), [X])
    np.testing.assert_array_equal(labels, Y)
    np.testing.assert_array_equal(proba, np.ones((20, 1)))


A = np.random.default_rng(1).standard_normal((40, 4))
RARE = (np.arange(40) == 5).astype(int)             # one row of class 1
ORDERED = np.sort((A[:, 0] > 0).astype(int))        # the first rows are all class 0
SPLITS = {"KFold": (RARE, ms.KFold(4)), "LeaveOneOut": (RARE, ms.LeaveOneOut()),
          "TimeSeriesSplit": (ORDERED, ms.TimeSeriesSplit(4))}
# the score of each row of a test fold, when the model saw only the class c
WRONG_ROW = -np.log(1e-15)                          # log_loss clips a probability of 0
SCORES = {"accuracy": lambda wrong: 1 - wrong, "neg_brier_score": lambda wrong: -wrong,
          "neg_log_loss": lambda wrong: -wrong * WRONG_ROW}


def one_class_folds(y, cv):
    """The number and the share of wrong test rows of each fold with a one-class training part."""
    found = {k: np.mean(y[test] != y[train][0])
             for k, (train, test) in enumerate(cv.split(A, y)) if len(set(y[train])) == 1}
    assert found
    return found


@pytest.mark.parametrize("scoring", SCORES)
@pytest.mark.parametrize("split", SPLITS)
def test_cross_val_score_takes_a_one_class_training_part(split, scoring):
    y, cv = SPLITS[split]
    scores = ms.cross_val_score(lm.LogisticRegression(), A, y, cv=cv, scoring=scoring)
    assert np.isfinite(scores).all()
    for fold, wrong in one_class_folds(y, cv).items():
        np.testing.assert_allclose(scores[fold], SCORES[scoring](wrong), atol=1e-9)


@pytest.mark.parametrize("split", SPLITS)
def test_cross_val_predict_takes_a_one_class_training_part(split):
    y, cv = SPLITS[split]
    if split == "TimeSeriesSplit":          # its test parts are not a partition
        pytest.skip("cross_val_predict needs each row once")
    predicted = ms.cross_val_predict(lm.LogisticRegression(), A, y, cv=cv)
    assert set(predicted) <= {0, 1}


def test_learning_curve_takes_a_one_class_training_part():
    iris = datasets.load_iris()
    _, _, scores = ms.learning_curve(lm.LogisticRegression(), iris.data, iris.target)
    # the smallest part holds only the first class, which no test fold of 3 has
    assert scores.shape[0] == 5 and np.isfinite(scores).all()
    _, test = next(ms.StratifiedKFold(5).split(iris.data, iris.target))
    assert scores[0, 0] == np.mean(iris.target[test] == 0)


@pytest.mark.parametrize("call", [
    lambda model: ms.validation_curve(model, A, RARE, param_name="C", param_range=[0.1, 1], cv=3),
    lambda model: ms.GridSearchCV(model, {"C": [0.1, 1]}, cv=3).fit(A, RARE).predict(A),
    lambda model: ms.GridSearchCV(model, {"C": [0.1, 1]}, cv=3).fit(A, RARE).predict_proba(A),
    lambda model: ms.RandomizedSearchCV(model, {"C": [0.1, 1]}, n_iter=2, cv=3)
    .fit(A, RARE).predict(A),
    lambda model: ms.HalvingGridSearchCV(model, {"C": [0.1, 1]}, cv=3).fit(A, RARE).predict(A),
    lambda model: ms.permutation_importance(model.fit(A, 0 * RARE), A, 0 * RARE),
    lambda model: lm.LogisticRegressionCV(cv=3).fit(A, RARE).predict(A),
], ids=["validation_curve", "grid-predict", "grid", "randomized", "halving", "permutation", "logistic-cv"])
def test_each_model_selection_helper_takes_a_one_class_part(call):
    call(lm.LogisticRegression())


@pytest.mark.parametrize("label,proba", [(1, 1.0), (0, np.nan)])
def test_pu_classifier_on_one_class(label, proba):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # no positive to hold out when label is 0
        model = PUClassifier().fit(X, np.full(20, label))
        np.testing.assert_array_equal(model.predict(X), np.full(20, label))
        np.testing.assert_array_equal(model.predict_proba(X)[:, 1], np.full(20, proba))


@pytest.mark.parametrize("label", [0, 1])
def test_readers_of_the_second_column_take_one_class(label):
    y = np.full(20, label)
    outcome = X[:, 0]
    np.testing.assert_array_equal(BetaCalibration().fit(X[:, 0] % 1, y).transform([0.2, 0.8]),
                                  [label, label])
    assert np.isnan(XLearner().fit(X, y, outcome).predict_effect(X)).all()
    for cls in (InversePropensityWeighting, DoublyRobust):
        cls().fit(X, y, outcome)
    np.testing.assert_array_equal(propensity_score(X, y), np.full(20, 0.999 if label else 0.001))


def test_ensemble_boosting_classifier_gives_the_one_class():
    model = ensemble.ExplainableBoostingClassifier(n_rounds=20).fit(X, Y)
    np.testing.assert_array_equal(model.predict(X + 5), Y)
    np.testing.assert_array_equal(model.predict_proba(X), np.ones((20, 1)))


# -- readers of predict_proba ------------------------------------------------

ONE = np.zeros(40, dtype=int)


def pipe():
    return make_pipeline(StandardScaler(), lm.LogisticRegression())


def search():
    return ms.GridSearchCV(lm.LogisticRegression(), {"C": [0.1, 1]}, cv=2)


@pytest.mark.parametrize("make", [pipe, search])
def test_brier_score_of_a_pipeline_and_a_search_takes_one_class(make):
    scores = ms.cross_val_score(make(), A, RARE, cv=ms.KFold(4), scoring="neg_brier_score")
    fold, wrong = next(iter(one_class_folds(RARE, ms.KFold(4)).items()))
    np.testing.assert_allclose(scores[fold], -wrong, atol=1e-9)
    assert np.isfinite(ms.GridSearchCV(make(), {}, cv=3, scoring="neg_brier_score")
                       .fit(A, RARE).best_score_)


@pytest.mark.parametrize("make", [lm.LogisticRegression, pipe, search])
@pytest.mark.parametrize("label", [0, 1])
def test_propensity_and_dependence_take_one_class(make, label):
    y = np.full(40, label)
    np.testing.assert_array_equal(propensity_score(A, y, make()),
                                  np.full(40, 0.999 if label else 0.001))
    model = make().fit(A, y)
    for function in (partial_dependence, ice):
        values = function(model, A, 0, n_points=3, predict_method="predict_proba")[1]
        np.testing.assert_array_equal(values, np.ones_like(values))


def test_margin_sampling_takes_one_class():
    assert len(margin_sampling(lm.LogisticRegression().fit(A, ONE), A, n_instances=3)) == 3


@pytest.mark.parametrize("constraint", ["demographic_parity", "equal_opportunity"])
@pytest.mark.parametrize("base", [lm.LogisticRegression, lm.RidgeClassifier])
@pytest.mark.parametrize("label", [0, 1, 7, "yes"])
def test_threshold_optimizer_gives_the_one_class(label, base, constraint):
    y, group = np.full(40, label), np.arange(40) % 2
    model = ThresholdOptimizer(base(), constraint=constraint).fit(A, y, group)
    assert set(model.thresholds_) == {0, 1}
    np.testing.assert_array_equal(model.predict(A, group), y)


@pytest.mark.parametrize("label", [0, 1, 7])
def test_threshold_optimizer_saved_with_one_class_predicts(label):
    """``dev`` saved the fitted state of one class and could not predict it."""
    group = np.arange(40) % 2
    model = ThresholdOptimizer(lm.LogisticRegression())
    model.estimator_ = lm.LogisticRegression().fit(A, np.full(40, label))
    model.thresholds_, model.classes_ = {0: 0.0, 1: 0.0}, np.array([label])
    np.testing.assert_array_equal(model.predict(A, group), np.full(40, label))


class Halves:
    """Each fold trains on one label and tests the rows of the next label."""

    def __init__(self, y):
        self.y = y

    def split(self, X=None, y=None):
        labels = np.unique(self.y)
        for i, label in enumerate(labels):
            yield (np.flatnonzero(self.y == label),
                   np.flatnonzero(self.y == labels[(i + 1) % len(labels)]))


class Keeps(lm.LogisticRegression):
    seen = None

    def fit(self, X, y):
        Keeps.seen = X
        return super().fit(X, y)


@pytest.mark.parametrize("k", [2, 3])
def test_stacking_puts_one_class_in_its_own_column(k):
    y = np.repeat(np.arange(k), 12)
    X_k = A[:len(y)]
    model = StackingClassifier([("a", lm.LogisticRegression())], final_estimator=Keeps(),
                               cv=Halves(y)).fit(X_k, y)
    assert set(model.predict(X_k)) <= set(y)
    seen_label = np.eye(k)[(y - 1) % k]         # the only label the fold model saw
    np.testing.assert_array_equal(Keeps.seen, seen_label[:, 1:] if k == 2 else seen_label)


def test_one_vs_rest_that_dev_saved_with_one_class_predicts():
    """``dev`` fitted one inner model for the single class."""
    model = OneVsRestClassifier(lm.LogisticRegression()).fit(X, Y)
    model.estimators_ = [lm.LogisticRegression().fit(X, np.ones(20, dtype=int))]
    np.testing.assert_array_equal(model.predict_proba(X), np.ones((20, 1)))


@pytest.mark.parametrize("cls", [ensemble.VotingClassifier,
                                 ensemble.EnsembleSelectionClassifier])
def test_members_with_one_and_two_columns_combine(cls):
    """``HistGradientBoostingClassifier`` gives two columns for one class."""
    members = [lm.LogisticRegression(), ensemble.HistGradientBoostingClassifier(max_iter=3)]
    if cls is ensemble.VotingClassifier:
        model = cls(list(zip("ab", members)), voting="soft").fit(X, Y)
    else:
        model = cls(members, random_state=0).fit(X, Y)
    np.testing.assert_array_equal(model.predict(X), Y)
    np.testing.assert_array_equal(model.predict_proba(X), np.ones((20, 1)))


def test_ensemble_selection_takes_a_training_split_with_one_label():
    members = [lm.LogisticRegression(), ensemble.HistGradientBoostingClassifier(max_iter=3)]
    y = np.zeros(40, dtype=int)     # the one row of class 1 goes to the validation part
    y[ms.train_test_split(np.arange(40), test_size=0.3, random_state=0)[1][0]] = 1
    model = ensemble.EnsembleSelectionClassifier(members, random_state=0).fit(A, y)
    assert model.predict_proba(A).shape == (40, 2)


def test_stacking_puts_a_one_class_fold_of_two_columns_in_its_own_column():
    """``HistGradientBoostingClassifier`` gives two columns of 0.5 for one class."""
    y = np.repeat([0, 1], 12)
    StackingClassifier([("a", ensemble.HistGradientBoostingClassifier(max_iter=3))],
                       final_estimator=Keeps(), cv=Halves(y)).fit(A[:24], y)
    np.testing.assert_array_equal(Keeps.seen, (y == 0)[:, None])


def test_stacking_keeps_the_columns_of_a_fold_that_lacks_a_class():
    y = np.tile([0, 1, 2], 12)
    lacks = np.repeat(np.arange(3), 12)        # fold k trains without the label k
    test = [np.flatnonzero(lacks == k) for k in range(3)]
    train = [np.flatnonzero((lacks != k) & (y != k)) for k in range(3)]

    class Folds:
        def split(self, X=None, y=None):
            return zip(train, test)

    StackingClassifier([("a", lm.LogisticRegression())], final_estimator=Keeps(),
                       cv=Folds()).fit(A[:36], y)
    for k in range(3):
        model = lm.LogisticRegression().fit(A[train[k]], y[train[k]])
        np.testing.assert_allclose(Keeps.seen[test[k]][:, model.classes_],
                                   model.predict_proba(A[test[k]]))
        np.testing.assert_array_equal(Keeps.seen[test[k], k], 0)


def test_ensemble_selection_takes_a_training_split_that_lacks_one_of_three_classes():
    validation = ms.train_test_split(np.arange(40), test_size=0.3, random_state=0)[1]
    y = np.arange(40) % 2
    y[validation[0]] = 2                        # the only row of the third class
    model = ensemble.EnsembleSelectionClassifier([lm.LogisticRegression()],
                                                 random_state=0).fit(A, y)
    proba = model.predict_proba(A)
    np.testing.assert_array_equal(proba[:, 2], 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


@pytest.mark.parametrize("make", [
    lambda m: ensemble.StackingClassifier([("a", m)]),
    lambda m: ensemble.VotingClassifier([("a", m)], voting="soft"),
    lambda m: ensemble.EnsembleSelectionClassifier([m], random_state=0),
], ids=["stacking", "voting", "selection"])
def test_a_pipeline_is_a_member(make):
    """A pipeline has no ``classes_``."""
    X = np.random.default_rng(1).standard_normal((40, 4))
    y = np.arange(40) % 3
    X[:, 0] += 4 * y
    model = make(make_pipeline(StandardScaler(), lm.LogisticRegression())).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.8


def test_ensemble_boosting_classifier_separates_the_second_of_three_classes():
    y = np.arange(20) % 3
    model = ensemble.ExplainableBoostingClassifier(n_rounds=20).fit(X, y)
    two = ensemble.ExplainableBoostingClassifier(n_rounds=20).fit(X, (y == 1).astype(int))
    np.testing.assert_array_equal(model.predict(X), two.predict(X))
