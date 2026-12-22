"""A classifier that is fitted on one class refuses it or gives that class.

The rule follows scikit-learn: a model that finds a boundary by optimisation
raises ``ValueError``; the other models give the one class for each row.
"""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from registry_cases import ARGUMENTS
from sklearn import linear_model as sk
from sklearn import multiclass

import nupyml.linear_model as lm
from nupyml import registry
from nupyml.explain import ExplainableBoostingClassifier
from nupyml.inference import ExpectationPropagationClassifier
from nupyml.multiclass import OneVsRestClassifier
from nupyml.ordinal import OrdinalLogistic
from nupyml.semi_supervised import TriTraining
from nupyml.tsclass import RocketClassifier

X = np.abs(np.random.default_rng(0).standard_normal((20, 3)))
Y = np.full(20, 7)

NEEDS_TWO = [lm.LogisticRegression, lm.LogisticRegressionCV, lm.Perceptron, lm.SGDClassifier,
             ExpectationPropagationClassifier, ExplainableBoostingClassifier, OrdinalLogistic]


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


def test_rocket_classifier_gives_the_one_class():
    series = np.random.default_rng(1).standard_normal((12, 40))
    model = RocketClassifier(n_kernels=20, random_state=0).fit(series, Y[:12])
    np.testing.assert_array_equal(model.predict(series), Y[:12])


# These need other data than a feature matrix and a label vector.
OTHER_DATA = {
    "embed.LabelGuidedEmbeddings", "fairness.ExponentiatedGradientReduction",
    "fairness.ThresholdOptimizer", "multiclass.ClassifierChain",
    "multiclass.MultiOutputClassifier", "tsclass.BOSS", "tsclass.ShapeletTransformClassifier",
}
# Open defects in folders that this change does not touch.
NOT_YET = {"ensemble.ExplainableBoostingClassifier", "svm.LinearSVC"}
CLASSIFIERS = [
    pytest.param(cls, ARGUMENTS.get(name, {}), id=name,
                 marks=pytest.mark.xfail(reason="#44") if name in NOT_YET else ())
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
