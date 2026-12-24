"""The names of the labels change nothing in a classifier but the names.

Each classifier is fitted on the same data with the labels 0 to k-1 and with other
labels in the same order. The run with 0 to k-1 is the reference.
"""
import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from nupyml.base import clone, get_tags
from nupyml.datasets import make_blobs
from nupyml.registry import all_estimators

from registry_cases import ARGUMENTS

LABELS = {2: [(3, 7), (-1, 1), (2.5, 7.5), ("a", "b")],
          3: [(10, 20, 30), ("x", "y", "z")]}
# As in scikit-learn, -1 marks an unlabeled row for these, so it is not a class name.
UNLABELED_IS_MINUS_ONE = {"semi_supervised.CoTraining", "semi_supervised.LabelPropagation",
                          "semi_supervised.LabelSpreading",
                          "semi_supervised.SelfTrainingClassifier",
                          "semi_supervised.TriTraining"}
# For these a fraction is a measurement, not a class: see test_stream_labels.py.
NO_FRACTIONS = {"streaming.FTRLProximal", "streaming.HoeffdingTree",
                "streaming.OnlineGradientDescent"}
# The contract check cannot fit these: their fit takes other data.
NO_FIT = {name for name, row in
          json.loads((Path(__file__).parent / "conformance_xfail.json").read_text()).items()
          if row["check"] == "check_fit_returns_self"}
# Their rows are images, bags, or series that are too short in ``data``: see OTHER_DATA.
OTHER_ROWS = {"image.HOGDetector", "image.LBPFaceRecognizer",
              "nn.AttentionMILClassifier", "tsclass.BOSS",
              "tsclass.MiniRocketClassifier",
              "tsclass.ShapeletTransformClassifier"}
TEXT = {"text.FastTextClassifier", "text.GzipClassifier", "text.YarowskyDecisionList"}
CLASSIFIERS = [(name, cls) for name, cls in all_estimators()
               if getattr(cls, "_estimator_type", None) == "classifier"
               and name not in NO_FIT | OTHER_ROWS | TEXT]


def make(name, cls):
    model = cls(**ARGUMENTS.get(name, {}))
    for param, value in (("random_state", 0), ("probability", True)):
        if param in cls._get_param_names():
            model.set_params(**{param: value})
    return model


def table(k, n_features=4):
    """Blobs. The first row is of the last class, so the first labels are not sorted."""
    X, y = make_blobs(n_samples=90, n_features=n_features, centers=k, cluster_std=4.0,
                      random_state=0)
    first = np.argsort(y != k - 1, kind="stable")[:1]
    order = np.append(first, np.delete(np.arange(90), first))
    return X[order], y[order]


def data(model, k):
    X, y = table(k)
    return (np.abs(X) if get_tags(model)["requires_positive_X"] else X), y


def outputs(model, X, y, how):
    model = clone(model)
    if "pos_label" in model._get_param_names():
        model.set_params(pos_label=np.unique(y)[1].item())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if how == "fit":
            model.fit(X, y)
        elif "x" in inspect.signature(model.partial_fit).parameters:   # one example
            for x, label in zip(X, y):
                model.partial_fit(x, label, classes=np.unique(y))
        else:
            for part in np.array_split(np.arange(len(y)), 3):
                model.partial_fit(X[part], y[part], classes=np.unique(y))
        proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
        return model, model.predict(X), proba


def cases(classifiers):
    """One case for each classifier and each set of other labels."""
    return [pytest.param(name, cls, labels, id=f"{name}-{','.join(map(str, labels))}")
            for name, cls in classifiers for labels in LABELS[2]
            if not (name in UNLABELED_IS_MINUS_ONE and -1 in labels)]


def check(name, cls, labels, how):
    labels, k = np.array(labels), len(labels)
    model = make(name, cls)
    X, y = data(model, k)
    if name in NO_FRACTIONS and labels.dtype.kind == "f":
        with pytest.raises(ValueError, match="got fractions"):
            outputs(model, X, labels[y], how)
        return
    reference, predicted, proba = outputs(model, X, y, how)
    if hasattr(reference, "classes_"):
        np.testing.assert_array_equal(reference.classes_, np.arange(k))
    assert np.isin(predicted, np.arange(k)).all(), np.unique(predicted)
    fitted, got, got_proba = outputs(model, X, labels[y], how)
    if hasattr(fitted, "classes_"):
        np.testing.assert_array_equal(fitted.classes_, labels)
    assert got.dtype.kind == labels.dtype.kind, (got.dtype, labels.dtype)
    np.testing.assert_array_equal(got, labels[np.asarray(predicted, int)])
    if proba is not None:
        np.testing.assert_allclose(got_proba, proba, atol=1e-8)


@pytest.mark.parametrize("name,cls,labels", cases(CLASSIFIERS))
def test_two_classes(name, cls, labels):
    check(name, cls, labels, "fit")


MULTICLASS = [(n, c) for n, c in CLASSIFIERS if not get_tags(make(n, c))["binary_only"]]


@pytest.mark.parametrize("name,cls,labels", [
    pytest.param(name, cls, labels, id=f"{name}-{','.join(map(str, labels))}")
    for name, cls in MULTICLASS for labels in LABELS[3]])
def test_three_classes(name, cls, labels):
    check(name, cls, labels, "fit")


def takes_classes(cls):
    method = getattr(cls, "partial_fit", None)
    return method is not None and "classes" in inspect.signature(method).parameters


@pytest.mark.parametrize("name,cls,labels",
                         cases([(n, c) for n, c in CLASSIFIERS if takes_classes(c)]))
def test_partial_fit_two_classes(name, cls, labels):
    check(name, cls, labels, "partial_fit")


@pytest.mark.parametrize("name,cls,labels", [
    pytest.param(name, cls, labels, id=f"{name}-{','.join(map(str, labels))}")
    for name, cls in MULTICLASS if takes_classes(cls) for labels in LABELS[3]])
def test_partial_fit_three_classes(name, cls, labels):
    check(name, cls, labels, "partial_fit")


# -- classifiers whose fit takes other data ----------------------------------

def counts(k):
    X, y = table(k)
    return np.digitize(X, [-4.0, 0.0, 4.0]), y


def records(k):
    X, y = table(k)
    return [{f"f{j}": str(v) for j, v in enumerate(row)} for row in np.round(X / 4)], y


def bags(k):
    X, y = table(k)
    return [np.tile(row, (1 + i % 3, 1)) for i, row in enumerate(X)], y


def texts(k):
    rows, y = records(k)
    return [" ".join(f"{name}={value}" for name, value in row.items()) for row in rows], y


def images(k):
    """Noise windows; the class of a row is the column of its bright bar."""
    _, y = table(k)
    X = np.random.default_rng(0).normal(0, 0.1, (len(y), 16, 16))
    for i, c in enumerate(y):
        X[i, :, 5 * c:5 * c + 4] += 1.0
    return X, y


def faces(k):
    """Pictures of ``k`` patterns with noise."""
    _, y = table(k)
    rng = np.random.default_rng(0)
    return rng.random((k, 12, 12))[y] + rng.normal(0, 0.2, (90, 12, 12)), y


SENSITIVE = np.arange(90) % 2
OTHER_DATA = [  # name, data, arguments of fit and predict, takes three classes
    ("naive_bayes.CategoricalNB", counts, (), (), True),
    ("nn.AttentionMILClassifier", bags, (), (), False),
    ("nonparametric.GAMClassifier", table, (), (), False),
    ("image.LBPFaceRecognizer", faces, (), (), True),
    ("tsclass.BOSS", lambda k: table(k, 30), (), (), True),
    ("tsclass.MiniRocketClassifier", lambda k: table(k, 30), (), (), True),
    ("tsclass.ShapeletTransformClassifier", lambda k: table(k, 30), (), (), True),
    ("embed.LabelGuidedEmbeddings", records, (), (), True),
    ("text.GzipClassifier", texts, (), (), True),
    ("text.FastTextClassifier", texts, (), (), True),
    ("image.HOGDetector", images, (), (), False),
    ("text.YarowskyDecisionList", texts, (), (), True),
    ("fairness.ExponentiatedGradientReduction", table, (SENSITIVE,), (), False),
    ("fairness.ThresholdOptimizer", table, (SENSITIVE,), (SENSITIVE,), False),
]
SMALL = {"text.FastTextClassifier": {"dim": 10, "epochs": 20, "lr": 0.5},
         "tsclass.ShapeletTransformClassifier": {"n_shapelets": 20, "n_estimators": 10},
         "embed.LabelGuidedEmbeddings": {"epochs": 20}}


@pytest.mark.parametrize("name,make_data,fit_args,predict_args,labels", [
    pytest.param(name, make_data, fit_args, predict_args, labels,
                 id=f"{name}-{','.join(map(str, labels))}")
    for name, make_data, fit_args, predict_args, three in OTHER_DATA
    for k in ([2, 3] if three else [2]) for labels in LABELS[k]])
def test_other_data(name, make_data, fit_args, predict_args, labels):
    cls = dict(all_estimators())[name]
    model = make(name, cls).set_params(**SMALL.get(name, {}))
    labels = np.array(labels)
    X, y = make_data(len(labels))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predicted = clone(model).fit(X, y, *fit_args).predict(X, *predict_args)
        fitted = clone(model).fit(X, labels[y], *fit_args)
        got = fitted.predict(X, *predict_args)
    np.testing.assert_array_equal(fitted.classes_, labels)
    assert got.dtype.kind == labels.dtype.kind, (got.dtype, labels.dtype)
    np.testing.assert_array_equal(got, labels[predicted])


@pytest.mark.parametrize("labels", LABELS[2] + LABELS[3], ids=str)
def test_multi_output_classifier(labels):
    labels = np.array(labels)
    X, y = table(len(labels))
    Y = np.column_stack([y, y[::-1]])
    model = make("multiclass.MultiOutputClassifier",
                 dict(all_estimators())["multiclass.MultiOutputClassifier"])
    reference = clone(model).fit(X, Y)
    fitted = clone(model).fit(X, labels[Y])
    for classes in fitted.classes_:
        np.testing.assert_array_equal(classes, labels)
    np.testing.assert_array_equal(fitted.predict(X), labels[reference.predict(X)])
    np.testing.assert_allclose(fitted.predict_proba(X), reference.predict_proba(X))


@pytest.mark.parametrize("labels", LABELS[2] + [(0.0, 1.0), (False, True)], ids=str)
def test_factorization_machine_classification(labels):
    """``task`` makes it a classifier, so the registry does not mark it as one."""
    from nupyml.recommend import FactorizationMachine
    labels = np.array(labels)
    X, y = table(2)
    model = FactorizationMachine(task="classification", n_epochs=5, random_state=0)
    reference = clone(model).fit(X, y)
    fitted = clone(model).fit(X, labels[y])
    np.testing.assert_array_equal(fitted.classes_, labels)
    got = fitted.predict(X)
    assert got.dtype.kind == labels.dtype.kind, (got.dtype, labels.dtype)
    np.testing.assert_array_equal(got, labels[reference.predict(X)])
    np.testing.assert_allclose(fitted.predict_proba(X), reference.predict_proba(X))


@pytest.mark.parametrize("labels", [(0, 1)] + LABELS[2], ids=str)
def test_exponentiated_gradient_predicts_the_majority_of_its_rounds(labels):
    from nupyml.fairness import ExponentiatedGradientReduction
    from nupyml.linear_model import LogisticRegression
    labels = np.array(labels)
    X, y = table(2)
    model = ExponentiatedGradientReduction(LogisticRegression(), n_iter=1)
    model.fit(X, labels[y], SENSITIVE)
    one = LogisticRegression().fit(X, labels[y])
    other = LogisticRegression().fit(X, labels[1 - y])
    for pair, winner in (((one, one, other), one), ((one, other, other), other)):
        model.predictors_ = list(pair)
        np.testing.assert_array_equal(model.predict(X), winner.predict(X))


@pytest.mark.parametrize("labels", LABELS[2], ids=str)
def test_exponentiated_gradient_reweighs_the_same_for_all_labels(labels):
    from nupyml.fairness import ExponentiatedGradientReduction
    from nupyml.linear_model import LogisticRegression
    labels = np.array(labels)
    X, y = table(2)
    group = X[:, 0] > np.median(X[:, 0])                 # it predicts the class
    model = ExponentiatedGradientReduction(LogisticRegression(), eta=5.0)
    reference = clone(model).fit(X, y, group)
    fitted = clone(model).fit(X, labels[y], group)
    first, last = (reference.predictors_[i].coef_ for i in (0, -1))
    assert np.abs(first - last).max() > 0.01             # the weights moved
    for a, b in zip(fitted.predictors_, reference.predictors_):
        np.testing.assert_allclose(a.coef_, b.coef_)


@pytest.mark.parametrize("labels", LABELS[2], ids=str)
def test_equal_opportunity_takes_the_second_class_as_positive(labels):
    from nupyml.fairness import ThresholdOptimizer
    from nupyml.linear_model import LogisticRegression
    labels = np.array(labels)
    X, y = table(2)
    model = ThresholdOptimizer(LogisticRegression(), constraint="equal_opportunity")
    reference = clone(model).fit(X, y, SENSITIVE)
    fitted = clone(model).fit(X, labels[y], SENSITIVE)
    assert fitted.thresholds_ == reference.thresholds_
    np.testing.assert_array_equal(fitted.predict(X, SENSITIVE),
                                  labels[reference.predict(X, SENSITIVE)])


@pytest.mark.parametrize("constraint", ["demographic_parity", "equal_opportunity"])
@pytest.mark.parametrize("labels", [(3, 7), ("a", "b")], ids=str)
def test_threshold_optimizer_gives_the_label_that_it_scores(labels, constraint):
    """The scores are the probability of the second class."""
    from nupyml.fairness import ThresholdOptimizer
    from nupyml.linear_model import LogisticRegression
    X, y = make_blobs(n_samples=600, n_features=4, centers=2, cluster_std=8.0,
                      random_state=1)
    y, group = np.array(labels)[y], np.arange(600) % 2
    model = ThresholdOptimizer(LogisticRegression(), constraint=constraint)
    got = model.fit(X, y, group).predict(X, group)
    assert set(got) == set(labels)
    # the rate that each group must reach: the rate of the scores above the median
    scores = model.estimator_.predict_proba(X)[:, 1]
    counted = np.full(600, True) if constraint == "demographic_parity" else y == labels[1]
    target = (scores >= np.median(scores))[counted].mean()
    for g in (0, 1):
        rate = (got == labels[1])[counted & (group == g)].mean()
        assert abs(rate - target) < 0.03


def two_class_fairness():
    from nupyml.fairness import ExponentiatedGradientReduction, ThresholdOptimizer
    from nupyml.linear_model import LogisticRegression
    return [ExponentiatedGradientReduction(LogisticRegression(), n_iter=2),
            ThresholdOptimizer(LogisticRegression()),
            ThresholdOptimizer(LogisticRegression(), constraint="equal_opportunity")]


@pytest.mark.parametrize("labels", LABELS[3] + [(0, 1, 2)], ids=str)
@pytest.mark.parametrize("model", two_class_fairness(), ids=repr)
def test_a_fairness_method_of_two_classes_refuses_three(model, labels):
    X, y = table(3)
    with pytest.raises(ValueError, match=f"{type(model).__name__} is defined for two "
                                         "classes, got 3"):
        clone(model).fit(X, np.array(labels)[y], SENSITIVE)


@pytest.mark.parametrize("labels", [(0, 1, 2), ("x", "y", "z")], ids=str)
def test_fairness_models_saved_with_three_classes_predict(labels):
    """Only ``fit`` refuses three classes: ``dev`` saved such models."""
    from nupyml.fairness import ExponentiatedGradientReduction, ThresholdOptimizer
    from nupyml.linear_model import LogisticRegression
    labels = np.array(labels)
    X, y = table(3)
    inner = LogisticRegression().fit(X, labels[y])
    optimizer = ThresholdOptimizer(LogisticRegression())
    optimizer.estimator_, optimizer.classes_ = inner, labels
    optimizer.thresholds_ = {0: 0.2, 1: 0.4}
    high = inner.predict_proba(X)[:, 1] >= np.where(SENSITIVE, 0.4, 0.2)
    np.testing.assert_array_equal(optimizer.predict(X, SENSITIVE), labels[high.astype(int)])
    reduction = ExponentiatedGradientReduction(LogisticRegression())
    reduction.predictors_, reduction.classes_ = [inner], labels
    last = inner.predict(X) == labels[2]
    np.testing.assert_array_equal(reduction.predict(X), labels[2 * last])


@pytest.mark.parametrize("labels", [(0, 1), (0.0, 1.0)])
def test_factorization_machine_saved_without_classes_predicts(labels):
    """``dev`` saved no ``classes_``: such a model gives 0 and 1."""
    from nupyml.recommend import FactorizationMachine
    X, y = table(2)
    model = FactorizationMachine(task="classification", n_epochs=5, random_state=0)
    model.fit(X, np.array(labels)[y])
    expected = model.predict(X)
    del vars(model)["classes_"]
    np.testing.assert_array_equal(model.predict(X), expected.astype(int))


@pytest.mark.parametrize("y", [[0, 1, 2, 1], [3, 3, 3, 3], ["a", "b", "c", "a"]])
def test_factorization_machine_classification_refuses_other_targets(y):
    from nupyml.recommend import FactorizationMachine
    with pytest.raises(ValueError, match="two classes"):
        FactorizationMachine(task="classification").fit(np.eye(4), y)


@pytest.mark.parametrize("label", [0, 1])
def test_factorization_machine_keeps_one_class_of_0_and_1(label):
    from nupyml.recommend import FactorizationMachine
    X = np.abs(table(2)[0])
    model = FactorizationMachine(task="classification", random_state=0)
    model.fit(X, np.full(90, label))
    np.testing.assert_array_equal(model.predict(X), np.full(90, label))


# -- encoders and detectors --------------------------------------------------

BINARY_LABELS = [(0, 1), (3, 7), (-1, 1), ("a", "b"), (False, True)]


@pytest.mark.parametrize("labels", BINARY_LABELS, ids=str)
def test_woe_takes_the_second_label_as_the_event(labels):
    from nupyml.encoders import WOEEncoder
    X = np.array([["p"]] * 4 + [["q"]] * 4)
    y = np.array(labels)[[1, 1, 1, 0, 1, 0, 0, 0]]
    got = WOEEncoder().fit(X, y).transform([["p"], ["q"]]).ravel()
    # 4 events and 4 others; smoothing 0.5 is added to each count of a category
    np.testing.assert_allclose(got, [np.log(3.5 / 1.5), np.log(1.5 / 3.5)])


def test_woe_takes_a_target_with_only_0_or_only_1():
    from nupyml.encoders import WOEEncoder
    X = np.ones((4, 1))
    # 4.5 smoothed rows of 4 for the class of ``y``, 0.5 of at least 1 for the other
    for label, sign in ((1, 1), (0, -1)):
        got = WOEEncoder().fit(X, np.full(4, label)).transform(X)
        np.testing.assert_allclose(got, np.full((4, 1), sign * np.log(4.5 / 4 / 0.5)))


@pytest.mark.parametrize("y", [[0, 1, 2, 1], [3, 3, 3, 3], [0.2, 0.4, 0.6, 0.8]])
def test_woe_refuses_a_target_that_is_not_binary(y):
    from nupyml.encoders import WOEEncoder
    with pytest.raises(ValueError, match="two classes"):
        WOEEncoder().fit(np.ones((4, 1)), y)


def patches():
    """Noise images; class 1 has a bright centre."""
    rng = np.random.default_rng(0)
    images = rng.uniform(0, 1, (60, 24, 24))
    y = np.arange(60) % 2
    images[y == 1, 6:18, 6:18] += 2.0
    return images, y


@pytest.mark.parametrize("labels", BINARY_LABELS, ids=str)
def test_viola_jones_gives_the_labels_of_the_caller(labels):
    from nupyml.image import ViolaJones
    labels = np.array(labels)
    images, y = patches()
    model = ViolaJones(n_rounds=5).fit(images, labels[y])
    np.testing.assert_array_equal(model.classes_, labels)
    got = model.predict(images)
    assert got.dtype.kind == labels.dtype.kind, (got.dtype, labels.dtype)
    assert (got == labels[y]).mean() > 0.95
    reference = ViolaJones(n_rounds=5).fit(images, y)
    np.testing.assert_array_equal(got, labels[reference.predict(images)])


def test_viola_jones_saved_without_classes_predicts():
    from nupyml.image import ViolaJones
    images, y = patches()
    model = ViolaJones(n_rounds=5).fit(images, y)
    expected = model.predict(images)
    del vars(model)["classes_"]
    np.testing.assert_array_equal(model.predict(images), expected)


@pytest.mark.parametrize("y", [[0, 1, 2], [7, 7, 7]])
def test_viola_jones_refuses_a_target_that_is_not_binary(y):
    from nupyml.image import ViolaJones
    with pytest.raises(ValueError, match="two classes"):
        ViolaJones(n_rounds=2).fit(patches()[0][:3], y)


def test_factorization_machine_learns_probabilities():
    """Targets between 0 and 1 are the probability of class 1."""
    from nupyml.recommend import FactorizationMachine
    X = np.random.default_rng(0).standard_normal((200, 3))
    p = 1 / (1 + np.exp(-(X @ [1.0, -0.7, 0.4])))
    model = FactorizationMachine(task="classification", random_state=0).fit(X, p)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert np.abs(model.predict_proba(X)[:, 1] - p).mean() < 0.02
    np.testing.assert_array_equal(model.predict(X), model.predict_proba(X)[:, 1] > 0.5)
