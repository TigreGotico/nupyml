"""Text and CSR input through the estimators that hold other estimators.

The meta-estimator selects rows and the inner estimator checks ``X``. The reference
is scikit-learn on the same folds with the same inner models.
"""
import numpy as np
import pandas as pd
import pytest
import sklearn.calibration
import sklearn.ensemble
import sklearn.feature_extraction.text as sktext
import sklearn.frozen
import sklearn.model_selection
import sklearn.multiclass
import sklearn.naive_bayes
import sklearn.pipeline
from scipy import sparse

from nupyml.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from nupyml.calibration import CalibratedClassifierCV
from nupyml.discriminant import LinearDiscriminantAnalysis
from nupyml.ensemble import (AdaBoostClassifier, BaggingClassifier, BaggingRegressor, RandomForestClassifier,
                             StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor)
from nupyml.evolutionary import GASearchCV
from nupyml.feature_extraction import TfidfVectorizer
from nupyml.linear_model import LogisticRegression, Ridge
from nupyml.model_selection import (BOHBSearchCV, GridSearchCV, HalvingGridSearchCV, HyperbandSearchCV,
                                    KFold, RandomizedSearchCV, TPESearchCV, cross_val_predict,
                                    cross_val_score, learning_curve, validation_curve)
from nupyml.multiclass import (ClassifierChain, MultiOutputClassifier, MultiOutputRegressor,
                               OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier)
from nupyml.multilabel import BinaryRelevance, LabelPowerset, RAkEL
from nupyml.naive_bayes import GaussianNB, MultinomialNB
from nupyml.neighbors import KNeighborsClassifier
from nupyml.pipeline import FeatureUnion, Pipeline
from nupyml.semi_supervised import SelfTrainingClassifier
from nupyml.svm import SVC, LinearSVC
from nupyml.tree import DecisionTreeClassifier
from nupyml.utils import _index
from test_sparse_arrays import ONE_ROW, assert_array32, matrix_warnings_fail

WORDS = {"luz": "liga desliga a luz da sala cozinha".split(),
         "music": "play stop the next song please now".split(),
         "time": "كم الساعة الآن من فضلك اليوم غدا".split()}
rng = np.random.RandomState(0)
Y = np.array(sorted(WORDS) * 20)
TEXTS = [" ".join([*rng.choice(WORDS[label], 3), rng.choice(sum(WORDS.values(), []))]) for label in Y]
TABLE = sparse.csr_array(sktext.TfidfVectorizer().fit_transform(TEXTS))
LABELS = np.column_stack([Y == "luz", Y == "music"]).astype(int)
LENGTHS = np.array([len(t) for t in TEXTS], dtype=float)


def text_model(final=None, **options):
    return Pipeline([("v", TfidfVectorizer(**options)), ("c", final or LogisticRegression())])


KINDS = {"list": list, "object": lambda t: np.array(t, dtype=object), "str": np.array, "series": pd.Series}
kinds = pytest.mark.parametrize("kind", KINDS)

ENSEMBLES = {
    "calibrated": lambda m: CalibratedClassifierCV(m, cv=3),
    "isotonic": lambda m: CalibratedClassifierCV(m, method="isotonic", cv=3),
    "voting-hard": lambda m: VotingClassifier([("a", m), ("b", m)]),
    "voting-soft": lambda m: VotingClassifier([("a", m), ("b", m)], voting="soft"),
    "stacking": lambda m: StackingClassifier([("a", m), ("b", m)], cv=3),
    "bagging": lambda m: BaggingClassifier(m, n_estimators=4, random_state=0),
    "one-vs-rest": OneVsRestClassifier,
    "one-vs-one": OneVsOneClassifier,
    "output-code": lambda m: OutputCodeClassifier(m, code_size=3, random_state=0),
}
SEARCHES = {
    "grid": lambda m: GridSearchCV(m, {"c__C": [0.1, 10.0]}, cv=3),
    "random": lambda m: RandomizedSearchCV(m, {"c__C": [0.1, 10.0]}, n_iter=2, cv=3, random_state=0),
    "halving": lambda m: HalvingGridSearchCV(m, {"c__C": [0.1, 1.0, 10.0]}, cv=3, random_state=0),
    "hyperband": lambda m: HyperbandSearchCV(m, {"c__C": [0.1, 10.0]}, cv=3, random_state=0),
    "bohb": lambda m: BOHBSearchCV(m, {"c__C": (0.1, 10.0)}, cv=3, random_state=0),
    "tpe": lambda m: TPESearchCV(m, {"c__C": (0.1, 10.0)}, n_iter=6, cv=3, random_state=0),
    "ga": lambda m: GASearchCV(m, {"c__C": (0.1, 10.0)}, population_size=4, n_generations=2, random_state=0),
}
CLASSIFIERS = {**ENSEMBLES, **SEARCHES}


@kinds
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_a_text_pipeline_in_a_classifier(name, kind):
    X = KINDS[kind](TEXTS)
    model = CLASSIFIERS[name](text_model()).fit(X, Y)
    assert np.mean(model.predict(X) == Y) > 0.9
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        assert proba.shape == (len(Y), 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_csr_gives_the_result_of_the_dense_table(name):
    model, dense = CLASSIFIERS[name](Pipeline([("c", LogisticRegression())])), TABLE.toarray()
    expected = clone(model).fit(dense, Y)
    for X in (TABLE, TABLE.tocoo(), sparse.csr_matrix(TABLE)):
        got = clone(model).fit(X, Y)
        np.testing.assert_array_equal(got.predict(X), expected.predict(dense))
        if hasattr(got, "predict_proba"):
            np.testing.assert_allclose(got.predict_proba(X), expected.predict_proba(dense), atol=1e-6)


@kinds
@pytest.mark.parametrize("model", [
    MultiOutputClassifier(text_model()), BinaryRelevance(text_model()), LabelPowerset(text_model()),
    RAkEL(text_model(), labelset_size=2, random_state=0)], ids=lambda m: type(m).__name__)
def test_multi_label_wrappers_take_text(model, kind):
    X = KINDS[kind](TEXTS)
    assert np.mean(clone(model).fit(X, LABELS).predict(X) == LABELS) > 0.9


@kinds
@pytest.mark.parametrize("make, y", [
    (lambda m: VotingRegressor([("a", m)]), LENGTHS),
    (lambda m: StackingRegressor([("a", m)], cv=3), LENGTHS),
    (lambda m: BaggingRegressor(m, random_state=0), LENGTHS),
    (MultiOutputRegressor, np.column_stack([LENGTHS, -LENGTHS])),
], ids=["voting", "stacking", "bagging", "multi-output"])
def test_regressors_take_text(make, y, kind):
    X = KINDS[kind](TEXTS)
    assert make(text_model(Ridge(alpha=0.1))).fit(X, y).score(X, y) > 0.5


@kinds
def test_self_training_takes_text(kind):
    X = KINDS[kind](TEXTS)
    target = np.unique(Y, return_inverse=True)[1]
    partly = np.where(np.arange(len(Y)) < 30, target, -1)
    model = SelfTrainingClassifier(text_model(), threshold=0.4).fit(X, partly)
    assert (model.transduction_ != -1).sum() > 30
    assert np.mean(model.predict(X) == target) > 0.9


# ---- against scikit-learn ---------------------------------------------------

CHARACTERS = {"analyzer": "char_wb", "ngram_range": (2, 3)}


def our_model():
    return text_model(MultinomialNB(), **CHARACTERS)


def reference_model():
    return sklearn.pipeline.Pipeline([("v", sktext.TfidfVectorizer(**CHARACTERS)),
                                      ("c", sklearn.naive_bayes.MultinomialNB())])


FOLDS = list(sklearn.model_selection.StratifiedKFold(3).split(TEXTS, Y))


def test_folds_of_text_equal_scikit_learn():
    reference = sklearn.model_selection.KFold(4).split(TEXTS)
    for ours, expected in zip(KFold(4).split(TEXTS), reference, strict=True):
        np.testing.assert_array_equal(ours[0], expected[0])
        np.testing.assert_array_equal(ours[1], expected[1])


def test_scores_and_curves_equal_scikit_learn():
    reference = sklearn.model_selection
    np.testing.assert_allclose(cross_val_score(our_model(), TEXTS, Y, cv=FOLDS),
                               reference.cross_val_score(reference_model(), TEXTS, Y, cv=FOLDS))
    np.testing.assert_array_equal(cross_val_predict(our_model(), TEXTS, Y, cv=FOLDS),
                                  reference.cross_val_predict(reference_model(), TEXTS, Y, cv=FOLDS))
    ours = learning_curve(our_model(), TEXTS, Y, cv=FOLDS, train_sizes=[20, 40])
    expected = reference.learning_curve(reference_model(), TEXTS, Y, cv=FOLDS, train_sizes=[20, 40])
    for a, b in zip(ours, expected, strict=True):
        np.testing.assert_allclose(a, b)
    ours = validation_curve(our_model(), TEXTS, Y, "c__alpha", [0.1, 1.0], cv=FOLDS)
    expected = reference.validation_curve(reference_model(), TEXTS, Y, param_name="c__alpha",
                                          param_range=[0.1, 1.0], cv=FOLDS)
    for a, b in zip(ours, expected, strict=True):
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("ours, reference, atol", [
    (lambda m: VotingClassifier([("a", m), ("b", m)], voting="soft"),
     lambda m: sklearn.ensemble.VotingClassifier([("a", m), ("b", m)], voting="soft"), 1e-10),
    (OneVsRestClassifier, sklearn.multiclass.OneVsRestClassifier, 1e-10),
    # isotonic: for "sigmoid", scikit-learn 1.10 takes the logit of a probability first
    (lambda m: CalibratedClassifierCV(m, method="isotonic", cv=FOLDS),
     lambda m: sklearn.calibration.CalibratedClassifierCV(m, method="isotonic", cv=FOLDS), 1e-10),
    # the final estimator is an iterative solver
    (lambda m: StackingClassifier([("a", m)], cv=FOLDS),
     lambda m: sklearn.ensemble.StackingClassifier([("a", m)], cv=FOLDS), 2e-3),
], ids=["voting", "one-vs-rest", "calibrated", "stacking"])
def test_probabilities_equal_scikit_learn(ours, reference, atol):
    got = ours(our_model()).fit(TEXTS, Y).predict_proba(TEXTS)
    expected = reference(reference_model()).fit(TEXTS, Y).predict_proba(TEXTS)
    np.testing.assert_allclose(got, expected, atol=atol)


# ---- one call of each inner model for a prediction --------------------------

CALLS = []


class CountedVectorizer(TfidfVectorizer):
    def transform(self, raw_documents):
        CALLS.append(len(raw_documents))
        return super().transform(raw_documents)


@pytest.mark.parametrize("final", [LogisticRegression(), MultinomialNB()], ids=["scores", "probabilities"])
@pytest.mark.parametrize("name", ENSEMBLES)
def test_a_prediction_transforms_the_text_once_for_each_inner_model(name, final):
    model = ENSEMBLES[name](Pipeline([("v", CountedVectorizer()), ("c", final)])).fit(TEXTS, Y)
    n_inner = {"calibrated": 3, "isotonic": 3, "voting-hard": 2, "voting-soft": 2, "stacking": 2,
               "bagging": 4, "one-vs-rest": 3, "one-vs-one": 3, "output-code": 9}[name]
    CALLS.clear()
    model.predict(["liga a luz"])
    assert CALLS == [1] * n_inner


@pytest.mark.parametrize("inner", [
    LogisticRegression(), MultinomialNB(), LinearSVC(), SVC(), KNeighborsClassifier(4),
    DecisionTreeClassifier(max_depth=2), AdaBoostClassifier(n_estimators=5),
    RandomForestClassifier(n_estimators=6, random_state=0), LinearDiscriminantAnalysis()],
    ids=lambda m: type(m).__name__)
def test_one_vs_one_votes_with_the_prediction_of_the_inner_model(inner):
    X = np.abs(np.random.RandomState(1).normal(size=(90, 4)).round(1))
    y = np.random.RandomState(2).randint(0, 4, 90)
    model = OneVsOneClassifier(inner).fit(X, y)
    votes = np.zeros((90, 4))
    for (a, b), est in model.estimators_.items():
        votes[np.arange(90), np.where(est.predict(X) == 1, b, a)] += 1
    # the confidence part of the score is below 1/3
    np.testing.assert_array_equal(model.decision_function(X).round(), votes)


class Threshold(BaseEstimator, ClassifierMixin):
    """The score is the first column; a score of 0 is the first class, as in the linear models."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return X[:, 0]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


def test_one_vs_one_gives_a_score_of_zero_to_the_first_class():
    model = OneVsOneClassifier(Threshold()).fit(np.zeros((3, 1)), [0, 1, 2])
    np.testing.assert_array_equal(model.decision_function([[0.0]]), [[2.0, 1.0, 0.0]])


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_array_input_builds_no_matrix_and_one_sparse_row_is_refused(name):
    make = CLASSIFIERS[name]
    with matrix_warnings_fail():
        model = make(Pipeline([("c", LogisticRegression())])).fit(TABLE, Y)
        model.predict(TABLE)
    with pytest.raises(ValueError, match=ONE_ROW):
        model.predict(TABLE[0])
    assert model.predict(TABLE[[0]]).tolist() == model.predict(TABLE)[:1].tolist()


# ---- feature unions -----------------------------------------------------------

class TextLength(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([[len(t)] for t in X], dtype=float)


@kinds
@pytest.mark.parametrize("dense_block", [False, True])
def test_feature_union_of_text_equals_scikit_learn(kind, dense_block):
    X = KINDS[kind](TEXTS)
    ours = [("w", TfidfVectorizer()), ("c", TfidfVectorizer(**CHARACTERS))]
    reference = [("w", sktext.TfidfVectorizer()), ("c", sktext.TfidfVectorizer(**CHARACTERS))]
    if dense_block:
        ours.append(("n", TextLength()))
        reference.append(("n", TextLength()))
    got = FeatureUnion(ours).fit_transform(X)
    assert_array32(got)
    np.testing.assert_allclose(got.toarray(),
                               sklearn.pipeline.FeatureUnion(reference).fit_transform(X).toarray(), atol=1e-14)


def test_a_feature_union_of_text_in_a_calibrated_pipeline():
    union = FeatureUnion([("w", TfidfVectorizer()), ("c", TfidfVectorizer(**CHARACTERS))])
    model = CalibratedClassifierCV(Pipeline([("u", union), ("c", LogisticRegression())]), cv=3).fit(TEXTS, Y)
    assert np.mean(model.predict(TEXTS) == Y) > 0.9


# ---- a pipeline whose last step has no decision_function --------------------

def test_a_pipeline_has_the_scores_of_its_last_step():
    assert not hasattr(our_model(), "decision_function")
    assert not hasattr(our_model(), "classes_")
    with pytest.raises(RuntimeError, match="not fitted"):
        text_model().decision_function(TEXTS)
    model = text_model().fit(TEXTS, Y)
    assert model.classes_.tolist() == ["luz", "music", "time"]
    np.testing.assert_array_equal(model.decision_function(TEXTS),
                                  model["c"].decision_function(model["v"].transform(TEXTS)))


def test_a_pipeline_transforms_only_when_its_last_step_does():
    assert not hasattr(text_model(), "transform")
    vectorizer = Pipeline([("v", TfidfVectorizer())]).fit(TEXTS)
    expected = TfidfVectorizer().fit(TEXTS).transform(TEXTS).toarray()
    np.testing.assert_array_equal(vectorizer.transform(TEXTS).toarray(), expected)
    skipped = Pipeline([("v", TfidfVectorizer()), ("last", "passthrough")]).fit(TEXTS)
    np.testing.assert_array_equal(skipped.transform(TEXTS).toarray(), expected)


def test_an_empty_pipeline_has_no_attribute_of_a_last_step():
    empty = Pipeline([])
    assert not any(hasattr(empty, name) for name in ("classes_", "decision_function", "transform"))


def test_one_vs_rest_of_text_with_one_class():
    model = OneVsRestClassifier(text_model()).fit(TEXTS[:3], ["luz"] * 3)
    assert model.predict(TEXTS[:2]).tolist() == ["luz"] * 2
    np.testing.assert_array_equal(model.predict_proba(TEXTS[:2]), np.ones((2, 1)))


@pytest.mark.parametrize("name", ["calibrated", "one-vs-rest", "one-vs-one", "output-code"])
def test_a_pipeline_that_ends_in_naive_bayes(name):
    assert np.mean(ENSEMBLES[name](our_model()).fit(TEXTS, Y).predict(TEXTS) == Y) > 0.9


# ---- messages ---------------------------------------------------------------

@pytest.mark.parametrize("name", ENSEMBLES)
def test_a_length_mismatch_names_both_lengths(name):
    with pytest.raises(ValueError, match=r"inconsistent numbers of samples: \[60, 59\]"):
        ENSEMBLES[name](text_model()).fit(TEXTS, Y[:-1])
    with pytest.raises(ValueError, match="Expected one row for each sample, got 'turn on'"):
        ENSEMBLES[name](text_model()).fit("turn on", ["a"])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ENSEMBLES)
def test_the_inner_estimator_refuses_bad_numbers(name, bad):
    X = TABLE.toarray()
    model = ENSEMBLES[name](LogisticRegression()).fit(X, Y)
    X[:, 0] = bad
    with pytest.raises(ValueError, match="NaN or infinity"):
        model.predict(X)
    with pytest.raises(ValueError, match="NaN or infinity"):
        model.fit(X, Y)
    with pytest.raises(ValueError, match="Expected 2D array, got 1D"):
        model.fit(X[:, 1], Y)


@kinds
def test_passthrough_refuses_text(kind):
    model = StackingClassifier([("a", Pipeline([("v", CountedVectorizer()), ("c", MultinomialNB())]))],
                               cv=3, passthrough=True)
    CALLS.clear()
    with pytest.raises(ValueError, match="use passthrough=False for text"):
        model.fit(KINDS[kind](TEXTS), Y)
    assert CALLS == []      # no prediction, so no fold was fitted


@pytest.mark.parametrize("name", ["pipeline", "union", *CLASSIFIERS])
def test_one_string_is_not_a_list_of_texts(name):
    union = Pipeline([("u", FeatureUnion([("w", TfidfVectorizer())])), ("c", LogisticRegression())])
    make = {"pipeline": lambda m: m, "union": lambda m: union, **CLASSIFIERS}[name]
    model = make(text_model()).fit(TEXTS, Y)
    with pytest.raises(ValueError, match="got the string 'turn on'|got 'turn on'"):
        model.predict("turn on")
    with pytest.raises(ValueError, match="string|got 'turn on'|inconsistent"):
        make(text_model()).fit("turn on", ["a", "b", "a", "b", "a", "b", "a"])


class FloatTarget(Ridge):
    def fit(self, X, y):
        assert y.dtype == np.float64
        return super().fit(X, y)


def test_a_stacking_regressor_gives_a_float_target():
    y = np.arange(60)
    model = StackingRegressor([("a", FloatTarget())], final_estimator=FloatTarget(), cv=3).fit(TABLE.toarray(), y)
    assert model.predict(TABLE.toarray()).shape == (60,)


# ---- sample weights ---------------------------------------------------------

WEIGHTS = np.random.RandomState(3).choice([0.0, 0.5, 1.0, 4.0], 60)


@pytest.mark.parametrize("cv", ["prefit", FOLDS], ids=["prefit", "folds"])
def test_calibration_with_weights_equals_scikit_learn(cv):
    X = TABLE.toarray()
    ours, reference = MultinomialNB(), sklearn.naive_bayes.MultinomialNB()
    if cv == "prefit":
        reference = sklearn.frozen.FrozenEstimator(reference.fit(X, Y))
        got = CalibratedClassifierCV(ours.fit(X, Y), method="isotonic", cv=cv).fit(X, Y, sample_weight=WEIGHTS)
        expected = sklearn.calibration.CalibratedClassifierCV(
            reference, method="isotonic", ensemble=False).fit(X, Y, sample_weight=WEIGHTS)
    else:
        got = CalibratedClassifierCV(ours, method="isotonic", cv=cv).fit(X, Y, sample_weight=WEIGHTS)
        expected = sklearn.calibration.CalibratedClassifierCV(
            reference, method="isotonic", cv=cv).fit(X, Y, sample_weight=WEIGHTS)
    np.testing.assert_allclose(got.predict_proba(X), expected.predict_proba(X), atol=1e-10)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_an_integer_weight_is_a_repeated_row(method):
    X, times = TABLE.toarray(), np.random.RandomState(4).randint(0, 4, 60)
    repeated = np.repeat(np.arange(60), times)
    inner = MultinomialNB().fit(X, Y)
    got = CalibratedClassifierCV(inner, method=method, cv="prefit").fit(X, Y, sample_weight=times)
    expected = CalibratedClassifierCV(inner, method=method, cv="prefit").fit(X[repeated], Y[repeated])
    np.testing.assert_allclose(got.predict_proba(X), expected.predict_proba(X), atol=1e-5)


@pytest.mark.parametrize("make, y", [
    (lambda m: BaggingClassifier(m, random_state=0), Y), (lambda m: CalibratedClassifierCV(m, cv=3), Y),
    (lambda m: BaggingRegressor(m, random_state=0), LENGTHS)], ids=["bagging", "calibrated", "regressor"])
def test_weights_that_the_inner_model_cannot_use_raise(make, y):
    with pytest.raises(ValueError, match="Pipeline.fit takes no sample_weight"):
        make(text_model(Ridge() if y is LENGTHS else None)).fit(TEXTS, y, sample_weight=WEIGHTS)
    with pytest.raises(ValueError, match="sample_weight has 61 values for 60 samples"):
        make(MultinomialNB()).fit(TABLE, y, sample_weight=np.ones(61))


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_a_calibration_with_no_weight_raises(method):
    w = np.ones(60)
    w[FOLDS[1][1]] = 0.0
    with pytest.raises(ValueError, match="no sample_weight in test fold 1 is above 0, so there is no row to calibrate on"):
        CalibratedClassifierCV(MultinomialNB(), method=method, cv=FOLDS).fit(TABLE, Y, sample_weight=w)
    fitted = MultinomialNB().fit(TABLE, Y)
    with pytest.raises(ValueError, match="no sample_weight in the data is above 0"):
        CalibratedClassifierCV(fitted, method=method, cv="prefit").fit(TABLE, Y, sample_weight=np.zeros(60))


@pytest.mark.parametrize("sizes, expected", [
    ([4, 4], [[0.64436167, 0.35563833], [0.63235249, 0.36764751], [0.64436438, 0.35563562], [0.64436388, 0.35563612],
              [0.36666745, 0.63333255], [0.36671608, 0.63328392], [0.36671167, 0.63328833], [0.36666745, 0.63333255]]),
    ([2, 3, 3], [[0.3017497, 0.33896632, 0.35928398], [0.33790001, 0.33462238, 0.32747761],
                 [0.29908839, 0.34929265, 0.35161896], [0.31039986, 0.39453922, 0.29506092],
                 [0.2990554, 0.34905093, 0.35189367], [0.30994787, 0.3167139, 0.37333824],
                 [0.29863067, 0.27144929, 0.42992004], [0.30993209, 0.31666235, 0.37340556]]),
], ids=["two-classes", "three-classes"])
def test_calibration_of_fewer_rows_in_a_class_than_folds(sizes, expected):
    """The last test folds are empty. The values are those of nupyml 4.1.5a2, which has no weight check."""
    t, y = np.arange(8), np.repeat(np.arange(len(sizes)), sizes)
    X = np.column_stack([y + 0.3 * np.sin(2.0 * t), np.cos(3.0 * t)])
    for options in ({}, {"sample_weight": np.ones(8)}):
        model = CalibratedClassifierCV(GaussianNB(), cv=5).fit(X, y, **options)
        np.testing.assert_allclose(model.predict_proba(X), expected, atol=1e-5)


class Rows(MultinomialNB):
    def fit(self, X, y, sample_weight=None):
        self.seen_ = X[:, 0], sample_weight
        return super().fit(X, y, sample_weight=sample_weight)


def test_bagging_gives_each_row_its_weight():
    X = np.column_stack([np.arange(60.0), TABLE.toarray()])
    model = BaggingClassifier(Rows(), n_estimators=3, random_state=0).fit(X, Y, sample_weight=WEIGHTS)
    for est in model.estimators_:
        rows, weights = est.seen_
        np.testing.assert_array_equal(weights, WEIGHTS[rows.astype(int)])


def test_passthrough_appends_a_sparse_table():
    model = StackingClassifier([("a", MultinomialNB())], cv=3, passthrough=True)
    expected = clone(model).fit(TABLE.toarray(), Y)
    got = clone(model).fit(TABLE, Y)
    for X in (TABLE, sparse.csr_matrix(TABLE)):
        assert_array32(got.transform(X))
    np.testing.assert_allclose(got.transform(TABLE).toarray(), expected.transform(TABLE.toarray()))
    np.testing.assert_allclose(got.predict_proba(TABLE), expected.predict_proba(TABLE.toarray()), atol=1e-6)


def test_a_classifier_chain_takes_csr_and_refuses_text():
    got = ClassifierChain(LogisticRegression()).fit(TABLE, LABELS).predict(TABLE)
    expected = ClassifierChain(LogisticRegression()).fit(TABLE.toarray(), LABELS).predict(TABLE.toarray())
    np.testing.assert_array_equal(got, expected)
    with pytest.raises(ValueError, match="could not convert string to float"):
        ClassifierChain(text_model()).fit(TEXTS, LABELS)


def test_a_list_of_texts_does_not_take_the_width_of_the_longest():
    rows = _index(["a", "b" * 1000], [0])
    assert rows.dtype == object and rows.tolist() == ["a"]
