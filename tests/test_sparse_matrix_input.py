"""An old ``csr_matrix`` or ``csc_matrix`` gives the results of the sparse array.

``*`` and ``**`` are matrix products for the old classes, so the check of the
input makes a sparse array of them, on the same data.
"""
import inspect
import itertools
import re
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from nupyml.base import BaseEstimator, clone, get_tags
from nupyml.model_selection import (cross_val_predict, cross_val_score, learning_curve,
                                    validation_curve)
from nupyml.preprocessing import FunctionTransformer
from nupyml.registry import all_estimators
from nupyml.stats.comparison import five_by_two_cv
from nupyml.utils import check_array

from registry_cases import ARGUMENTS

METHODS = ("predict", "predict_proba", "decision_function", "transform",
           "score_samples", "kneighbors")
FORMATS = [(sp.csr_matrix, sp.csr_array), (sp.csc_matrix, sp.csc_array)]
# square, so that a matrix product in the place of an elementwise one gives no error
SIZE = 24
_RNG = np.random.RandomState(0)
X = np.floor(_RNG.rand(SIZE, SIZE) * 4) * (_RNG.rand(SIZE, SIZE) < 0.5)
TARGETS = [np.arange(SIZE) % 2, X @ np.arange(SIZE) + 1.0, None,
           np.column_stack([X.sum(axis=1), X[:, 0]]) + 1.0]


def make(name, cls):
    seed = {"random_state": 0} if "random_state" in inspect.signature(cls).parameters else {}
    return cls(**{**ARGUMENTS.get(name, {}), **seed})


TABLES = [(name, cls) for name, cls in all_estimators()
          if get_tags(make(name, cls))["input"] == "table"]


def outputs(name, cls, data, y):
    """What the fitted model gives for ``data``, or None when the fit refuses it."""
    np.random.seed(0)
    model = make(name, cls)
    try:
        model.fit(data) if y is None else model.fit(data, y)
    except Exception:
        return None
    out = {}
    for method in METHODS:
        if hasattr(model, method):
            try:
                out[method] = getattr(model, method)(data)
            except Exception as error:
                out[method] = type(error).__name__
    return out


def assert_same(got, expected, where):
    if isinstance(expected, (tuple, list)):
        assert len(got) == len(expected), where
        for a, b in zip(got, expected):
            assert_same(a, b, where)
    elif sp.issparse(expected):
        assert isinstance(got, sp.sparray), (where, type(got))
        np.testing.assert_allclose(got.toarray(), expected.toarray(), err_msg=where)
    elif isinstance(expected, str):
        assert got == expected, where
    else:
        assert type(got) is type(expected), (where, type(got))
        if np.asarray(expected).dtype.kind in "fiub":
            np.testing.assert_allclose(got, expected, atol=1e-8, err_msg=where)
        else:
            np.testing.assert_array_equal(got, expected, err_msg=where)


@pytest.mark.parametrize("matrix,array", FORMATS, ids=["csr", "csc"])
@pytest.mark.parametrize("name,cls", TABLES, ids=[n for n, _ in TABLES])
def test_a_sparse_matrix_gives_the_result_of_the_sparse_array(name, cls, matrix, array):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for y in TARGETS:
            expected = outputs(name, cls, array(X), y)
            got = outputs(name, cls, matrix(X), y)
            assert (got is None) == (expected is None), "one of the two forms is refused"
            if expected is not None:
                assert got.keys() == expected.keys()
                for method in expected:
                    assert_same(got[method], expected[method], method)
                return
    pytest.skip("takes no sparse input")


@pytest.mark.parametrize("form", [sp.csr_matrix, sp.csr_array])
def test_the_check_gives_a_sparse_array_on_the_same_data(form):
    given = form(X)
    checked = check_array(given, accept_sparse=True)
    assert type(checked) is sp.csr_array
    for part in ("data", "indices", "indptr"):
        assert np.shares_memory(getattr(checked, part), getattr(given, part)), part


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_function_transformer_squares_each_value_of_a_sparse_matrix(method):
    square = lambda values: values ** 2
    model = FunctionTransformer(func=square, inverse_func=square).fit(sp.csr_matrix(X))
    got = getattr(model, method)(sp.csr_matrix(X))
    assert isinstance(got, sp.sparray)
    np.testing.assert_array_equal(got.toarray(), X * X)


def test_splits_of_a_sparse_matrix_are_sparse_arrays():
    from nupyml.model_selection import train_test_split

    train, test = train_test_split(sp.csr_matrix(X), random_state=0)
    assert type(train) is sp.csr_array and type(test) is sp.csr_array

    seen = []

    def score(model, data, y):
        seen.append(type(data))
        return model.score(data, y) + 0.01 * len(seen)

    from nupyml.linear_model import Ridge
    five_by_two_cv(Ridge(), Ridge(alpha=10.0), sp.csr_matrix(X), TARGETS[1],
                          scoring=score, random_state=0)
    assert set(seen) == {sp.csr_array}


class Recorder(BaseEstimator):
    """An estimator of the user. It keeps the type of each table that it gets."""
    seen = []

    def __init__(self, role="estimator", kind="classifier", C=1.0):
        self.role = role
        self.kind = kind
        self.C = C

    @property
    def _estimator_type(self):
        return self.kind

    def _keep(self, method, X):
        Recorder.seen.append((self.role, method, type(X)))
        return X.shape[0]

    def fit(self, X, y=None, sample_weight=None):
        self._keep("fit", X)
        if y is not None and self.kind == "classifier":
            self.classes_ = np.unique(y)
        self.coef_ = np.arange(1.0, X.shape[1] + 1)
        return self

    def predict(self, X):
        n = self._keep("predict", X)
        if self.kind == "classifier":
            return self.classes_[np.arange(n) % len(self.classes_)]
        return np.arange(n) / n

    def predict_proba(self, X):
        n = self._keep("predict_proba", X)
        return np.full((n, len(self.classes_)), 1 / len(self.classes_))

    def score(self, X, y=None):
        self._keep("score", X)
        return 0.5

    def transform(self, X):
        self._keep("transform", X)
        return X


class Decider(Recorder):
    def decision_function(self, X):
        n = self._keep("decision_function", X)
        return np.linspace(-1, 1, n)


# a constructor argument with such a name holds an estimator of the user
ESTIMATOR_ARGUMENT = re.compile(
    r"^(?!n_|language_model$)(.*estimators?|.*_model|classifier|regressor|steps"
    r"|transformers|transformer_list)$")
WRAPPERS = [(name, cls, held) for name, cls in all_estimators()
            if (held := [p for p in inspect.signature(cls).parameters
                         if ESTIMATOR_ARGUMENT.match(p)])]
# the first step gets the object of the caller, in ``fit`` and in each later call
KEEPS_THE_TYPE = {"pipeline.FeatureUnion", "pipeline.Pipeline"}
DENSE = {"linear_model.RANSACRegressor"}
# these take no sparse table
NO_SPARSE = {
    "anomaly.FeatureBaggingDetector", "anomaly.SelectiveRejector", "anomaly.TrustScoreRejector",
    "causal.DoubleML", "causal.DoublyRobust", "causal.InversePropensityWeighting",
    "causal.PropensityMatching", "causal.RLearner", "causal.TLearner", "causal.XLearner",
    "cluster.ConsensusClustering", "ensemble.AdaBoostClassifier", "ensemble.AdaBoostRegressor",
    "ensemble.BayesianCommitteeMachine", "ensemble.BayesianModelAveraging",
    "ensemble.EnsembleSelectionClassifier", "ensemble.EnsembleSelectionRegressor",
    "ensemble.FeatureWeightedLinearStacking", "ensemble.KNORA",
    "ensemble.RandomSubspaceClassifier", "ensemble.RegressionViaClassification",
    "ensemble.SuperLearner", "evolutionary.GAFeatureSelector",
    "fairness.ExponentiatedGradientReduction", "fairness.ThresholdOptimizer",
    "feature_selection.Boruta", "feature_selection.RFE", "feature_selection.RFECV",
    "feature_selection.SequentialFeatureSelector", "feature_selection.StabilitySelection",
    "imbalance.EasyEnsemble", "impute.IterativeImputer", "inference.APS",
    "inference.ConformalClassifier", "inference.ConformalRegressor", "inference.DeepEnsemble",
    "inference.EnbPI", "inference.JackknifePlus", "inference.MondrianConformalRegressor",
    "inference.RAPS", "inference.VennAbersCalibrator", "multilabel.ClassifierChain",
    "pipeline.ColumnTransformer", "semi_supervised.CoTraining", "semi_supervised.PUClassifier",
    "semi_supervised.TriTraining",
}
NAMED = {"ensemble.StackingClassifier", "ensemble.StackingRegressor",
         "ensemble.VotingClassifier", "ensemble.VotingRegressor"}
# arguments that select another path to the estimator
PATHS = {"ensemble.StackingClassifier": [{"passthrough": True}],
         "ensemble.StackingRegressor": [{"passthrough": True}],
         "ensemble.VotingClassifier": [{"voting": "soft"}]}
CALLS = ("predict", "predict_proba", "predict_log_proba", "decision_function", "score_samples",
         "transform", "score", "effect")
# fewer columns than rows, so that RANSAC can draw a sample
NARROW = X[:, :6]
BINARY = np.arange(SIZE) % 2


def held_value(name, argument, recorder, kind):
    one = recorder(argument, kind)
    if argument == "steps":
        return [("first", recorder("first", "transformer")), ("last", recorder("last", kind))]
    if argument == "transformer_list":
        return [(n, recorder(n, "transformer")) for n in "ab"]
    if argument == "transformers":
        return [("a", recorder("a", "transformer"), list(range(NARROW.shape[1])))]
    if argument == "estimators":
        two = [one, recorder(argument, kind)]
        return list(zip("ab", two)) if name in NAMED else two
    if argument == "propensity_model":
        return recorder(argument, "classifier")
    return one


def call(method, table, y):
    """Call ``method`` with the table and each further argument that it names."""
    known = {"y": y, "Y": y, "outcome": y, "s": BINARY, "treatment": BINARY,
             "T": BINARY, "sensitive": BINARY}
    names = list(inspect.signature(method).parameters)[1:]
    return method(table, **{n: known[n] for n in names if n in known})


def types_seen(name, cls, held, recorder, extra, kind, y, table):
    """``(role, method, type)`` of each call to the estimators of the user, or
    None when the fit refuses this data."""
    Recorder.seen.clear()
    np.random.seed(0)
    arguments = {**ARGUMENTS.get(name, {}), **extra,
                 **{a: held_value(name, a, recorder, kind) for a in held}}
    if "random_state" in inspect.signature(cls).parameters:
        arguments["random_state"] = 0
    try:
        model = cls(**arguments)
        call(model.fit, table, y)
    except Exception:
        return None
    for method in CALLS:
        if hasattr(model, method):
            try:
                call(getattr(model, method), table, y)
            except Exception:  # the recorder has no true model; the calls that it got count
                pass
    return list(Recorder.seen)


@pytest.mark.parametrize("name,cls,held", WRAPPERS, ids=[w[0] for w in WRAPPERS])
def test_an_estimator_of_the_user_gets_one_type(name, cls, held):
    ran = False
    cases = [("classifier", BINARY), ("regressor", TARGETS[1]),
             ("classifier", TARGETS[3] % 2), ("regressor", TARGETS[3])]
    for recorder, extra in itertools.product([Recorder, Decider], [{}, *PATHS.get(name, [])]):
        for kind, y in cases:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seen = [types_seen(name, cls, held, recorder, extra, kind, y, form(NARROW))
                        for form in (sp.csr_matrix, sp.csr_array)]
            assert (seen[0] is None) == (seen[1] is None), "one of the two forms is refused"
            if not seen[0]:
                continue
            ran = True
            calls = [[(role, method) for role, method, _ in got] for got in seen]
            assert calls[0] == calls[1]
            for form, got in zip((sp.csr_matrix, sp.csr_array), seen):
                expected = (np.ndarray if name in DENSE else
                            form if name in KEEPS_THE_TYPE else sp.csr_array)
                for role in {role for role, _, _ in got}:
                    types = {t for r, _, t in got if r == role}
                    if role == "final_estimator":  # it gets the predictions of the others
                        assert len(types) == 1, got
                    else:
                        assert types == {expected}, got
    assert ran == (name not in NO_SPARSE)


@pytest.mark.parametrize("run", [
    cross_val_score, cross_val_predict,
    lambda model, data, y: learning_curve(model, data, y, train_sizes=[0.5, 1.0]),
    lambda model, data, y: validation_curve(model, data, y, "C", [1.0, 2.0]),
    lambda model, data, y: five_by_two_cv(model, clone(model), data, y,
                                          scoring=lambda m, d, t: m.score(d, t) + np.random.rand(),
                                          random_state=0),
], ids=["cross_val_score", "cross_val_predict", "learning_curve", "validation_curve",
        "five_by_two_cv"])
def test_a_function_gives_the_estimator_of_the_user_sparse_arrays(run):
    Recorder.seen.clear()
    run(Recorder(), sp.csr_matrix(X), BINARY)
    assert {t for _, _, t in Recorder.seen} == {sp.csr_array}


@pytest.mark.parametrize("name,kind", [("embed.HashEmbedding", "text"), ("text.HeLI", "text"),
                                       ("text.LangID", "text"), ("topic.BM25Plus", "tokens"),
                                       ("topic.QueryLikelihood", "tokens")])
def test_document_estimators_name_their_input(name, kind):
    assert get_tags(make(name, dict(all_estimators())[name]))["input"] == kind
