"""An old ``csr_matrix`` or ``csc_matrix`` gives the results of the sparse array.

``*`` and ``**`` are matrix products for the old classes, so the check of the
input makes a sparse array of them, on the same data.
"""
import inspect
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from nupyml.base import BaseEstimator, get_tags
from nupyml.ensemble import BaggingClassifier
from nupyml.model_selection import GridSearchCV, cross_val_score
from nupyml.preprocessing import FunctionTransformer
from nupyml.registry import all_estimators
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
    from nupyml.stats.comparison import five_by_two_cv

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
    """Keeps the types of the tables that it gets."""
    _estimator_type = "classifier"
    seen = set()

    def fit(self, X, y=None):
        self.seen.add(type(X))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        self.seen.add(type(X))
        return np.zeros(X.shape[0], dtype=int)

    def predict_proba(self, X):
        self.seen.add(type(X))
        return np.full((X.shape[0], len(self.classes_)), 1 / len(self.classes_))

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


@pytest.mark.parametrize("run", [
    lambda model, X, y: cross_val_score(model, X, y),
    lambda model, X, y: GridSearchCV(model, {}).fit(X, y).predict(X),
    lambda model, X, y: BaggingClassifier(model, n_estimators=2, random_state=0).fit(X, y).predict(X),
], ids=["cross_val_score", "GridSearchCV", "BaggingClassifier"])
def test_an_estimator_of_the_user_gets_only_sparse_arrays(run):
    Recorder.seen.clear()
    run(Recorder(), sp.csr_matrix(X), TARGETS[0])
    assert Recorder.seen == {sp.csr_array}


@pytest.mark.parametrize("name,kind", [("embed.HashEmbedding", "text"), ("text.HeLI", "text"),
                                       ("text.LangID", "text"), ("topic.BM25Plus", "tokens"),
                                       ("topic.QueryLikelihood", "tokens")])
def test_document_estimators_name_their_input(name, kind):
    assert get_tags(make(name, dict(all_estimators())[name]))["input"] == kind
