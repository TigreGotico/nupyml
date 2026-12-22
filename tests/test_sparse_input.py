"""CSR input for the linear models, naive Bayes and the sequence taggers.

Each model fits once on a dense array and once on the CSR copy of the same
array. The dense fit is the reference: the fitted attributes and every
prediction method must agree to 1e-10. The class lists come from the
``__all__`` of each package, so a new class is in the check at once.
"""
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import naive_bayes as sk_nb

import nupyml.linear_model as lm
import nupyml.naive_bayes as nb
from nupyml.sequence import (HashedLinearTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron)

TOL = 1e-10
SPARSE_FORMATS = [sp.csr_matrix, sp.csr_array]
PREDICT_METHODS = ("predict", "predict_proba", "predict_log_proba",
                   "decision_function")

BINARY = {"Perceptron"}
CLASSIFIERS = {"LogisticRegression", "LogisticRegressionCV", "SGDClassifier",
               "RidgeClassifier"} | BINARY
POSITIVE_TARGET = {"PoissonRegressor", "GammaRegressor", "TweedieRegressor"}
MULTI_TARGET = {"MultiTaskLasso", "MultiTaskElasticNet"}
COUNT_FEATURES = {"MultinomialNB", "ComplementNB", "BernoulliNB", "CategoricalNB"}


def sparse_problem(n=60, d=8, seed=0):
    """A feature matrix with about 60 % zeros and one target of each kind."""
    rng = np.random.RandomState(seed)
    X = rng.rand(n, d) * (rng.rand(n, d) < 0.4) * 3
    score = X @ rng.randn(d)
    targets = {
        "regression": score + 0.1 * rng.randn(n),
        "positive": np.exp(0.2 * score) + 0.1,
        "multi": np.column_stack([score, -score + 0.1 * rng.randn(n)]),
        "binary": (score > np.median(score)).astype(int),
        "classes": np.digitize(score, np.quantile(score, [1 / 3, 2 / 3])),
    }
    return X, targets


def case(name):
    X, targets = sparse_problem()
    if name in COUNT_FEATURES:
        return np.floor(X), targets["classes"]
    if name in BINARY:
        return X, targets["binary"]
    if name in CLASSIFIERS or name in nb.__all__:
        return X, targets["classes"]
    if name in POSITIVE_TARGET:
        return X, targets["positive"]
    if name in MULTI_TARGET:
        return X, targets["multi"]
    return X, targets["regression"]


def make(cls):
    params = cls().get_params()
    return cls(random_state=0) if "random_state" in params else cls()


def fitted_arrays(model):
    """Every float array that ``fit`` learned (the names that end in ``_``)."""
    out = {}
    for name, value in vars(model).items():
        if name.endswith("_") and not name.startswith("_"):
            value = np.asarray(value)
            if value.dtype.kind == "f":
                out[name] = value
    return out


def differences(dense_model, sparse_model, X_dense, X_sparse):
    """Largest absolute difference of each fitted array and each prediction."""
    dense_arrays = fitted_arrays(dense_model)
    sparse_arrays = fitted_arrays(sparse_model)
    assert dense_arrays.keys() == sparse_arrays.keys()
    out = {name: float(np.max(np.abs(sparse_arrays[name] - value), initial=0.0))
           for name, value in dense_arrays.items()}
    methods = [m for m in PREDICT_METHODS if hasattr(dense_model, m)]
    assert methods
    for method in methods:
        expected = getattr(dense_model, method)(X_dense)
        got = getattr(sparse_model, method)(X_sparse)
        assert isinstance(got, np.ndarray), method
        assert got.shape == expected.shape, method
        out[method] = float(np.max(np.abs(got - expected)))
    return out


def assert_same_model(dense_model, sparse_model, X_dense, X_sparse):
    found = differences(dense_model, sparse_model, X_dense, X_sparse)
    assert max(found.values()) <= TOL, found


ESTIMATORS = ([getattr(lm, name) for name in lm.__all__]
              + [getattr(nb, name) for name in nb.__all__])


def fit_both(cls, to_sparse):
    """Differences between a fit on the dense case and a fit on its CSR copy."""
    X, y = case(cls.__name__)
    X_sparse = to_sparse(X)
    dense_model = make(cls).fit(X, y)
    sparse_model = make(cls).fit(X_sparse, y)
    return differences(dense_model, sparse_model, X, X_sparse)


@pytest.mark.parametrize("to_sparse", SPARSE_FORMATS)
@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_fit_on_csr_equals_fit_on_the_dense_copy(cls, to_sparse):
    found = fit_both(cls, to_sparse)
    assert max(found.values()) <= TOL, found


PARTIAL_FIT = [lm.SGDClassifier, lm.SGDRegressor, nb.GaussianNB,
               nb.MultinomialNB, nb.ComplementNB, nb.BernoulliNB]


@pytest.mark.parametrize("cls", PARTIAL_FIT, ids=lambda c: c.__name__)
def test_partial_fit_on_csr_equals_partial_fit_on_the_dense_copy(cls):
    X, y = case(cls.__name__)
    is_classifier = cls is not lm.SGDRegressor
    kwargs = {"classes": np.unique(y)} if is_classifier else {}
    dense_model, sparse_model = make(cls), make(cls)
    for rows in np.array_split(np.arange(len(X)), 3):
        dense_model.partial_fit(X[rows], y[rows], **kwargs)
        sparse_model.partial_fit(sp.csr_matrix(X[rows]), y[rows], **kwargs)
    assert_same_model(dense_model, sparse_model, X, sp.csr_matrix(X))


@pytest.mark.parametrize("binarize", [0.5, None, -1.0])
def test_bernoulli_binarize_on_csr_equals_dense(binarize):
    X, y = case("BernoulliNB")
    if binarize is None:            # the model then reads X as 0 or 1 already
        X = (X > 0).astype(float)
    dense_model = nb.BernoulliNB(binarize=binarize).fit(X, y)
    sparse_model = nb.BernoulliNB(binarize=binarize).fit(sp.csr_matrix(X), y)
    assert_same_model(dense_model, sparse_model, X, sp.csr_matrix(X))


@pytest.mark.parametrize("value,binarize", [(1.0, 0.0), (0.4, 0.5)])
def test_bernoulli_on_csr_with_duplicate_entries_equals_dense(value, binarize):
    # every cell of the first column is stored twice
    data = [value, value, 1.0, value, value]
    X = sp.csr_matrix((data, [0, 0, 1, 0, 0], [0, 3, 5]), shape=(2, 2))
    dense = X.toarray()
    model = nb.BernoulliNB(binarize=binarize).fit(X, [0, 1])
    expected = sk_nb.BernoulliNB(binarize=binarize).fit(dense, [0, 1])
    np.testing.assert_allclose(model.feature_log_prob_,
                               expected.feature_log_prob_, atol=TOL)
    np.testing.assert_allclose(model.predict_proba(X),
                               expected.predict_proba(dense), atol=TOL)
    np.testing.assert_array_equal(X.data, data)


@pytest.mark.parametrize("cls", [sk_nb.MultinomialNB, sk_nb.ComplementNB,
                                 sk_nb.BernoulliNB], ids=lambda c: c.__name__)
def test_discrete_naive_bayes_on_csr_matches_scikit_learn(cls):
    X, y = case(cls.__name__)
    X_sparse = sp.csr_matrix(X)
    ours = getattr(nb, cls.__name__)().fit(X_sparse, y)
    theirs = cls().fit(X_sparse, y)
    np.testing.assert_allclose(ours.predict_log_proba(X_sparse),
                               theirs.predict_log_proba(X_sparse), atol=1e-9)


# The fits that work only with products of X, so they keep a CSR matrix
# sparse; the other fits make a dense copy first. The parameters keep the
# test short. A dense copy of the matrix in the test takes 80 MB.
SPARSE_SOLVERS = {
    "LogisticRegression": {"max_iter": 20},
    "LogisticRegressionCV": {"Cs": 2, "cv": 2, "max_iter": 5},
    "SGDClassifier": {"max_iter": 2, "random_state": 0},
    "SGDRegressor": {"max_iter": 2, "random_state": 0},
    "MultinomialNB": {},
    "ComplementNB": {},
    "BernoulliNB": {},
}


def estimator_class(name):
    return getattr(lm, name) if name in lm.__all__ else getattr(nb, name)


@pytest.mark.parametrize("name", SPARSE_SOLVERS)
def test_sparse_solvers_never_build_the_dense_matrix(name):
    n, d = 200, 50_000
    X = sp.random(n, d, density=1e-3, format="csr", random_state=0)
    y = np.arange(n) % 2
    dense_bytes = n * d * 8
    tracemalloc.start()
    try:
        model = estimator_class(name)(**SPARSE_SOLVERS[name]).fit(X, y)
        model.predict(X)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < dense_bytes / 4, f"peak {peak} bytes"


def test_csr_input_with_nan_is_refused_like_dense_input():
    X, y = case("LogisticRegression")
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        lm.LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        lm.LogisticRegression().fit(sp.csr_matrix(X), y)


def float_sentences(seed=0):
    rng = np.random.RandomState(seed)
    X, y = [], []
    for _ in range(30):
        length = rng.randint(2, 7)
        X.append(rng.rand(length, 12) * (rng.rand(length, 12) < 0.25))
        y.append(rng.randint(0, 3, length))
    return X, y


TAGGERS = {
    "LinearChainCRF": lambda: LinearChainCRF(max_iter=20),
    "LinearChainCRF-adagrad": lambda: LinearChainCRF(
        solver="adagrad", max_iter=5, random_state=0),
    "StructuredPerceptron": lambda: StructuredPerceptron(max_iter=3,
                                                         random_state=0),
    "MEMM": lambda: MEMM(max_iter=20),
    "HashedLinearTagger": lambda: HashedLinearTagger(max_iter=20),
    "HashedLinearTagger-perceptron": lambda: HashedLinearTagger(
        loss="perceptron", max_iter=2, random_state=0),
}


def fit_tagger_both(name, to_sparse):
    """Differences between a tagger fit on dense sentences and on CSR copies."""
    X, y = float_sentences()
    X_sparse = [to_sparse(sentence) for sentence in X]
    dense_model = TAGGERS[name]().fit(X, y)
    sparse_model = TAGGERS[name]().fit(X_sparse, y)
    dense_arrays = fitted_arrays(dense_model)
    assert "weights_" in dense_arrays
    out = {key: float(np.max(np.abs(getattr(sparse_model, key) - value)))
           for key, value in dense_arrays.items()}
    got = np.concatenate(sparse_model.predict_scores(X_sparse))
    expected = np.concatenate(dense_model.predict_scores(X))
    out["predict_scores"] = float(np.max(np.abs(got - expected)))
    paths_equal = all(np.array_equal(a, b) for a, b in
                      zip(sparse_model.predict(X_sparse), dense_model.predict(X)))
    out["predict"] = 0.0 if paths_equal else np.inf
    return out


@pytest.mark.parametrize("to_sparse", SPARSE_FORMATS)
@pytest.mark.parametrize("name", TAGGERS)
def test_tagger_fit_on_csr_sentences_equals_fit_on_dense(name, to_sparse):
    found = fit_tagger_both(name, to_sparse)
    assert max(found.values()) <= TOL, found
