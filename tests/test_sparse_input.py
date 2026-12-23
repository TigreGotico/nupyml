"""CSR input for the linear models, naive Bayes and the sequence taggers.

Each model fits once on a dense array and once on the CSR copy of the same
array. The dense fit is the reference: the fitted attributes and every
prediction method must agree to 1e-10. The class lists come from the
``__all__`` of each package, so a new class is in the check at once.
"""
import copy
import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import datasets
from sklearn import linear_model as sk_linear
from sklearn import model_selection as sk_ms
from sklearn import naive_bayes as sk_nb
from sklearn.preprocessing import StandardScaler

import nupyml.linear_model as lm
import nupyml.model_selection as ms
import nupyml.naive_bayes as nb
from nupyml.explain import permutation_importance
from nupyml.sequence import (HashedLinearTagger, HMMTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron)

TOL = 1e-10
SPARSE_FORMATS = [sp.csr_matrix, sp.csr_array]
PREDICT_METHODS = ("predict", "predict_proba", "predict_log_proba",
                   "decision_function")

BINARY = {"Perceptron"}
CLASSIFIERS = {"LogisticRegression", "LogisticRegressionCV", "SGDClassifier",
               "RidgeClassifier", "NBSVMClassifier", "PassiveAggressiveClassifier",
               "AROWClassifier", "SCWClassifier", "WinnowClassifier"} | BINARY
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
        if not name.endswith("_") or name.startswith("_"):
            continue
        # a list may hold one array of its own size for each column
        items = ({f"{name}[{i}]": item for i, item in enumerate(value) if item is not None}
                 if isinstance(value, list) else {name: value})
        for key, item in items.items():
            item = np.asarray(item)
            if item.dtype.kind == "f":
                out[key] = item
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
    "PoissonRegressor": {"max_iter": 5},
    "GammaRegressor": {"max_iter": 5},
    "TweedieRegressor": {"max_iter": 5},
    "LinearSVR": {"max_iter": 2},
}


def estimator_class(name):
    return getattr(lm, name) if name in lm.__all__ else getattr(nb, name)


def traced_peak(work):
    tracemalloc.start()
    try:
        work()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("name", SPARSE_SOLVERS)
def test_sparse_solvers_never_build_the_dense_matrix(name):
    n, d = 200, 50_000
    X = sp.random(n, d, density=1e-3, format="csr", random_state=0)
    y = np.arange(n) % 2 + 1            # positive, for GammaRegressor
    model = estimator_class(name)(**SPARSE_SOLVERS[name])
    peak = traced_peak(lambda: model.fit(X, y).predict(X))
    assert peak < n * d * 8 / 2, f"peak {peak} bytes"


@pytest.mark.parametrize("cls", [lm.SGDClassifier, lm.SGDRegressor, nb.MultinomialNB,
                                 nb.ComplementNB, nb.BernoulliNB],
                         ids=lambda c: c.__name__)
def test_partial_fit_never_builds_the_dense_matrix(cls):
    n, d = 200, 50_000
    X = sp.random(n, d, density=1e-3, format="csr", random_state=0)
    y = np.arange(n) % 2
    kwargs = {} if cls is lm.SGDRegressor else {"classes": [0, 1]}
    peak = traced_peak(lambda: cls().partial_fit(X, y, **kwargs).predict(X))
    assert peak < n * d * 8 / 2, f"peak {peak} bytes"


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_csr_input_with_nan_or_infinity_is_refused_like_dense_input(value):
    X, y = case("LogisticRegression")
    X[0, 0] = value
    with pytest.raises(ValueError, match="NaN"):
        lm.LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        lm.LogisticRegression().fit(sp.csr_matrix(X), y)


# The models that iterate on products with X. A CSR product adds in another
# order than a dense product, so the two fits differ by rounding, and the
# solver can make the difference larger.
ITERATIVE = {
    "LogisticRegression": lambda: lm.LogisticRegression(),
    "LogisticRegressionCV": lambda: lm.LogisticRegressionCV(),
    "SGDClassifier-hinge": lambda: lm.SGDClassifier(random_state=0),
    "SGDClassifier-log": lambda: lm.SGDClassifier(loss="log", random_state=0),
    "SGDRegressor": lambda: lm.SGDRegressor(random_state=0),
    "PoissonRegressor": lambda: lm.PoissonRegressor(),
    "GammaRegressor": lambda: lm.GammaRegressor(),
    "TweedieRegressor": lambda: lm.TweedieRegressor(power=1.5, link="log"),
    "LinearSVR": lambda: lm.LinearSVR(),
}
# The models that count, and some that make a dense copy to fit.
OTHER = {
    "LinearRegression": lambda: lm.LinearRegression(),
    "Ridge": lambda: lm.Ridge(),
    "HuberRegressor": lambda: lm.HuberRegressor(),
    "RidgeClassifier": lambda: lm.RidgeClassifier(),
    "GaussianNB": lambda: nb.GaussianNB(),
    "MultinomialNB": lambda: nb.MultinomialNB(),
    "ComplementNB": lambda: nb.ComplementNB(),
    "BernoulliNB": lambda: nb.BernoulliNB(),
}
REGRESSORS = ("LinearRegression", "Ridge", "HuberRegressor", "PoissonRegressor",
              "GammaRegressor", "TweedieRegressor", "LinearSVR", "SGDRegressor")
NON_NEGATIVE = ("MultinomialNB", "ComplementNB")        # raw data only
DATA_SETS = {"iris": datasets.load_iris, "wine": datasets.load_wine,
             "breast_cancer": datasets.load_breast_cancer}
# With a weak penalty the loss is flat near its minimum: the coefficients of
# the two fits can be far apart while the probabilities stay close.
WEAK_PENALTY = {
    "LogisticRegression-C1e4": lambda: lm.LogisticRegression(C=1e4, max_iter=20_000),
}


def real_data_difference(name, data, scaled):
    """Dense fit against CSR fit of one model on a real data set."""
    X, y = DATA_SETS[data](return_X_y=True)
    if scaled:
        X = StandardScaler().fit_transform(X)
    if name in REGRESSORS:
        y = y + 1.0                     # a positive numeric target
    X_sparse = sp.csr_matrix(X)
    make_model = (ITERATIVE | WEAK_PENALTY | OTHER)[name]
    dense = make_model().fit(X, y)
    sparse = make_model().fit(X_sparse, y)
    fitted = [a for a in ("coef_", "theta_", "feature_log_prob_")
              if hasattr(dense, a)][0]
    out = {"fitted": float(np.max(np.abs(getattr(sparse, fitted)
                                         - getattr(dense, fitted))))}
    expected, got = dense.predict(X), sparse.predict(X_sparse)
    if name in REGRESSORS:
        out["predict"] = float(np.max(np.abs(got - expected)))
    else:
        out["labels_changed"] = int((got != expected).sum())
        if hasattr(dense, "predict_proba"):
            out["proba"] = float(np.max(np.abs(sparse.predict_proba(X_sparse)
                                               - dense.predict_proba(X))))
    return out


@pytest.mark.parametrize("data", DATA_SETS)
@pytest.mark.parametrize("name", ITERATIVE)
def test_iterative_fit_on_scaled_csr_data_is_close_to_dense(name, data):
    found = real_data_difference(name, data, scaled=True)
    assert max(found.values()) <= 1e-8, found


@pytest.mark.parametrize("data", DATA_SETS)
def test_weak_penalty_on_scaled_csr_data_gives_close_probabilities(data):
    found = real_data_difference("LogisticRegression-C1e4", data, scaled=True)
    assert found["proba"] <= 1e-2, found


@pytest.mark.parametrize("scaled", [False, True], ids=["raw", "scaled"])
@pytest.mark.parametrize("data", DATA_SETS)
@pytest.mark.parametrize("name", OTHER)
def test_counting_and_direct_fit_on_real_csr_data_equals_dense(name, data, scaled):
    if scaled and name in NON_NEGATIVE:
        pytest.skip("needs non-negative features")
    found = real_data_difference(name, data, scaled)
    assert max(found.values()) <= TOL, found


def test_logistic_regression_warns_when_it_stops_before_convergence():
    X, y = datasets.load_wine(return_X_y=True)
    with pytest.warns(UserWarning, match="did not converge in 200 iterations"):
        lm.LogisticRegression().fit(X, y)


def test_logistic_regression_is_silent_when_it_converges():
    X, y = datasets.load_wine(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lm.LogisticRegression().fit(StandardScaler().fit_transform(X), y)


def test_ridge_classifier_scores_of_dense_data_with_a_large_offset():
    rng = np.random.RandomState(0)
    X = rng.randn(40, 5) + 1.7e9
    y = (rng.rand(40) < 0.5).astype(int)
    model = lm.RidgeClassifier().fit(X, y)
    mean = [Fraction(m) for m in X.mean(axis=0)]
    coef = [Fraction(c) for c in model.coef_[0]]
    exact = [float(sum((Fraction(x) - m) * c for x, m, c in zip(row, mean, coef))
                   + Fraction(model.intercept_[0])) for row in X]
    np.testing.assert_allclose(model.decision_function(X), exact, rtol=0, atol=1e-12)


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


@pytest.mark.parametrize("to_sparse", SPARSE_FORMATS)
def test_hmm_tagger_refuses_sparse_sentences(to_sparse):
    X, y = float_sentences()
    with pytest.raises(TypeError, match="int id rows only"):
        HMMTagger().fit([to_sparse(sentence) for sentence in X], y)
    model = HMMTagger().fit([(sentence > 0).astype(int) for sentence in X], y)
    with pytest.raises(TypeError, match="int id rows only"):
        model.predict([to_sparse(sentence) for sentence in X])


@pytest.mark.parametrize("method", ["fit", "partial_fit"])
@pytest.mark.parametrize("to_input", [np.asarray] + SPARSE_FORMATS)
def test_sgd_regressor_raises_when_it_diverges(to_input, method):
    X, y = datasets.load_wine(return_X_y=True)
    model = lm.SGDRegressor(max_iter=100, random_state=0)
    with warnings.catch_warnings():     # the overflow itself
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="SGDRegressor diverged"):
            for _ in range(200 if method == "partial_fit" else 1):
                getattr(model, method)(to_input(X), y)


GROUPS = np.arange(12) % 4
SPLITTERS = {
    "KFold": lambda: ms.KFold(n_splits=3, shuffle=True, random_state=0),
    "StratifiedKFold": lambda: ms.StratifiedKFold(n_splits=3),
    "GroupKFold": lambda: ms.GroupKFold(n_splits=3),
    "StratifiedGroupKFold": lambda: ms.StratifiedGroupKFold(n_splits=3),
    "LeaveOneOut": lambda: ms.LeaveOneOut(),
    "LeavePOut": lambda: ms.LeavePOut(p=2),
    "ShuffleSplit": lambda: ms.ShuffleSplit(n_splits=3, random_state=0),
    "StratifiedShuffleSplit": lambda: ms.StratifiedShuffleSplit(
        n_splits=3, test_size=0.25, random_state=0),
    "TimeSeriesSplit": lambda: ms.TimeSeriesSplit(n_splits=3),
    "RepeatedKFold": lambda: ms.RepeatedKFold(n_splits=3, n_repeats=2,
                                              random_state=0),
    "RepeatedStratifiedKFold": lambda: ms.RepeatedStratifiedKFold(
        n_splits=3, n_repeats=2, random_state=0),
    "PredefinedSplit": lambda: ms.PredefinedSplit(GROUPS),
}


def folds(splitter, X):
    y = np.arange(12) % 2
    kwargs = {"groups": GROUPS} if "Group" in type(splitter).__name__ else {}
    found = [(train.tolist(), test.tolist())
             for train, test in splitter.split(X, y, **kwargs)]
    assert splitter.get_n_splits(X, y, **kwargs) == len(found)
    return found


@pytest.mark.parametrize("convert", SPARSE_FORMATS + [np.ndarray.tolist])
@pytest.mark.parametrize("name", SPLITTERS)
def test_folds_of_sparse_and_list_input_equal_folds_of_the_array(name, convert):
    X = np.arange(36.0).reshape(12, 3)
    assert folds(SPLITTERS[name](), convert(X)) == folds(SPLITTERS[name](), X)


@pytest.mark.parametrize("name", [n for n in SPLITTERS
                                  if "Group" not in n and n != "PredefinedSplit"])
def test_logistic_regression_cv_on_csr_equals_dense(name):
    X, y = case("LogisticRegression")
    X, y = X[:18], (y[:18] > 0).astype(int)
    params = {"Cs": 2, "cv": SPLITTERS[name](), "max_iter": 10}
    dense_model = lm.LogisticRegressionCV(**params).fit(X, y)
    params["cv"] = SPLITTERS[name]()
    sparse_model = lm.LogisticRegressionCV(**params).fit(sp.csr_matrix(X), y)
    assert_same_model(dense_model, sparse_model, X, sp.csr_matrix(X))


@pytest.mark.parametrize("to_sparse", SPARSE_FORMATS)
def test_train_test_split_of_sparse_input_equals_split_of_the_array(to_sparse):
    X = np.arange(36.0).reshape(12, 3)
    expected = ms.train_test_split(X, np.arange(12), random_state=0)
    got = ms.train_test_split(to_sparse(X), np.arange(12), random_state=0)
    np.testing.assert_array_equal(got[0].toarray(), expected[0])
    np.testing.assert_array_equal(got[1].toarray(), expected[1])
    np.testing.assert_array_equal(got[2], expected[2])
    np.testing.assert_array_equal(got[3], expected[3])


def model_selection_results(X, y):
    model = lm.LogisticRegression(max_iter=10)
    cv = ms.KFold(n_splits=3)
    search = ms.GridSearchCV(model, {"C": [0.1, 1.0]}, cv=cv).fit(X, y)
    random = ms.RandomizedSearchCV(model, {"C": [0.1, 1.0]}, n_iter=2, cv=cv,
                                   random_state=0).fit(X, y)
    halving = ms.HalvingGridSearchCV(model, {"C": [0.1, 1.0]}, cv=cv,
                                     random_state=0).fit(X, y)
    curve = ms.learning_curve(model, X, y, cv=cv)
    validation = ms.validation_curve(model, X, y, "C", [0.1, 1.0], cv=cv)
    return [ms.cross_val_score(model, X, y, cv=cv),
            ms.cross_val_predict(model, X, y, cv=cv),
            search.cv_results_["mean_test_score"],
            random.cv_results_["mean_test_score"],
            halving.cv_results_["mean_test_score"], *curve, *validation]


@pytest.mark.parametrize("to_sparse", SPARSE_FORMATS)
def test_scores_and_searches_on_sparse_input_equal_dense(to_sparse):
    X, y = case("LogisticRegression")
    for got, expected in zip(model_selection_results(to_sparse(X), y),
                             model_selection_results(X, y), strict=True):
        np.testing.assert_allclose(got, expected, atol=TOL)


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_predict_refuses_a_1d_sparse_array(cls):
    X, y = case(cls.__name__)
    model = make(cls).fit(X, y)
    with pytest.raises(ValueError, match="Expected 2D array"):
        model.predict(sp.coo_array(X[0]))


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_fit_refuses_a_1d_sparse_array(cls):
    X, y = case(cls.__name__)
    with pytest.raises(ValueError, match="Expected 2D array"):
        make(cls).fit(sp.coo_array(X[:, 0]), y)


ALL_FORMATS = [sp.coo_matrix, sp.coo_array, sp.dia_matrix, sp.dia_array, sp.bsr_matrix,
               sp.bsr_array, sp.csc_matrix, sp.lil_matrix, sp.dok_matrix]


@pytest.mark.parametrize("stratify", [False, True])
@pytest.mark.parametrize("to_sparse", ALL_FORMATS)
def test_train_test_split_of_each_sparse_format_gives_csr(to_sparse, stratify):
    X = np.arange(36.0).reshape(12, 3)
    y = np.arange(12) % 2
    kwargs = {"random_state": 0, "stratify": y if stratify else None}
    expected = ms.train_test_split(X, y, **kwargs)
    got = ms.train_test_split(to_sparse(X), y, **kwargs)
    for part, dense in zip(got[:2], expected[:2]):
        assert part.format == "csr"
        np.testing.assert_array_equal(part.toarray(), dense)
    theirs = sk_ms.train_test_split(to_sparse(X), y, **kwargs)
    assert theirs[0].format == got[0].format
    if not stratify:
        np.testing.assert_array_equal(theirs[0].toarray(), got[0].toarray())


@pytest.mark.parametrize("to_sparse", ALL_FORMATS)
def test_cross_validation_of_each_sparse_format_equals_scikit_learn(to_sparse):
    X, y = case("Ridge")
    X_sparse = to_sparse(X)
    cv, sk_cv = ms.KFold(n_splits=3), sk_ms.KFold(n_splits=3)
    np.testing.assert_allclose(
        ms.cross_val_score(lm.Ridge(), X_sparse, y, cv=cv),
        sk_ms.cross_val_score(sk_linear.Ridge(), X, y, cv=sk_cv), atol=1e-8)
    np.testing.assert_allclose(
        ms.cross_val_predict(lm.Ridge(), X_sparse, y, cv=cv),
        sk_ms.cross_val_predict(sk_linear.Ridge(), X, y, cv=sk_cv), atol=1e-8)


@pytest.mark.parametrize("to_sparse", SPARSE_FORMATS + [sp.coo_matrix])
def test_permutation_importance_names_the_accepted_format(to_sparse):
    X, y = case("Ridge")
    model = lm.Ridge().fit(X, y)
    with pytest.raises(TypeError, match="permutation_importance needs a dense array"):
        permutation_importance(model, to_sparse(X), y)
    with pytest.raises(TypeError, match="permutation_importance needs a dense array"):
        ms.permutation_importance(model, to_sparse(X), y)


def test_sgd_regressor_keeps_its_weights_when_partial_fit_raises():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3) * 20
    y = X @ [1.0, 2.0, 3.0]
    model = lm.SGDRegressor(learning_rate=1e-4)
    for _ in range(300):
        model.partial_fit(X, y)
    twin = copy.deepcopy(model)         # never sees the bad chunk
    with warnings.catch_warnings():     # the overflow itself
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="SGDRegressor diverged"):
            model.partial_fit(np.full((1, 3), 1e200), [0.0])
    np.testing.assert_array_equal(model.coef_, twin.coef_)
    assert model.intercept_ == twin.intercept_
    np.testing.assert_array_equal(model.partial_fit(X, y).coef_,
                                  twin.partial_fit(X, y).coef_)


@pytest.mark.parametrize("method", ["fit", "partial_fit"])
def test_sgd_regressor_is_not_fitted_when_its_first_fit_raises(method):
    model = lm.SGDRegressor(max_iter=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="SGDRegressor diverged"):
            getattr(model, method)(np.full((4, 3), 1e200), np.zeros(4) + 1e200)
    with pytest.raises(Exception, match="not fitted"):
        model.predict(np.ones((1, 3)))
