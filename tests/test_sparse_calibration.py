"""CSR input to ``CalibratedClassifierCV``, with raw string labels."""
import numpy as np
import pytest
import scipy.sparse as sp

from nupyml.calibration import CalibratedClassifierCV
from nupyml.linear_model import LogisticRegression
from nupyml.model_selection import GridSearchCV, StratifiedKFold
from nupyml.naive_bayes import GaussianNB, MultinomialNB
from nupyml.neighbors import KNeighborsClassifier
from nupyml.svm import SVC, LinearSVC
from nupyml.tree import DecisionTreeClassifier


def counts(sizes, d=40, seed=0):
    """Word counts: each class has words of its own. ``sizes`` gives its rows."""
    rng = np.random.RandomState(seed)
    y = np.repeat(list(sizes), list(sizes.values()))
    X = np.zeros((len(y), d))
    for i, c in enumerate(np.unique(y, return_inverse=True)[1]):
        np.add.at(X[i], np.r_[rng.randint(5 * c, 5 * c + 5, 3), rng.randint(d, size=4)], 1)
    order = rng.permutation(len(y))
    return X[order], y[order]


# "timer" has 4 rows for 5 folds, so one test fold has none
SIZES = {"weather": 60, "lights": 45, "timer": 4}


@pytest.mark.parametrize("to_sparse", [sp.csr_matrix, sp.csr_array, sp.csc_array])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
@pytest.mark.parametrize("base,atol", [(MultinomialNB(), 1e-12), (LinearSVC(tol=1e-8), 1e-4)],
                         ids=["MultinomialNB", "LinearSVC"])
def test_calibration_of_a_sparse_matrix_equals_the_dense_fit(base, atol, method, to_sparse):
    X, y = counts(SIZES)
    folds = [np.unique(y[test]).tolist() for _, test in StratifiedKFold(5).split(X, y)]
    assert ["lights", "weather"] in folds
    dense = CalibratedClassifierCV(base, method=method).fit(X, y)
    sparse = CalibratedClassifierCV(base, method=method).fit(to_sparse(X), y)
    assert sparse.classes_.tolist() == ["lights", "timer", "weather"]
    P = sparse.predict_proba(to_sparse(X))
    np.testing.assert_allclose(P.sum(axis=1), 1)
    np.testing.assert_allclose(P, dense.predict_proba(X), atol=atol)
    np.testing.assert_array_equal(sparse.predict(to_sparse(X)), dense.predict(X))
    assert (sparse.predict(to_sparse(X)) == y).mean() > 0.85


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_a_row_with_no_support_for_any_class_gets_equal_probabilities(to_input):
    class Scores(MultinomialNB):
        """Gives ``X`` itself as the scores."""

        def decision_function(self, X):
            return X.toarray() if sp.issparse(X) else X

    X = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    base = Scores().fit(X, list("abcabc"))
    model = CalibratedClassifierCV(base, method="isotonic", cv="prefit")
    model.fit(to_input(X), list("abcabc"))
    P = model.predict_proba(to_input(np.array([[0.0, 0, 0], [0, 1, 0]])))
    np.testing.assert_allclose(P, [[1 / 3, 1 / 3, 1 / 3], [0, 1, 0]])


def test_calibration_of_a_fitted_model_takes_a_sparse_matrix():
    X, y = counts(SIZES)
    base = LogisticRegression().fit(X, y)
    dense, sparse = (CalibratedClassifierCV(base, cv="prefit").fit(data, y)
                     for data in (X, sp.csr_array(X)))
    np.testing.assert_allclose(sparse.predict_proba(sp.csr_array(X)),
                               dense.predict_proba(X), atol=1e-8)


def test_the_folds_of_a_sparse_matrix_stay_sparse():
    seen = []

    class Recorder(MultinomialNB):
        def fit(self, X, y):
            seen.append(X)
            return super().fit(X, y)

    X, y = counts(SIZES)
    CalibratedClassifierCV(Recorder(), cv=3).fit(sp.csc_array(X), y)
    assert [part.format for part in seen] == ["csr"] * 3


def test_a_base_classifier_that_needs_dense_input_raises_its_own_error():
    X, y = counts(SIZES)
    with pytest.raises(TypeError, match="Sparse input is not supported"):
        CalibratedClassifierCV(SVC()).fit(sp.csr_array(X), y)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
@pytest.mark.parametrize("base", [MultinomialNB(), LinearSVC()], ids=["nb", "svc"])
def test_a_class_that_a_training_fold_lacks(base, to_input):
    """The one row of "alarm" is in a test fold, so that fold trains without it."""
    X, y = counts({"weather": 40, "lights": 40, "timer": 40, "alarm": 1})
    model = CalibratedClassifierCV(base, cv=3).fit(to_input(X), y)
    P = model.predict_proba(to_input(X))
    assert P.shape == (121, 4)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    known = y != "alarm"
    assert (model.predict(to_input(X))[known] == y[known]).mean() > 0.9
    # the two folds that know "alarm" and the one that does not agree on the others
    est, calibrators = next(pair for pair in model.calibrated_classifiers_
                            if len(pair[0].classes_) == 3)
    scores = model._scores(est, to_input(X))
    np.testing.assert_array_equal(scores[:, 0], 0)
    own = est.decision_function(to_input(X)) if hasattr(est, "decision_function") \
        else est.predict_proba(to_input(X))
    np.testing.assert_array_equal(scores[:, 1:], own)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
@pytest.mark.parametrize("rare", ["alarm", "weather"])      # the first class, or the second
@pytest.mark.parametrize("base", [
    MultinomialNB(), LogisticRegression(), KNeighborsClassifier(n_neighbors=3),
    GaussianNB(), DecisionTreeClassifier()], ids=lambda m: type(m).__name__)
def test_a_training_fold_with_one_of_two_classes(base, rare, method, to_input):
    if to_input is sp.csr_array and isinstance(base, (GaussianNB, DecisionTreeClassifier)):
        pytest.skip("needs a dense X")
    X, y = counts({rare: 1, "lights": 40})
    model = CalibratedClassifierCV(base, method=method, cv=3).fit(to_input(X), y)
    est, calibrators = next(pair for pair in model.calibrated_classifiers_
                            if len(pair[0].classes_) == 1)
    P = model.predict_proba(to_input(X))
    assert P.shape == (41, 2)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    assert (model.predict(to_input(X))[y == "lights"] == "lights").all()
    # the score of this fold is constant: all of its rows get the same probability
    model.calibrated_classifiers_ = [(est, calibrators)]
    P = model.predict_proba(to_input(X))
    np.testing.assert_allclose(P, P[:1].repeat(41, axis=0))
    size = next(len(test) for train, test in StratifiedKFold(3).split(X, y)
                if len(np.unique(y[train])) == 1)
    # isotonic gives the frequency in the test fold, 1 / size; Platt's targets shrink it
    hi, lo = 2 / 3, 1 / (size + 1)
    expected = 1 / size if method == "isotonic" else (hi + (size - 1) * lo) / size
    np.testing.assert_allclose(P[0, model.classes_.tolist().index(rare)], expected, atol=1e-4)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
@pytest.mark.parametrize("base", [MultinomialNB(), LinearSVC()], ids=["nb", "svc"])
def test_a_model_of_two_of_the_three_classes(base, method):
    """One score serves two classes: it rises for one of them and falls for the other."""
    X, y = counts({"alarm": 60, "lights": 60, "weather": 30})
    base.fit(X[y != "weather"], y[y != "weather"])
    model = CalibratedClassifierCV(base, method=method, cv="prefit").fit(X, y)
    P = model.predict_proba(X)
    assert P[y == "alarm", 0].mean() > P[y == "lights", 0].mean() + 0.3
    assert P[y == "lights", 1].mean() > P[y == "alarm", 1].mean() + 0.3
    est, calibrators = model.calibrated_classifiers_[0]
    scores = np.sort(model._scores(est, X))[[0, -1]]
    falls, rises = (calibrators[c].predict(scores) for c in (0, 1))
    assert falls[0] > falls[1] + 0.3 and rises[1] > rises[0] + 0.3
    if method == "isotonic":        # the direction is unknown, so a constant
        np.testing.assert_allclose(calibrators[2].predict([-3, 0.4, 3]), 0.2)


def test_a_model_of_one_of_three_classes():
    """One score of one class rises for that class."""
    class Alarm:
        classes_ = np.array(["alarm"])

        def decision_function(self, X):
            return X[:, :5].sum(axis=1)     # the words of "alarm"

    X, y = counts({"alarm": 60, "lights": 60, "weather": 60})
    base = Alarm()
    P = CalibratedClassifierCV(base, method="isotonic", cv="prefit").fit(X, y).predict_proba(X)
    assert P[y == "alarm", 0].mean() > P[y != "alarm", 0].mean() + 0.3


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_weights_of_a_model_of_two_of_the_three_classes(method):
    """An integer weight is a repeated row, also for a falling map and a constant one."""
    X, y = counts({"alarm": 60, "lights": 60, "weather": 30})
    base = MultinomialNB().fit(X[y != "weather"], y[y != "weather"])
    times = np.random.RandomState(0).randint(0, 4, len(y))
    model = CalibratedClassifierCV(base, method=method, cv="prefit")
    weighted = model.fit(X, y, sample_weight=times).predict_proba(X)
    again = np.repeat(np.arange(len(y)), times)
    repeated = model.fit(X[again], y[again]).predict_proba(X)
    np.testing.assert_allclose(weighted, repeated, atol=1e-5)
    if method == "isotonic":
        _, calibrators = model.calibrated_classifiers_[0]
        np.testing.assert_allclose(calibrators[2].predict([0.5]),
                                   times[y == "weather"].sum() / times.sum())


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_a_search_of_two_of_the_three_classes(method):
    X, y = counts({"alarm": 60, "lights": 60, "weather": 30})
    search = GridSearchCV(MultinomialNB(), {"alpha": [1.0]}, cv=3)
    search.fit(X[y != "weather"], y[y != "weather"])
    P, best = (CalibratedClassifierCV(model, method=method, cv="prefit").fit(X, y).predict_proba(X)
               for model in (search, search.best_estimator_))
    np.testing.assert_array_equal(P, best)
    assert P[y == "lights", 1].mean() > P[y == "alarm", 1].mean() + 0.3
    assert P[y == "alarm", 0].mean() > P[y == "lights", 0].mean() + 0.3


def test_a_search_of_three_of_the_four_classes():
    X, y = counts({"alarm": 40, "lights": 40, "timer": 40, "weather": 20})
    search = GridSearchCV(MultinomialNB(), {"alpha": [1.0]}, cv=3)
    search.fit(X[y != "lights"], y[y != "lights"])
    P, best = (CalibratedClassifierCV(model, cv="prefit").fit(X, y).predict_proba(X)
               for model in (search, search.best_estimator_))
    np.testing.assert_array_equal(P, best)


def test_a_model_without_classes():
    """Only its scores are known, so each isotonic map rises."""
    class Foreign:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    X, y = np.linspace(0, 1, 30)[:, None], np.repeat(list("abc"), 10)
    model = CalibratedClassifierCV(Foreign(), method="isotonic", cv="prefit").fit(X, y)
    P = model.predict_proba(X)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    assert (np.diff(model.calibrated_classifiers_[0][1][0].predict(X[:, 0])) >= 0).all()
