"""NB-SVM (Wang and Manning, 2012): ratio by hand, SVM by scikit-learn."""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.svm import LinearSVC

from nupyml.linear_model import NBSVMClassifier
from nupyml.utils.estimator_checks import check_estimator

COUNTS = np.array([[2, 0, 1], [1, 0, 0], [0, 3, 1], [0, 1, 0]], float)
LABELS = np.array(["yes", "yes", "no", "no"])


def _text_like(n=80, d=12, k=2, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(k, size=n)
    rates = rng.gamma(0.6, size=(k, d))
    return rng.poisson(rates[y]).astype(float), y


def test_log_count_ratio_by_hand():
    # classes_ = ["no", "yes"]. Binarised: yes has features (2, 0, 1) rows,
    # no has (0, 2, 1). With alpha=1: p = (3, 1, 2), q = (1, 3, 2), both sum 6.
    model = NBSVMClassifier().fit(COUNTS, LABELS)
    assert list(model.classes_) == ["no", "yes"]
    np.testing.assert_allclose(model.ratio_[0], np.log([3.0, 1 / 3, 1.0]))


def test_ratio_on_raw_counts():
    # p = (4, 1, 2), q = (1, 5, 2)
    model = NBSVMClassifier(binarize=False).fit(COUNTS, LABELS)
    expected = np.log(np.array([4, 1, 2]) / 7) - np.log(np.array([1, 5, 2]) / 8)
    np.testing.assert_allclose(model.ratio_[0], expected)


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_weights_match_scikit_learn_on_the_scaled_matrix(fit_intercept):
    X, y = _text_like()
    B = (X > 0).astype(float)
    p, q = 1 + B[y == 1].sum(0), 1 + B[y == 0].sum(0)
    r = np.log((p / p.sum()) / (q / q.sum()))
    # a large intercept_scaling makes the liblinear bias nearly unpenalised
    ref = LinearSVC(C=0.7, dual=False, tol=1e-10, max_iter=100000,
                    fit_intercept=fit_intercept, intercept_scaling=100.0).fit(B * r, y)
    w = ref.coef_[0]
    model = NBSVMClassifier(C=0.7, beta=0.25, fit_intercept=fit_intercept,
                            tol=1e-10).fit(X, y)
    np.testing.assert_allclose(model.coef_[0],
                               0.75 * np.abs(w).mean() + 0.25 * w, atol=2e-4)
    if fit_intercept:
        np.testing.assert_allclose(model.intercept_, ref.intercept_, atol=2e-3)
    np.testing.assert_allclose(model.decision_function(X),
                               (B * r) @ model.coef_[0] + model.intercept_[0])


def test_beta_zero_scales_the_ratio_by_one_number():
    X, y = _text_like()
    model = NBSVMClassifier(beta=0.0).fit(X, y)
    assert np.ptp(model.coef_[0]) == 0 and model.coef_[0, 0] > 0


@pytest.mark.parametrize("k", [2, 4])
def test_csr_equals_dense_and_input_is_not_changed(k):
    X, y = _text_like(k=k)
    S = sp.csr_matrix(X)
    dense, sparse = NBSVMClassifier().fit(X, y), NBSVMClassifier().fit(S, y)
    np.testing.assert_allclose(dense.coef_, sparse.coef_, atol=1e-6)
    np.testing.assert_allclose(dense.decision_function(X),
                               sparse.decision_function(S), atol=1e-5)
    np.testing.assert_array_equal(S.toarray(), X)


def test_several_classes_are_one_against_the_rest():
    X, y = _text_like(k=3, seed=1)
    names = np.array(["play", "stop", "ask"])[y]
    model = NBSVMClassifier().fit(X, names)
    assert list(model.classes_) == ["ask", "play", "stop"]
    for row, c in enumerate(model.classes_):
        one = NBSVMClassifier().fit(X, (names == c).astype(int))
        np.testing.assert_allclose(model.coef_[row], one.coef_[0])
        np.testing.assert_allclose(model.intercept_[row], one.intercept_[0])
    assert (model.predict(X) == names).mean() > 0.6


def test_labels_minus_one_and_one():
    X, y = _text_like()
    a = NBSVMClassifier().fit(X, 2 * y - 1)
    b = NBSVMClassifier().fit(X, y)
    np.testing.assert_array_equal(a.predict(X), 2 * b.predict(X) - 1)


def test_edge_input():
    with pytest.raises(ValueError, match="non-negative"):
        NBSVMClassifier().fit(-COUNTS, LABELS)
    with pytest.raises(ValueError, match="two classes"):
        NBSVMClassifier().fit(COUNTS, ["a"] * 4)
    model = NBSVMClassifier().fit(np.zeros((4, 2)), LABELS)
    np.testing.assert_allclose(model.ratio_, 0.0)


def test_check_estimator():
    check_estimator(NBSVMClassifier())


@pytest.mark.parametrize("params", [{"C": -1}, {"alpha": 0}, {"max_iter": 0}])
def test_parameters_without_meaning(params):
    with pytest.raises(ValueError, match="must be"):
        NBSVMClassifier(**params).fit(COUNTS, LABELS)
