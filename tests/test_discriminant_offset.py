"""A shift of all data by a constant changes no prediction and no probability."""
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SklearnLDA

import nupyml
from nupyml.discriminant import (LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis,
                                 RegularizedDiscriminantAnalysis,
                                 StreamingLinearDiscriminantAnalysis)

OFFSETS = [1e3, 1e6, 1e9, 1000000.1, 1e9 + 0.1]


def data():
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], [7, 9])
    X = rng.randn(16, 2) + y[:, None]
    return X, y, rng.randn(5, 2) + 0.5


def solve_exactly(A, b):
    """Gauss-Jordan elimination; ``A`` is positive definite, so no pivot is 0."""
    rows = [row + [v] for row, v in zip(A, b)]
    n = len(rows)
    for i in range(n):
        for k in range(n):
            if k != i:
                factor = rows[k][i] / rows[i][i]
                rows[k] = [a - factor * c for a, c in zip(rows[k], rows[i])]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def exact_probabilities(X, y, T, reg=1e-6):
    """LDA with two classes in exact arithmetic."""
    X = [[Fraction(float(v)) for v in row] for row in X]
    d = len(X[0])
    means, scatter = [], [[Fraction(0)] * d for _ in range(d)]
    for c in (0, 1):
        rows = [row for row, label in zip(X, y) if label == c]
        means.append([sum(col) / len(rows) for col in zip(*rows)])
        for row in rows:
            e = [a - m for a, m in zip(row, means[c])]
            scatter = [[scatter[i][j] + e[i] * e[j] for j in range(d)] for i in range(d)]
    cov = [[scatter[i][j] / (len(X) - 2) + (Fraction(reg) if i == j else 0)
            for j in range(d)] for i in range(d)]
    w = solve_exactly(cov, [b - a for a, b in zip(*means)])
    middle = sum((a + b) * v for a, b, v in zip(*means, w)) / 2
    prior = math.log(sum(y == 1) / sum(y == 0))
    gap = [float(sum(Fraction(float(t)) * v for t, v in zip(row, w)) - middle) + prior
           for row in T]
    second = 1 / (1 + np.exp(-np.array(gap)))
    return np.column_stack([1 - second, second])


@pytest.mark.parametrize("offset", [0.0] + OFFSETS)
def test_lda_equals_exact_arithmetic_on_shifted_columns(offset):
    X, y, T = data()
    X, T = X + offset, T + offset
    model = LinearDiscriminantAnalysis().fit(X, y)
    # the terms of a score are about ``offset`` and cancel
    np.testing.assert_allclose(model.predict_proba(T), exact_probabilities(X, y, T),
                               rtol=0, atol=1e-12 + 2e-16 * offset)


@pytest.mark.parametrize("offset", [1.0] + OFFSETS)
@pytest.mark.parametrize("apart", [0.0, 1.0], ids=["at the constant", "off the constant"])
def test_lda_equals_exact_arithmetic_with_a_constant_column(offset, apart):
    X, y, T = data()
    X = np.column_stack([X, np.full(len(X), offset)])
    T = np.column_stack([T, np.full(len(T), offset + apart)])
    model = LinearDiscriminantAnalysis().fit(X, y)
    np.testing.assert_allclose(model.predict_proba(T), exact_probabilities(X, y, T),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_lda_scores_equal_scikit_learn(n_classes):
    rng = np.random.RandomState(1)
    y = np.arange(30) % n_classes
    X = rng.randn(30, 3) + y[:, None]
    T = rng.randn(6, 3)
    model = LinearDiscriminantAnalysis(reg=0).fit(X, y)
    # lsqr divides the scatter by n, nupyml by n - k; svd changed its divisor
    # between versions. Only the differences between classes are compared: lsqr
    # scores about 0. The classes have equal priors, so the priors cancel
    reference = SklearnLDA(solver="lsqr").fit(X, y)
    ratio = (30 - n_classes) / 30
    coef, intercept, scores = model.coef_, model.intercept_, model.decision_function(T)
    assert scores.shape == (6, n_classes) and coef.shape == (n_classes, 3)
    their_coef, their_intercept = reference.coef_, reference.intercept_
    their_scores = reference.decision_function(T)
    if n_classes == 3:      # sklearn keeps only the difference of two classes
        their_coef = their_coef[1:] - their_coef[:1]
        their_intercept = their_intercept[1:] - their_intercept[:1]
        their_scores = their_scores[:, 1:] - their_scores[:, :1]
    np.testing.assert_allclose(coef[1:] - coef[:1], ratio * their_coef, rtol=1e-9)
    np.testing.assert_allclose(intercept[1:] - intercept[:1], ratio * their_intercept,
                               rtol=1e-9)
    np.testing.assert_allclose((scores[:, 1:] - scores[:, :1]).squeeze(),
                               ratio * their_scores, rtol=1e-9)
    # the scores are about the mean of X
    np.testing.assert_allclose(model.priors_ @ coef, 0, atol=1e-12)


@pytest.mark.parametrize("offset", [0.0, 1e3])
def test_lda_reads_float32_input(offset):
    X, y, T = data()
    X, T = (X + offset).astype(np.float32), (T + offset).astype(np.float32)
    model = LinearDiscriminantAnalysis().fit(X, y)
    np.testing.assert_allclose(model.predict_proba(T), exact_probabilities(X, y, T),
                               rtol=0, atol=1e-12)


def test_lda_scores_follow_an_edited_intercept():
    """Users set ``intercept_`` to change the priors or a threshold."""
    X, y, T = data()
    model = LinearDiscriminantAnalysis().fit(X, y)
    scores = model.decision_function(T)
    model.intercept_ = model.intercept_ + np.array([0.0, 100.0])
    np.testing.assert_allclose(model.decision_function(T), scores + [0.0, 100.0])
    assert (model.predict(T) == 1).all()


def test_a_model_saved_by_an_older_lda_predicts_as_before():
    """The file holds ``coef_`` about 0. The values are those of the code that wrote it."""
    model = nupyml.load(Path(__file__).parent / "data" / "lda_dev.npz")
    T = np.array([[2.0, 2.0], [3.0, 4.0], [1.0, 5.0]])
    np.testing.assert_allclose(model.predict_proba(T), [
        [9.99585266e-01, 4.14721327e-04, 1.25501655e-08],
        [2.38135975e-03, 9.97411730e-01, 2.06910404e-04],
        [5.50700913e-05, 1.24424028e-05, 9.99932488e-01]], rtol=1e-8)
    np.testing.assert_allclose(model.decision_function(T), [
        [3.28370339, -4.50378556, -14.90941378],
        [7.48369751, 13.52118952, 5.04055645],
        [6.08369947, 4.59620293, 15.89053575]], rtol=1e-8)
    np.testing.assert_allclose(model.transform(T), [
        [1.33702685, -0.42575955], [-0.85982, 0.04949993], [-0.44285008, 2.23447783]],
        rtol=1e-6)


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("model", [
    LinearDiscriminantAnalysis(shrinkage=0.3),
    LinearDiscriminantAnalysis(shrinkage="auto"),
    QuadraticDiscriminantAnalysis(),
    RegularizedDiscriminantAnalysis(),
], ids=["LDA-shrunk", "LDA-auto", "QDA", "RDA"])
def test_a_shift_changes_no_probability(model, offset):
    X, y, T = data()
    X, T = X + offset, T + offset
    shifted = model.fit(X, y).predict_proba(T)
    # X - offset holds the values that the shifted data holds, with no new rounding
    plain = model.fit(X - offset, y).predict_proba(T - offset)
    # a mean near 1e9 is held to 6e-8
    np.testing.assert_allclose(shifted, plain, rtol=0, atol=1e-6 if offset > 1e8 else 1e-9)


@pytest.mark.parametrize("offset", OFFSETS)
def test_qda_gives_a_constant_column_no_weight(offset):
    X, y, T = data()
    plain = QuadraticDiscriminantAnalysis().fit(np.column_stack([X, np.zeros(16)]), y)
    model = QuadraticDiscriminantAnalysis().fit(np.column_stack([X, np.full(16, offset)]), y)
    apart = (offset + 1.0) - offset
    np.testing.assert_allclose(
        model.predict_proba(np.column_stack([T, np.full(5, offset + 1.0)])),
        plain.predict_proba(np.column_stack([T, np.full(5, apart)])), rtol=0, atol=1e-9)


@pytest.mark.parametrize("offset", [0.0, 1e3])
def test_means_and_covariances_are_those_of_the_classes(offset):
    X, y, _ = data()
    X = X + offset
    lda = LinearDiscriminantAnalysis().fit(X, y)
    qda = QuadraticDiscriminantAnalysis(reg_param=0.0).fit(X, y)
    for c in (0, 1):
        np.testing.assert_allclose(lda.means_[c], X[y == c].mean(axis=0), rtol=1e-14)
        np.testing.assert_allclose(qda.means_[c], X[y == c].mean(axis=0), rtol=1e-14)
        np.testing.assert_allclose(qda.covariances_[c], np.cov(X[y == c].T), rtol=1e-9)


@pytest.mark.parametrize("size", [1, 5, 16])
@pytest.mark.parametrize("offset", [1.0] + OFFSETS)
@pytest.mark.parametrize("apart", [0.0, 1.0], ids=["at the constant", "off the constant"])
def test_streaming_lda_equals_exact_arithmetic_with_a_constant_column(size, offset, apart):
    X, y, T = data()
    X = np.column_stack([X, np.full(len(X), offset)])
    T = np.column_stack([T, np.full(len(T), offset + apart)])
    order = np.random.RandomState(2).permutation(len(X))
    model = StreamingLinearDiscriminantAnalysis()
    for start in range(0, len(X), size):
        rows = order[start:start + size]
        model.partial_fit(X[rows], y[rows])
    np.testing.assert_allclose(model.predict_proba(T), exact_probabilities(X, y, T),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("offset", [0.0] + OFFSETS)
def test_streaming_lda_equals_lda_on_shifted_columns(offset):
    X, y, T = data()
    X, T = X + offset, T + offset
    model = StreamingLinearDiscriminantAnalysis()
    for i in range(len(X)):
        model.partial_fit(X[i:i + 1], y[i:i + 1])
    batch = LinearDiscriminantAnalysis().fit(X, y)
    # a mean near 1e9 is held to 6e-8, and the terms of a score are about ``offset``
    np.testing.assert_allclose(model.predict_proba(T), batch.predict_proba(T),
                               rtol=0, atol=1e-12 + 6e-16 * offset)


@pytest.mark.parametrize("offset", [0.1, 1000000.1, 1e9 + 0.1])
def test_streaming_lda_gives_a_constant_column_no_weight_on_many_rows(offset):
    # the plain mean of this many equal values is not that value
    rng = np.random.RandomState(0)
    y = (np.arange(100) % 3 == 0).astype(int)
    X = rng.randn(100, 2) + y[:, None]
    T = rng.randn(20, 2) + 0.5
    plain = StreamingLinearDiscriminantAnalysis().fit(X, y)
    model = StreamingLinearDiscriminantAnalysis().fit(
        np.column_stack([X, np.full(100, offset)]), y)
    assert (model.coef_[:, 2] == 0).all()
    np.testing.assert_allclose(
        model.predict_proba(np.column_stack([T, np.full(20, offset + 1.0)])),
        plain.predict_proba(T), rtol=0, atol=1e-12)


@pytest.mark.parametrize("offset", OFFSETS)
def test_a_shift_changes_no_transformed_row(offset):
    X, y, T = data()
    X, T = X + offset, T + offset
    shifted = LinearDiscriminantAnalysis().fit(X, y).transform(T)
    plain = LinearDiscriminantAnalysis().fit(X - offset, y).transform(T - offset)
    # the sign of an eigenvector is free
    np.testing.assert_allclose(np.abs(shifted), np.abs(plain), rtol=0,
                               atol=1e-6 if offset > 1e8 else 1e-9)


@pytest.mark.parametrize("low, high", [(0.125, 0.325), (0.1, 0.3), (0.1, 0.8), (0.2, 0.7)])
def test_auto_shrinkage_of_a_column_that_is_constant_in_each_class(low, high):
    # the column is not constant in X, only in each class
    X, y, T = data()
    X = np.column_stack([X, np.where(y == 0, low, high)])
    T = np.column_stack([T, np.full(len(T), (3 * high + low) / 4)])
    model = LinearDiscriminantAnalysis(shrinkage="auto", reg=0).fit(X, y)
    reference = SklearnLDA(solver="lsqr", shrinkage="auto").fit(X, y)
    np.testing.assert_allclose(model.predict_proba(T), reference.predict_proba(T),
                               rtol=0, atol=1e-12)
