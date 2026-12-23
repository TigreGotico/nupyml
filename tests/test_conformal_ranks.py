"""Finite-sample ranks: jackknife+, CV+ and split conformal with few calibration rows.

n calibration rows support a coverage of at most n / (n + 1). Above it the interval is
the whole line. The jackknife+ and CV+ bounds follow equation 11 of Barber et al. (2021).
"""
import math
from fractions import Fraction

import numpy as np
import pytest

from nupyml.base import BaseEstimator
from nupyml.inference import (ConformalClassifier, ConformalRegressor,
                              ConformalizedQuantileRegression, JackknifePlus,
                              MondrianConformalRegressor)
from nupyml.linear_model import LinearRegression, LogisticRegression


class Zero(BaseEstimator):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def _rows(n_cal):
    """Data with exactly ``n_cal`` calibration rows at a fraction of 0.5."""
    rng = np.random.RandomState(n_cal)
    return rng.normal(size=(2 * n_cal, 1)), rng.normal(size=2 * n_cal)


@pytest.mark.parametrize("coverage, enough", [(0.5, 1), (0.8, 4), (0.9, 9), (0.95, 19),
                                              (0.99, 99)])
def test_split_conformal_is_infinite_below_the_needed_rows(coverage, enough):
    for n in {max(enough - 1, 1), enough, enough + 1}:
        X, y = _rows(n)
        split = ConformalRegressor(Zero(), 0.5, random_state=0).fit(X, y)
        cqr = ConformalizedQuantileRegression(0.2, 0.5, random_state=0).fit(X, y)
        assert len(split.calibration_scores_) == n
        for model in (split, cqr):
            lo, hi = model.predict_interval(X, coverage)
            assert np.all(np.isinf(lo) & np.isinf(hi)) == (n < enough)
            assert np.isfinite(model.predict(X)).all()
        rank = math.ceil((n + 1) * Fraction(str(coverage)))
        if rank <= n:
            np.testing.assert_array_equal(split.predict_interval(X, coverage)[1],
                                          np.sort(split.calibration_scores_)[rank - 1])


def test_the_rank_has_no_rounding_error():
    # (99 + 1) * 0.55 is 55.00000000000001 in floating point
    X, y = _rows(99)
    model = ConformalRegressor(Zero(), 0.5, random_state=0).fit(X, y)
    assert model.predict_interval(X, 0.55)[1][0] == np.sort(model.calibration_scores_)[54]


def test_a_quantile_regressor_with_its_own_alpha_is_infinite_too():
    X, y = _rows(8)
    model = ConformalizedQuantileRegression(0.1, 0.5, random_state=0).fit(X, y)
    assert np.isinf(model.predict_interval(X)).all()
    middle = (model.lower_.predict(X) + model.upper_.predict(X)) / 2
    np.testing.assert_allclose(model.predict(X), middle)


@pytest.mark.parametrize("n, everything", [(8, True), (9, False)])
def test_the_label_set_holds_each_class_below_the_needed_rows(n, everything):
    rng = np.random.RandomState(0)
    y = np.tile([0, 1, 2], 6)[:2 * n]
    X = np.eye(3)[y] * 20 + rng.normal(size=(2 * n, 3))
    model = ConformalClassifier(LogisticRegression(), 0.5, random_state=0).fit(X, y)
    sets = model.predict_set(X, 0.9)
    assert all(s == {0, 1, 2} for s in sets) == everything
    assert all(label in s for label, s in zip(y, sets))


def test_each_mondrian_group_needs_its_own_rows():
    rng = np.random.RandomState(0)
    X = np.repeat([[0.0], [1.0]], [2000, 14], axis=0)
    y = rng.normal(size=2014) * np.where(X[:, 0] == 1, 50, 1)
    model = MondrianConformalRegressor(Zero(), lambda A: A[:, 0], 0.5,
                                       random_state=0).fit(X, y)
    small = len(model.group_scores_[1.0])
    assert 4 <= small < 9
    lo, hi = model.predict_interval([[0.0], [1.0], [7.0]], 0.9)
    assert hi[0] == pytest.approx(1.645, abs=0.15)        # the normal quantile
    np.testing.assert_array_equal(hi[1:], np.inf)         # few rows, and no rows
    np.testing.assert_array_equal(lo, -hi)
    assert np.isfinite(model.predict_interval([[1.0]], 0.8)).all()


def test_split_conformal_covers_with_few_calibration_rows():
    """Five rows reach 5/6 at most, so a promise of 90% needs an infinite interval."""
    rng = np.random.RandomState(0)
    for n, coverage in ((5, 0.9), (9, 0.9), (4, 0.8)):
        hits = 0
        for _ in range(2000):
            y = rng.normal(size=n + 2)
            model = ConformalRegressor(Zero(), n / (n + 1) + 1e-9, random_state=rng)
            lo, hi = model.fit(np.zeros((n + 1, 1)), y[:-1]).predict_interval([[0.0]], coverage)
            assert len(model.calibration_scores_) == n
            hits += lo[0] <= y[-1] <= hi[0]
        assert hits / 2000 >= coverage - 0.02             # 3 standard errors


def _folds(n, k):
    return [(np.setdiff1d(np.arange(n), test), test)
            for test in np.array_split(np.random.RandomState(0).permutation(n), k)]


def _barber(X, y, folds, x_new, alpha):
    """Equation 11 with a loop, exact ranks and numpy least squares."""
    n, down, up = len(y), [], []
    for train, test in folds:
        A = np.column_stack([np.ones(len(train)), X[train]])
        beta = np.linalg.lstsq(A, y[train], rcond=None)[0]
        centre = beta[0] + x_new @ beta[1:]
        for i in test:
            r = abs(y[i] - beta[0] - X[i] @ beta[1:])
            down.append(centre - r)
            up.append(centre + r)
    low, high = math.floor(alpha * (n + 1)), math.ceil((1 - alpha) * (n + 1))
    return (sorted(down)[low - 1] if low >= 1 else -np.inf,
            sorted(up)[high - 1] if high <= n else np.inf)


@pytest.mark.parametrize("n, k", [(19, 19), (23, 5), (40, 7), (8, 8)])
@pytest.mark.parametrize("alpha", [Fraction(1, 10), Fraction(1, 5), Fraction(1, 3)])
def test_jackknife_plus_and_cv_plus_follow_the_paper(n, k, alpha):
    rng = np.random.RandomState(n)
    X, new = rng.normal(size=(n, 3)), rng.normal(size=(6, 3)) * 2
    y = X @ [1.0, -2.0, 0.5] + rng.standard_t(3, size=n)
    folds = _folds(n, k)
    model = JackknifePlus(LinearRegression(), alpha=float(alpha), cv=folds).fit(X, y)
    expected = np.array([_barber(X, y, folds, x, alpha) for x in new]).T
    np.testing.assert_allclose(model.predict_interval(new), expected, rtol=1e-9)
    np.testing.assert_allclose(model.predict_interval(new, 1 - float(alpha)), expected,
                               rtol=1e-9)
    assert np.isinf(expected).all() == (n == 8 and alpha == Fraction(1, 10))


def test_folds_of_unequal_size_keep_their_model():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(30, 2))
    y = X[:, 0] + rng.normal(size=30)
    folds = [(np.arange(4, 30), np.arange(4)), (np.arange(4), np.arange(4, 30))]
    model = JackknifePlus(LinearRegression(), cv=folds).fit(X, y)
    expected = np.array([_barber(X, y, folds, x, Fraction(1, 10)) for x in X]).T
    np.testing.assert_allclose(model.predict_interval(X), expected, rtol=1e-9)


def test_a_model_saved_without_the_fold_of_each_residual():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(23, 2))
    y = X[:, 0] + rng.normal(size=23)
    model = JackknifePlus(LinearRegression(), cv=5, random_state=0).fit(X, y)
    expected = model.predict_interval(X)
    del vars(model)["residual_model_"]
    np.testing.assert_array_equal(model.predict_interval(X), expected)


@pytest.mark.parametrize("n, cv", [(9, 9), (20, 20), (20, 4)])
def test_jackknife_plus_covers_with_few_rows(n, cv):
    """The proof gives 1 - 2 alpha; a stable model comes close to 1 - alpha."""
    rng = np.random.RandomState(0)
    hits, runs = 0, 1500
    for _ in range(runs):
        X = rng.normal(size=(n + 1, 1))
        y = X[:, 0] + rng.normal(size=n + 1)
        model = JackknifePlus(LinearRegression(), alpha=0.1, cv=cv, random_state=rng)
        lo, hi = model.fit(X[:n], y[:n]).predict_interval(X[n:])
        hits += lo[0] <= y[n] <= hi[0]
    assert 0.87 <= hits / runs <= 0.97


def test_a_saved_model_with_a_splitter_keeps_its_interval():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(30, 2))
    y = X[:, 0] + rng.normal(size=30)
    folds = [(np.arange(4, 30), np.arange(4)), (np.arange(4), np.arange(4, 30))]
    model = JackknifePlus(LinearRegression(), cv=folds).fit(X, y)
    del vars(model)["residual_model_"]
    q = np.quantile(model.residuals_, 0.9)
    lo, hi = model.predict_interval(X)
    np.testing.assert_allclose(lo, model.predict(X) - q)
    np.testing.assert_allclose(hi, model.predict(X) + q)


def test_a_group_with_no_rows_is_infinite_at_coverage_zero():
    X, y = _rows(20)
    model = MondrianConformalRegressor(Zero(), lambda A: (A[:, 0] > 100).astype(int),
                                       0.5, random_state=0).fit(X, y)
    assert np.isinf(model.predict_interval([[200.0]], 0.0)).all()
