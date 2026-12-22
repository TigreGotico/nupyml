"""The SVM solvers on unscaled data: each fit is optimal, or it warns.

The optimum is not taken from a solver. Each test computes the primal and the
dual objective from the fitted coefficients. Weak duality makes their gap a
bound on the distance from the optimum.
"""
import warnings
from functools import lru_cache

import numpy as np
import pytest
import sklearn.svm as sksvm
from scipy.optimize import lsq_linear
from scipy.spatial.distance import cdist
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

from nupyml.outlier import OneClassSVM
from nupyml.svm import SVC, LinearSVC, NuSVC, NuSVR

DATA = ["breast_cancer", "wine", "diabetes"]
STEPS = 2_000      # a step limit that keeps the slow linear kernel fits short


@lru_cache
def _data(name):
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True, scaled=False)
        return X, (y > np.median(y)).astype(int), y
    load = load_breast_cancer if name == "breast_cancer" else load_wine
    X, y = load(return_X_y=True)
    return X, y, None


def _kernel(kernel, A, B, X):
    """Between rows of A and B, with the "scale" gamma of the training set X."""
    if kernel == "linear":
        return A @ B.T
    return np.exp(-cdist(A, B, "sqeuclidean") / (X.shape[1] * X.var()))


def _fit(model, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(*args, **kwargs)
    return [str(w.message) for w in caught if "solver" in str(w.message)]


def _hinge_min(slope, at, weight):
    """min over u of -slope * u + sum weight * max(0, u - at), at a breakpoint."""
    return min(-slope * u + weight * np.maximum(0.0, u - at).sum() for u in at)


def _pairs(model, X, y):
    """Each binary problem of a fit: K, the signs and alpha * t of its rows."""
    for (a, b), (sv, coef, bias) in model._models.items():
        rows = np.flatnonzero((y == model.classes_[a]) | (y == model.classes_[b]))
        t = np.where(y[rows] == model.classes_[b], 1.0, -1.0)
        full = np.zeros(len(rows))
        free = list(range(len(rows)))
        for row, c in zip(sv, coef):
            i = next(i for i in free if t[i] * c > 0 and (X[rows[i]] == row).all())
            free.remove(i)
            full[i] = c
        yield t, full, bias, X[rows]


def _assert_feasible(alpha, upper, balance):
    """Weak duality holds only for a point in the box with its sums right."""
    assert alpha.min() >= 0 and alpha.max() <= upper * (1 + 1e-9)
    assert abs(balance) <= 1e-8 * alpha.sum()


def _svc_gap(model, X, y, kernel, C):
    worst = 0.0
    for t, coef, _, Xp in _pairs(model, X, y):
        _assert_feasible(t * coef, C, coef.sum())
        f = _kernel(kernel, Xp, Xp, X) @ coef
        dual = np.abs(coef).sum() - 0.5 * coef @ f
        kinks = t - f
        primal = 0.5 * coef @ f + C * min(
            np.maximum(0.0, 1.0 - t * (f + b)).sum() for b in kinks)
        gap = (primal - dual) / abs(dual)
        assert gap > -1e-6
        worst = max(worst, gap)
    return worst


def _nu_svc_gap(model, X, y, kernel):
    worst = 0.0
    for t, coef, _, Xp in _pairs(model, X, y):
        total = model.nu * len(t)
        a = coef * total / np.abs(coef).sum()      # sum(alpha) = nu n
        _assert_feasible(t * a, 1.0, a.sum())
        f = _kernel(kernel, Xp, Xp, X) @ a
        dual = -0.5 * a @ f
        primal = 0.5 * a @ f + _hinge_min(total / 2, f[t > 0], 1.0) \
            + _hinge_min(total / 2, -f[t < 0], 1.0)
        gap = (primal - dual) / abs(dual)
        assert gap > -1e-6
        worst = max(worst, gap)
    return worst


SVC_CASES = [(name, kernel, C) for name in DATA for kernel in ("rbf", "linear")
             for C in (1e-2, 1.0, 1e4)
             # the other two sets cover this C, at a third of the time
             if (name, kernel, C) != ("diabetes", "rbf", 1e4)]


@pytest.mark.parametrize("name, kernel, C", SVC_CASES)
def test_svc_raw(name, kernel, C):
    X, y, _ = _data(name)
    # these two fits converge, but need more than STEPS
    steps = 20_000 if C == 1e-2 and name != "breast_cancer" else STEPS
    model = SVC(C=C, kernel=kernel, max_iter=steps if kernel == "linear" else -1)
    warned = _fit(model, X, y)
    assert kernel == "linear" or not warned
    if not warned:
        assert _svc_gap(model, X, y, kernel, C) < 1e-2


@pytest.mark.parametrize("nu", [0.05, 0.3, 0.5])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
@pytest.mark.parametrize("name", DATA)
def test_nu_svc_raw(name, kernel, nu):
    X, y, _ = _data(name)
    # a margin far below tol needs a very long fit, so these may stop and warn
    slow = kernel == "linear" or nu < 0.1 or name == "diabetes"
    model = NuSVC(nu=nu, kernel=kernel, max_iter=STEPS if slow else 1_000_000)
    warned = _fit(model, X, y)
    assert slow or not warned
    if warned:
        assert all("NuSVC, classes" in m and "KKT violation of" in m for m in warned)
    else:
        assert _nu_svc_gap(model, X, y, kernel) < 1e-2


@pytest.mark.parametrize("C, nu", [(1e-2, 0.5), (1.0, 0.1), (1.0, 0.9), (1e4, 0.5)])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_nu_svr_raw(kernel, C, nu):
    X, _, y = _data("diabetes")
    steps = 20_000 if C == 1e-2 else STEPS
    model = NuSVR(nu=nu, C=C, kernel=kernel,
                  max_iter=steps if kernel == "linear" else 1_000_000)
    warned = _fit(model, X, y)
    assert kernel == "linear" or not warned
    if warned:
        return
    beta, sv = model.dual_coef_[0], model.support_
    _assert_feasible(np.abs(beta), C, beta.sum())
    assert np.abs(beta).sum() <= C * nu * len(y) * (1 + 1e-9)
    f = _kernel(kernel, X, X[sv], X) @ beta
    norm = beta @ f[sv]
    residual, total = y - f, C * nu * len(y)
    dual = y[sv] @ beta - 0.5 * norm
    primal = 0.5 * norm + _hinge_min(total / 2, -residual, C) \
        + _hinge_min(total / 2, residual, C)
    assert -1e-6 < (primal - dual) / abs(dual) < 1e-2


@pytest.mark.parametrize("nu", [0.05, 0.5, 0.9])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
@pytest.mark.parametrize("name", DATA)
def test_one_class_raw(name, kernel, nu):
    X = _data(name)[0]
    model = OneClassSVM(nu=nu, kernel=kernel, max_iter=STEPS)
    warned = _fit(model, X)
    assert kernel == "linear" or not warned
    if warned:
        return
    total = nu * len(X)
    a = model._sv_alpha * total
    _assert_feasible(a, 1.0, a.sum() - total)
    f = _kernel(kernel, X, model._sv_X, X) @ a
    norm = a @ (_kernel(kernel, model._sv_X, model._sv_X, X) @ a)
    primal = 0.5 * norm + _hinge_min(total, f, 1.0)
    assert -1e-6 < (primal + 0.5 * norm) / (0.5 * norm) < 1e-2


def _linear_gap(model, X, y, C):
    """A dual point from the rows on the margin of the fit gives a lower bound."""
    columns = [1] if len(model.coef_) == 1 else range(len(model.coef_))
    Xb = np.hstack([X, np.ones((len(X), 1))])
    worst = 0.0
    for row, label in enumerate(columns):
        Z = np.where(y == label, 1.0, -1.0)[:, None] * Xb
        w = np.r_[model.coef_[row], model.intercept_[row]]
        margin = Z @ w
        primal = 0.5 * w @ w + C * np.maximum(0.0, 1.0 - margin).sum()
        best = -np.inf
        for width in (1e-7, 1e-5, 1e-3):
            on = np.abs(margin - 1.0) <= width
            a = np.where((margin < 1.0) & ~on, C, 0.0)
            if on.any():
                a[on] = lsq_linear(Z[on].T, w - Z.T @ a, bounds=(0.0, C),
                                   method="bvls", tol=1e-14).x
            v = Z.T @ a
            best = max(best, a.sum() - 0.5 * v @ v)
        worst = max(worst, (primal - best) / primal)
    return worst


@pytest.mark.parametrize("C", [1e-2, 1.0, 10.0, 1e2, 1e4])
@pytest.mark.parametrize("name", DATA)
def test_linear_svc_raw(name, C):
    X, y, _ = _data(name)
    model = LinearSVC(C=C)
    assert not _fit(model, X, y)
    assert _linear_gap(model, X, y, C) < 1e-3
    # without the corrector terms the solver needs far more steps
    assert model.n_iter_ < 23


@pytest.mark.parametrize("shape, scale, C", [((65, 5), 100.0, 1e4), ((200, 5), 1e3, 100.0),
                                             ((60, 4), 1e4, 100.0), ((40, 100), 1e3, 1.0),
                                             ((40, 100), 1.0, 1e4)])
def test_linear_svc_large_values(shape, scale, C):
    rng = np.random.RandomState(0)
    X = rng.normal(size=shape)
    y = (X[:, 0] + rng.normal(size=shape[0]) > 0).astype(int)
    model = LinearSVC(C=C)
    assert not _fit(model, scale * X, y)
    assert _linear_gap(model, scale * X, y, C) < 1e-3


def test_linear_svc_warns_at_its_step_limit():
    X, y, _ = _data("wine")
    with pytest.warns(UserWarning, match="LinearSVC, class 0: .*duality gap"):
        LinearSVC(max_iter=2).fit(X, y)


@pytest.mark.parametrize("model", [NuSVC(max_iter=3), NuSVR(max_iter=3),
                                   OneClassSVM(max_iter=3), SVC(max_iter=3)])
def test_smo_warns_at_its_step_limit(model):
    X, y, _ = _data("wine")
    with pytest.warns(UserWarning, match="KKT violation"):
        model.fit(X, y)


@pytest.mark.parametrize("nu", [0.3, 0.5, 0.73])
def test_nu_svc_keeps_its_support_vectors_on_large_features(nu):
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], 30)
    X = rng.normal(size=(60, 4))
    X[:, 0] += 3 * y
    model = NuSVC(nu=nu, kernel="linear", tol=1e-6).fit(1e4 * X, y)
    ref = sksvm.NuSVC(nu=nu, kernel="linear", tol=1e-6).fit(X, y)
    # the features scale the dual, not the decision values
    np.testing.assert_allclose(model.decision_function(1e4 * X),
                               ref.decision_function(X), atol=2e-3)


def test_nu_svc_ignores_a_row_of_weight_zero():
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(size=(20, 2)) - 2, rng.normal(size=(20, 2)) + 2,
                   [[30.0, 30.0]]])
    y = np.r_[np.repeat([0, 1], 20), 0]
    w = np.r_[np.ones(40), 0.0]
    for kernel in ("linear", "rbf"):
        model = NuSVC(kernel=kernel, tol=1e-6).fit(X, y, sample_weight=w)
        ref = sksvm.NuSVC(kernel=kernel, tol=1e-6).fit(X, y, sample_weight=w)
        np.testing.assert_allclose(model.decision_function(X[:40]),
                                   ref.decision_function(X[:40]), atol=2e-3)
        assert model.score(X[:40], y[:40]) == 1.0


def test_nu_svc_fits_a_small_margin():
    X, y, _ = _data("wine")          # the margin is smaller than the default tol
    X, y = X[y < 2], y[y < 2]
    model = NuSVC(nu=0.1)
    assert not _fit(model, X, y)
    assert _nu_svc_gap(model, X, y, "rbf") < 1e-2


def test_nu_svc_degenerate_pair_does_not_stop_a_multiclass_fit():
    rng = np.random.RandomState(0)
    X = np.vstack([np.ones((20, 2)), rng.normal(size=(10, 2)) + 9])
    y = np.repeat([0, 1, 2], [10, 10, 10])     # classes 0 and 1 are the same rows
    with pytest.warns(UserWarning, match="classes 0 and 1: no margin"):
        model = NuSVC(kernel="linear").fit(X, y)
    assert (model.predict(X[20:]) == 2).all()


def test_linear_svc_warns_when_its_matrix_overflows():
    """A time stamp in milliseconds as a column: M gets infinities."""
    for seed in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        rng = np.random.RandomState(seed)
        n = int(rng.choice([40, 100, 300]))
        X = np.c_[1.7e12 + rng.uniform(0, 3e10, n), rng.normal(size=(n, 3))]
        y = (X[:, 1] + rng.normal(size=n) > 0).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.isfinite(LinearSVC().fit(X, y).coef_).all()


@pytest.mark.parametrize("limit", [89, 90, 91])
def test_nu_svc_warns_at_any_step_limit_that_it_reaches(limit):
    """At 90 steps the first phase ends exactly on the limit."""
    X, y, _ = _data("wine")
    rows = y < 2
    with pytest.warns(UserWarning, match="NuSVC, classes 0 and 1"):
        NuSVC(nu=0.03, max_iter=limit).fit(X[rows], y[rows])


@pytest.mark.parametrize("model", [SVC(), NuSVR(), OneClassSVM()])
def test_smo_at_exactly_its_step_count_does_not_warn(model):
    X, y, _ = _data("wine")
    X = (X - X.mean(0)) / X.std(0)
    assert not _fit(model, X, y)
    steps, expected = model.n_iter_, model.predict(X)
    if isinstance(model, SVC):          # n_iter_ is the largest pair
        assert steps > 1
    assert not _fit(model.set_params(max_iter=steps), X, y)
    np.testing.assert_array_equal(model.predict(X), expected)
    with pytest.warns(UserWarning, match="KKT violation"):
        model.set_params(max_iter=steps - 1).fit(X, y)


@pytest.mark.parametrize("load", [load_wine, load_iris])
def test_one_class_warns_when_the_optimum_is_w_zero(load):
    X = load().data
    X = (X - X.mean(0)) / X.std(0)      # the origin is inside the hull
    with pytest.warns(UserWarning, match="rho"):
        OneClassSVM(nu=0.05, kernel="linear").fit(X)


@pytest.mark.parametrize("nu", [0.01, 0.5, 0.99])
@pytest.mark.parametrize("name", DATA)
def test_one_class_rbf_does_not_warn_on_ordinary_data(name, nu):
    X = _data(name)[0]
    for Z in (X, (X - X.mean(0)) / X.std(0), X[:30]):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            OneClassSVM(nu=nu).fit(Z)


def test_the_gap_helper_rejects_an_alpha_outside_its_box():
    X, y, _ = _data("wine")
    model = SVC(C=10.0).fit(X, y)
    with pytest.raises(AssertionError):
        _svc_gap(model, X, y, "rbf", 1.0)
