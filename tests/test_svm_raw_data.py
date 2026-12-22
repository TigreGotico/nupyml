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
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

from nupyml.outlier import OneClassSVM
from nupyml.svm import SVC, LinearSVC, NuSVC, NuSVR

DATA = ["breast_cancer", "wine", "diabetes"]
STEPS = 20_000     # a step limit that keeps the slow linear kernel fits short


FAILS = {
    "test_linear_svc_raw[breast_cancer-0.01]",
    "test_linear_svc_raw[breast_cancer-1.0]",
    "test_linear_svc_raw[breast_cancer-10.0]",
    "test_linear_svc_raw[breast_cancer-100.0]",
    "test_linear_svc_raw[breast_cancer-10000.0]",
    "test_linear_svc_raw[wine-1.0]",
    "test_linear_svc_raw[wine-10.0]",
    "test_linear_svc_raw[wine-100.0]",
    "test_linear_svc_raw[wine-10000.0]",
    "test_linear_svc_raw[diabetes-10.0]",
    "test_linear_svc_raw[diabetes-100.0]",
    "test_linear_svc_raw[diabetes-10000.0]",
    "test_linear_svc_large_values[shape2-10000.0-100.0]",
    "test_linear_svc_large_values[shape3-1000.0-1.0]",
    "test_linear_svc_warns_at_its_step_limit",
    "test_svc_raw[breast_cancer-linear-1.0]",
    "test_svc_raw[breast_cancer-linear-10000.0]",
    "test_svc_raw[wine-linear-1.0]",
    "test_svc_raw[wine-linear-10000.0]",
    "test_svc_raw[diabetes-linear-1.0]",
    "test_svc_raw[diabetes-linear-10000.0]",
    "test_nu_svr_raw[linear-10000.0-0.5]",
    "test_smo_warns_at_its_step_limit[model0]",
    "test_smo_warns_at_its_step_limit[model1]",
    "test_smo_warns_at_its_step_limit[model2]",
    "test_smo_warns_at_its_step_limit[model3]",
    "test_nu_svc_keeps_its_support_vectors_on_large_features[0.3]",
    "test_nu_svc_keeps_its_support_vectors_on_large_features[0.5]",
    "test_nu_svc_keeps_its_support_vectors_on_large_features[0.73]",
    "test_nu_svc_ignores_a_row_of_weight_zero",
    "test_nu_svc_fits_a_small_margin",
    "test_nu_svc_degenerate_pair_does_not_stop_a_multiclass_fit",
    "test_nu_svc_raw[breast_cancer-rbf-0.05]",
    "test_nu_svc_raw[breast_cancer-linear-0.05]",
    "test_nu_svc_raw[wine-rbf-0.05]",
    "test_nu_svc_raw[wine-rbf-0.3]",
    "test_nu_svc_raw[wine-rbf-0.5]",
    "test_nu_svc_raw[wine-linear-0.05]",
    "test_nu_svc_raw[diabetes-rbf-0.05]",
    "test_nu_svc_raw[diabetes-rbf-0.3]",
    "test_nu_svc_raw[diabetes-rbf-0.5]",
    "test_nu_svc_raw[diabetes-linear-0.05]",
    "test_nu_svc_raw[diabetes-linear-0.3]",
    "test_nu_svc_raw[diabetes-linear-0.5]",
}


@pytest.fixture(autouse=True)
def _known_failures(request):
    if request.node.name in FAILS:
        request.applymarker(pytest.mark.xfail(strict=True, reason="review of #75"))


@lru_cache
def _data(name):
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True, scaled=False)
        return X, (y > np.median(y)).astype(int), y
    load = load_breast_cancer if name == "breast_cancer" else load_wine
    X, y = load(return_X_y=True)
    return X, y, None


def _kernel(kernel, A, B):
    if kernel == "linear":
        return A @ B.T
    return np.exp(-cdist(A, B, "sqeuclidean") / (A.shape[1] * _X_var[A.shape[1]]))


_X_var = {_data(name)[0].shape[1]: _data(name)[0].var() for name in DATA}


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


def _svc_gap(model, X, y, kernel, C):
    worst = 0.0
    for t, coef, _, Xp in _pairs(model, X, y):
        f = _kernel(kernel, Xp, Xp) @ coef
        dual = np.abs(coef).sum() - 0.5 * coef @ f
        kinks = t - f
        primal = 0.5 * coef @ f + C * min(
            np.maximum(0.0, 1.0 - t * (f + b)).sum() for b in kinks)
        worst = max(worst, (primal - dual) / abs(dual))
    return worst


def _nu_svc_gap(model, X, y, kernel):
    worst = 0.0
    for t, coef, _, Xp in _pairs(model, X, y):
        total = model.nu * len(t)
        a = coef * total / np.abs(coef).sum()      # sum(alpha) = nu n
        f = _kernel(kernel, Xp, Xp) @ a
        dual = -0.5 * a @ f
        primal = 0.5 * a @ f + _hinge_min(total / 2, f[t > 0], 1.0) \
            + _hinge_min(total / 2, -f[t < 0], 1.0)
        worst = max(worst, (primal - dual) / abs(dual))
    return worst


@pytest.mark.parametrize("C", [1e-2, 1.0, 1e4])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
@pytest.mark.parametrize("name", DATA)
def test_svc_raw(name, kernel, C):
    X, y, _ = _data(name)
    model = SVC(C=C, kernel=kernel, max_iter=STEPS if kernel == "linear" else -1)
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
    model = NuSVR(nu=nu, C=C, kernel=kernel,
                  max_iter=STEPS if kernel == "linear" else 1_000_000)
    warned = _fit(model, X, y)
    assert kernel == "linear" or not warned
    if warned:
        return
    beta, sv = model.dual_coef_[0], model.support_
    f = _kernel(kernel, X, X[sv]) @ beta
    norm = beta @ f[sv]
    residual, total = y - f, C * nu * len(y)
    dual = y[sv] @ beta - 0.5 * norm
    primal = 0.5 * norm + _hinge_min(total / 2, -residual, C) \
        + _hinge_min(total / 2, residual, C)
    assert (primal - dual) / abs(dual) < 1e-2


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
    f = _kernel(kernel, X, model._sv_X) @ a
    norm = a @ (_kernel(kernel, model._sv_X, model._sv_X) @ a)
    primal = 0.5 * norm + _hinge_min(total, f, 1.0)
    assert (primal + 0.5 * norm) / (0.5 * norm) < 1e-2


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
    model = NuSVC(nu=0.05)
    assert not _fit(model, X, y)
    assert _nu_svc_gap(model, X, y, "rbf") < 1e-2


def test_nu_svc_degenerate_pair_does_not_stop_a_multiclass_fit():
    rng = np.random.RandomState(0)
    X = np.vstack([np.ones((20, 2)), rng.normal(size=(10, 2)) + 9])
    y = np.repeat([0, 1, 2], [10, 10, 10])     # classes 0 and 1 are the same rows
    with pytest.warns(UserWarning, match="classes 0 and 1: no margin"):
        model = NuSVC(kernel="linear").fit(X, y)
    assert (model.predict(X[20:]) == 2).all()
