"""L8: numerical optimization v4 -- SLSQP, augmented Lagrangian, SVRG/SAGA, mirror
descent, proximal Newton.

SLSQP and the augmented Lagrangian solve equality-constrained problems to the known
optimum; SVRG and SAGA reach the least-squares solution of a finite sum; mirror
descent stays on the simplex and finds the target; proximal Newton recovers a sparse
solution.
"""
import os
import platform
import signal
import subprocess
import sys

import numpy as np
import pytest
from scipy.optimize import brentq, minimize

from nupyml.optimize import (slsqp, augmented_lagrangian, svrg, saga,
                             mirror_descent, proximal_newton)


def test_slsqp_equality_constrained():
    f = lambda x: x @ x
    g = lambda x: 2 * x
    x = slsqp(f, g, np.array([2.0, -1.0]),
              eq_constraint=lambda x: np.array([x[0] + x[1] - 1]),
              eq_jac=lambda x: np.array([[1.0, 1.0]]))
    assert np.allclose(x, [0.5, 0.5], atol=1e-4)


def test_augmented_lagrangian_equality_constrained():
    f = lambda x: x @ x
    g = lambda x: 2 * x
    x = augmented_lagrangian(f, g, np.array([0.0, 0.0]),
                             constraint=lambda x: np.array([x[0] + 2 * x[1] - 4]),
                             constraint_jac=lambda x: np.array([[1.0, 2.0]]),
                             max_inner=300)
    assert np.allclose(x, [0.8, 1.6], atol=1e-2)          # min ||x||^2 on the line


def test_svrg_and_saga_reach_least_squares():
    rng = np.random.RandomState(0)
    A = rng.randn(50, 5); w = rng.randn(5); b = A @ w
    grad_i = lambda x, i: 2 * A[i] * (A[i] @ x - b[i])
    ols = np.linalg.lstsq(A, b, rcond=None)[0]
    xs = svrg(grad_i, np.zeros(5), 50, lr=0.02, epochs=60, random_state=0)
    xa = saga(grad_i, np.zeros(5), 50, lr=0.02, epochs=60, random_state=0)
    assert np.linalg.norm(xs - ols) < 1e-3
    assert np.linalg.norm(xa - ols) < 1e-3


def test_mirror_descent_stays_on_simplex():
    target = np.array([0.6, 0.3, 0.1])
    x = mirror_descent(lambda x: 2 * (x - target), np.ones(3) / 3, eta=0.5,
                       max_iter=1000)
    assert abs(x.sum() - 1.0) < 1e-6 and np.all(x >= 0)   # feasible on the simplex
    assert np.allclose(x, target, atol=0.02)


def test_proximal_newton_recovers_sparse():
    rng = np.random.RandomState(0)
    A = rng.randn(80, 10)
    w_true = np.array([3., 0, 0, -2, 0, 0, 0, 1, 0, 0])
    b = A @ w_true
    sg = lambda w: A.T @ (A @ w - b) / len(b)
    sh = lambda w: A.T @ A / len(b)
    w = proximal_newton(sg, sh, np.zeros(10), l1=0.05)
    assert (np.abs(w) < 1e-6).sum() >= 6                  # the true zeros
    assert w[0] > 1 and w[3] < -1


def test_slsqp_finds_the_lowest_point_of_a_sphere():
    """``f = c . x`` is linear, so all curvature is in the constraint. On the sphere
    ``|x|^2 = 2`` the minimum is ``-sqrt(2) c / |c|``."""
    rng = np.random.RandomState(0)
    for _ in range(40):
        n = rng.randint(2, 6)
        c, start = rng.randn(n), rng.randn(n)
        calls = []

        def grad(x):
            calls.append(1)
            return c

        x = slsqp(lambda x: c @ x, grad, start, lambda x: np.array([x @ x - 2.0]),
                  lambda x: 2 * x[None])
        assert np.allclose(x, -np.sqrt(2) * c / np.linalg.norm(c), atol=1e-6)
        assert len(calls) < 60


def test_slsqp_agrees_with_scipy_on_two_curved_constraints():
    rng = np.random.RandomState(1)
    for _ in range(20):
        target = rng.randn(4)
        f, g = lambda x: np.sum((x - target) ** 4), lambda x: 4 * (x - target) ** 3
        con = lambda x: np.array([x @ x - 4.0, x[0] * x[1] - 1.0])
        jac = lambda x: np.array([2 * x, [x[1], x[0], 0.0, 0.0]])
        start = np.array([1.2, 1.0, 0.5, -0.5])
        reference = minimize(f, start, jac=g, method="SLSQP", options={"ftol": 1e-13},
                             constraints={"type": "eq", "fun": con, "jac": jac})
        x = slsqp(f, g, start, con, jac)
        assert np.abs(con(x)).max() < 1e-6
        assert f(x) <= reference.fun + 1e-5


@pytest.mark.parametrize("weights", [(1, 1), (1e-3, 1e3), (1e3, 1e-3)])
def test_slsqp_finds_the_lowest_point_of_a_large_circle(weights):
    """A sphere of radius 1000 cut by a plane through 0. The minimum of the sum of ``x``
    is at ``-1000 p / |p|``, with ``p`` the ones projected on the plane."""
    w, a = np.array(weights), np.array([1.0, -2.0, 0.5])
    p = 1 - a * a.sum() / (a @ a)
    for seed in range(20):
        x = slsqp(np.sum, np.ones_like, np.random.RandomState(seed).randn(3),
                  lambda x: w * np.array([x @ x - 1e6, a @ x]),
                  lambda x: w[:, None] * np.array([2 * x, a]))
        assert np.allclose(x, -1000 * p / np.linalg.norm(p), rtol=1e-8)


@pytest.mark.parametrize("weights", [(1e-3, 1e3), (1e3, 1e-3), (1e3, 1e3)])
def test_slsqp_gives_the_same_answer_for_scaled_constraints(weights):
    w, rng = np.array(weights), np.random.RandomState(1)
    con = lambda x: np.array([x @ x - 4.0, x[0] * x[1] - 1.0])
    jac = lambda x: np.array([2 * x, [x[1], x[0], 0.0, 0.0]])
    start = np.array([1.2, 1.0, 0.5, -0.5])
    for _ in range(20):
        target = rng.randn(4)
        f, g = lambda x: np.sum((x - target) ** 4), lambda x: 4 * (x - target) ** 3
        reference = minimize(f, start, jac=g, method="SLSQP", options={"ftol": 1e-13},
                             constraints={"type": "eq", "fun": con, "jac": jac})
        x = slsqp(f, g, start, lambda x: w * con(x), lambda x: w[:, None] * jac(x))
        np.testing.assert_allclose(x, slsqp(f, g, start, con, jac), atol=1e-6)
        assert np.abs(con(x)).max() < 1e-6
        assert f(x) <= reference.fun + 1e-5


def test_slsqp_passes_a_point_where_one_gradient_almost_vanishes():
    """The first constraint is flat near ``x0 = 0``, between the start and its root. The
    minimum is the point of the circle at that root nearest to ``goal``."""
    for seed in range(100):
        rng = np.random.RandomState(seed)
        goal, flat = 2 * rng.randn(3), 10 ** rng.uniform(-4, -1)
        x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal),
                  np.array([-1.0, 0, 0]) + 0.5 * rng.randn(3),
                  lambda x: np.array([x[0] ** 3 + flat * x[0] - 1, x @ x - 4]),
                  lambda x: np.array([[3 * x[0] ** 2 + flat, 0, 0], 2 * x]))
        root = brentq(lambda t: t ** 3 + flat * t - 1, 0, 1, xtol=1e-14)
        circle = np.sqrt(4 - root ** 2) * goal[1:] / np.linalg.norm(goal[1:])
        assert np.allclose(x, [root, *circle], atol=1e-5)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_slsqp_does_not_stop_where_the_gradient_is_large():
    """From this start the model of the curvature and the multipliers can grow without
    limit. The steps are then short, far from an optimum."""
    r = np.random.RandomState(2889)
    n, m = r.randint(2, 9), 2
    r.randint(1, min(n, 4)), r.randn(n, n)
    goal, feasible, A = 2 * r.randn(n), r.randn(n), r.randn(m, n)
    C = r.randn(m, n) * (r.rand(m) < 0.6)[:, None]
    start = feasible + 0.7 * r.randn(n)
    b = A @ feasible + C @ feasible ** 2
    grad = lambda x: 4 * (x - goal) ** 3 + 0.2 * x
    for seed in range(60):
        w = 10 ** np.random.RandomState(seed).uniform(-2, 2, m)
        try:
            x = slsqp(lambda x: np.sum((x - goal) ** 4) + 0.1 * x @ x, grad, start,
                      lambda x: w * (A @ x + C @ x ** 2 - b),
                      lambda x: w[:, None] * (A + 2 * C * x))
        except RuntimeError:
            continue
        J = A + 2 * C * x
        left = grad(x) + J.T @ np.linalg.lstsq(J.T, -grad(x), rcond=None)[0]
        assert np.abs(left).max() < 1e-4 * np.abs(grad(x)).max()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("far", [1.0, 100.0])
def test_slsqp_does_not_forget_a_large_gradient_beside_a_larger_one(far):
    """``f`` times 1e8, so that the first steps are far too long and pass a point with a
    gradient of 1e30 and more. A gradient of 1e10 at a short step is still large."""
    for seed in range(60):
        r = np.random.RandomState(seed)
        n = r.randint(2, 8)
        goal, feasible, a, c = 2 * r.randn(n), r.randn(n), r.randn(n), r.randn(n)
        grad = lambda x: 1e8 * (4 * (x - goal) ** 3 + 0.2 * x)
        try:
            x = slsqp(lambda x: 1e8 * (np.sum((x - goal) ** 4) + 0.1 * x @ x), grad,
                      feasible + far * r.randn(n),
                      lambda x: np.array([a @ (x - feasible) + c @ (x ** 2 - feasible ** 2)]),
                      lambda x: (a + 2 * c * x)[None])
        except RuntimeError:
            continue
        g, normal = grad(x), a + 2 * c * x
        left = g - normal * (normal @ g) / (normal @ normal)
        assert np.abs(left).max() < 1e-4 * np.abs(g).max()


def test_slsqp_raises_for_a_second_short_step_with_a_large_gradient(monkeypatch):
    """A solver that only gives short steps: the BFGS matrix starts again once, and the
    second such step is an error, not a point."""
    def short(matrix, rhs):
        return np.array([1e-12, 0.0, 3.0])              # the step, then the multiplier

    monkeypatch.setattr(np.linalg, "solve", short)
    with pytest.raises(RuntimeError, match="Lagrangian is large"):
        _linear_on(lambda x: np.array([x[0]]), lambda x: np.array([[1.0, 0.0]]),
                   [0.3, -0.7])


@pytest.mark.parametrize("distance, accepted", [(5e-8, True), (1e-3, False)])
def test_slsqp_takes_a_second_short_step_only_near_the_zero_of_the_gradient(
        monkeypatch, distance, accepted):
    """``f = |x - (1, 0)|^2 / 2`` has curvature 1, so the gradient at the start is its
    distance to the optimum. The search takes up to ``10 tol (1 + |x|)``, here 2e-7.
    A solver that only gives short steps keeps the search at the start."""
    monkeypatch.setattr(np.linalg, "solve", lambda matrix, rhs: np.array([1e-12, 0.0, 0.0]))
    goal, start = np.array([1.0, 0.0]), np.array([1.0 + distance, 0.0])

    def search():
        return slsqp(lambda x: (x - goal) @ (x - goal) / 2, lambda x: x - goal, start,
                     lambda x: x[1:], lambda x: np.array([[0.0, 1.0]]))

    if accepted:
        np.testing.assert_array_equal(search(), start)
    else:
        with pytest.raises(RuntimeError, match="Lagrangian is large"):
            search()


@pytest.mark.parametrize("seed", [4, 6, 13])
def test_slsqp_takes_an_optimum_where_the_gradient_is_small_beside_no_other(seed):
    """The start is beside an optimum where the gradient of ``f`` vanishes, so each
    gradient that the search sees is small. Two short steps with one are no error."""
    rng = np.random.RandomState(seed)
    n = rng.randint(2, 7)
    a, M, goal = rng.randn(n), rng.randn(n, n), 2 * rng.randn(n)
    Q = M @ M.T / n + np.eye(n)
    x = slsqp(lambda x: 1e8 * (x - goal) @ Q @ (x - goal), lambda x: 2e8 * Q @ (x - goal),
              goal + 1e-10 * rng.randn(n), lambda x: np.array([x @ x - goal @ goal, a @ x - a @ goal]),
              lambda x: np.array([2 * x, a]))
    np.testing.assert_allclose(x, goal, atol=1e-6)


@pytest.mark.parametrize("row, value, start", [
    ([6, -9, 6], 0.2, [0.25, 1.0, 0.5]),
    ([-5, -1, -3], 0.6, [1.5, 1.25, -1.75]),
    ([4, 5, 4], 0.2, [0.25, -2.0, -0.5]),
])
def test_slsqp_allows_the_rounding_of_the_constraint_at_a_large_x(row, value, start):
    """``f`` is near 0 at the optimum while ``x`` is near 1e10, so only the constraint
    shows the size of the rounding error. No product here uses BLAS."""
    a = np.array(row, float)
    big = {6: 7.75e9, -5: 8.7e10, 4: 1.7e9}[row[0]]
    goal = big * np.array([1.0, 2.0, 3.0])
    total = (a * goal).sum() + value
    x = slsqp(lambda x: ((x - goal) ** 2).sum(), lambda x: 2 * (x - goal),
              goal + np.array(start), lambda x: np.array([(a * x).sum() - total]),
              lambda x: a[None])
    nearest = goal + a * (total - (a * goal).sum()) / (a * a).sum()
    np.testing.assert_allclose(x, nearest, rtol=1e-11)


@pytest.mark.parametrize("row, big, aside, start", [
    ([2, -6, 1], 3.8e8, [-14, -23, 0], [-1.0, -1.25, -0.25]),
    ([-9, -7, -1], 6.8e8, [-91, -11, -13], [1.5, -0.75, 0.75]),
    ([-1, -8, -4], 8.1e8, [57, -74, -27], [0.5, -0.25, 0.0]),
])
def test_slsqp_allows_the_rounding_of_f_at_a_small_x(row, big, aside, start):
    """The goal is far from the plane through 0 along its normal, so ``f`` is near 1e19
    while ``x`` is near 1: only ``f`` shows the size of the rounding error."""
    a, t = np.array(row, float), np.array(aside) / 70
    goal = big * a + t
    x = slsqp(lambda x: ((x - goal) ** 2).sum(), lambda x: 2 * (x - goal), np.array(start),
              lambda x: np.array([(a * x).sum()]), lambda x: a[None])
    np.testing.assert_allclose(x, t - a * (a * t).sum() / (a * a).sum(), atol=1e-5)


@pytest.mark.parametrize("row, value", [
    ([1, 2, -8], 5.4e9), ([-5, 8, 4], 2.7e9), ([1, 4, 9], 5.82e9),
])
def test_slsqp_takes_a_gain_that_the_merit_value_cannot_show(row, value):
    """``f`` is near 1e17 or more, so its rounding error hides the last steps. The optimum
    is the point of the plane nearest to ``goal``. No product here uses BLAS."""
    a, goal = np.array(row, float), np.array([1.0, 2.0, -0.5])
    x = slsqp(lambda x: ((x - goal) ** 2).sum(), lambda x: 2 * (x - goal), np.zeros(3),
              lambda x: np.array([(a * x).sum() - value]), lambda x: a[None])
    nearest = goal + a * (value - (a * goal).sum()) / (a * a).sum()
    np.testing.assert_allclose(x, nearest, rtol=1e-11)


def _linear_on(con, jac, start, **options):
    """Minimise the sum of ``x`` on the constraint."""
    return slsqp(np.sum, np.ones_like, np.array(start), con, jac, **options)


@pytest.mark.parametrize("con, jac, message", [
    pytest.param(lambda x: np.array([x @ x + 1]), lambda x: 2 * x[None],
                 "grew without limit|no optimum", id="no real point"),
    pytest.param(lambda x: np.array([x @ x - 1, x[0] + x[1] - 5]),
                 lambda x: np.array([2 * x, [1.0, 1.0]]), "grew without limit",
                 id="circle and far line"),
    pytest.param(lambda x: np.array([x[0] - 1, x[0] - 2]),
                 lambda x: np.array([[1.0, 0.0], [1.0, 0.0]]), "not independent",
                 id="parallel lines"),
    pytest.param(lambda x: np.array([x[0] - 1]), lambda x: np.array([[1.0, 0.0]]),
                 "no lower bound|no optimum", id="unbounded"),
])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_slsqp_raises_when_there_is_no_optimum(con, jac, message):
    with pytest.raises(RuntimeError, match=message):
        _linear_on(con, jac, [0.3, -0.7])


def _raising(matrix, rhs):
    raise np.linalg.LinAlgError("Singular matrix")


@pytest.mark.parametrize("solve", [
    _raising,
    lambda matrix, rhs: np.full_like(rhs, np.inf),
    lambda matrix, rhs: np.full_like(rhs, np.nan),
], ids=["raises", "inf", "nan"])
@pytest.mark.parametrize("con, jac, message", [
    (lambda x: np.array([x @ x - 1, x[0] + x[1] - 5]),
     lambda x: np.array([2 * x, [1.0, 1.0]]), "grew without limit"),
    (lambda x: np.array([x[0] - 1, x[0] - 2]),
     lambda x: np.array([[1.0, 0.0], [1.0, 0.0]]), "not independent"),
], ids=["independent gradients", "dependent gradients"])
def test_slsqp_names_the_same_cause_however_the_solver_fails(monkeypatch, solve,
                                                            con, jac, message):
    monkeypatch.setattr(np.linalg, "solve", solve)
    with pytest.raises(RuntimeError, match=message):
        _linear_on(con, jac, [0.3, -0.7])


def test_slsqp_does_not_step_with_dependent_gradients(monkeypatch):
    """A kernel can return huge finite numbers for a singular system."""
    monkeypatch.setattr(np.linalg, "solve", lambda matrix, rhs: np.full_like(rhs, 1e17))
    with pytest.raises(RuntimeError, match="not independent"):
        _linear_on(lambda x: np.array([x[0] + x[1], 3 * x[0] + 3 * x[1] - 1]),
                   lambda x: np.array([[1.0, 1.0], [3.0, 3.0]]), [0.3, -0.7])


@pytest.mark.parametrize("rows, values", [
    ([[1, 1, 1], [1, 1, 1]], [1, 1]),
    ([[1, 2, 3], [0.1, 0.2, 0.3]], [1, 0.1]),
    ([[1, 1, 0], [0, 1, 1], [1, 2, 1]], [1, 2, 3]),
    ([[1, 1, 1], [0, 0, 0]], [1, 0]),
], ids=["row twice", "row and a tenth of it", "sum of two rows", "zero row"])
def test_slsqp_allows_a_constraint_that_follows_from_the_others(rows, values):
    """The optimum is the point of the plane nearest to ``goal``."""
    A, b, goal = np.array(rows, float), np.array(values, float), np.array([1.0, 2.0, -0.5])
    nearest = goal + np.linalg.pinv(A) @ (b - A @ goal)
    for seed in range(5):
        x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal),
                  np.random.RandomState(seed).normal(size=3), lambda x: A @ x - b,
                  lambda x: A)
        assert np.allclose(x, nearest, atol=1e-7)


@pytest.mark.parametrize("values, start", [
    ([0, 5], [1e10, 2.5]),
    ([1e9, 1e9 + 5], [1e9 + 2.5, 0]),
], ids=["beside a large variable", "between large values"])
def test_slsqp_raises_for_a_contradiction_at_a_large_x(values, start):
    """The start is midway between the two planes, where the combined step is zero."""
    row = [0.0, 1.0] if values[0] == 0 else [1.0, 0.0]
    A, b, goal = np.array([row, row]), np.array(values, float), np.array(start, float)
    with pytest.raises(RuntimeError, match="not independent here, and no step"):
        slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal), goal,
              lambda x: A @ x - b, lambda x: A)


@pytest.mark.parametrize("tol", [1e-8, 1e-15])
def test_slsqp_allows_a_redundant_constraint_with_a_large_value(tol):
    """From 0, the rounding error of the two gaps is far above ``tol``."""
    A, goal = np.array([[1, 2, 3], [0.1, 0.2, 0.3]]), np.array([1.0, 2.0, -0.5])
    b = np.array([1e9, 1e8])
    nearest = goal + np.linalg.pinv(A[:1]) @ (b[:1] - A[:1] @ goal)
    x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal), np.zeros(3),
              lambda x: A @ x - b, lambda x: A, tol=tol)
    assert np.allclose(x, nearest, rtol=1e-9)


def test_slsqp_allows_a_curved_constraint_twice():
    goal = np.array([1.0, 2.0, -0.5])
    x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal),
              np.array([0.3, -0.7, 1.0]), lambda x: np.array([x @ x - 1, 2 * (x @ x) - 2]),
              lambda x: np.array([2 * x, 4 * x]))
    assert np.allclose(x, goal / np.linalg.norm(goal), atol=1e-7)


def test_slsqp_takes_gradients_of_very_different_lengths():
    """Rows of length 1 and 1e-20 are independent: ``x0 = 1`` and ``x1 = 2``."""
    x = slsqp(lambda x: x @ x, lambda x: 2 * x, np.zeros(2),
              lambda x: np.array([x[0] - 1, 1e-20 * (x[1] - 2)]),
              lambda x: np.array([[1.0, 0.0], [0.0, 1e-20]]))
    assert np.allclose(x, [1.0, 2.0])


CIRCLE_AND_FAR_LINE = """
import numpy as np
from nupyml.optimize import slsqp
con = lambda x: np.array([x @ x - 1, x[0] + x[1] - 5])
jac = lambda x: np.array([2 * x, [1.0, 1.0]])
try:
    slsqp(np.sum, np.ones_like, np.array([0.3, -0.7]), con, jac)
except RuntimeError as error:
    print(error)
"""


@pytest.mark.parametrize("kernel", ["Haswell", "SkylakeX"])
def test_slsqp_message_does_not_depend_on_the_openblas_kernel(kernel):
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    if "openblas" not in blas or platform.machine() not in ("x86_64", "AMD64"):
        pytest.skip("OPENBLAS_CORETYPE works only for OpenBLAS on x86-64")
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", CIRCLE_AND_FAR_LINE],
                         env={**os.environ, "OPENBLAS_CORETYPE": kernel},
                         capture_output=True, text=True)
    if run.returncode == -signal.SIGILL:
        pytest.skip(f"this processor cannot run the {kernel} kernel")
    assert run.returncode == 0, run.stderr
    assert "grew without limit" in run.stdout


def test_slsqp_raises_when_max_iter_is_too_small():
    con, jac = lambda x: np.array([x @ x - 2.0]), lambda x: 2 * x[None]
    with pytest.raises(RuntimeError, match="after 3 steps"):
        _linear_on(con, jac, [1.0, 0.2], max_iter=3)
    assert np.allclose(_linear_on(con, jac, [1.0, 0.2]), [-1.0, -1.0], atol=1e-6)


def test_slsqp_without_constraints():
    goal = np.array([3.0, -1.0, 0.5])
    x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal), np.zeros(3),
              lambda x: np.zeros(0), lambda x: np.zeros((0, 3)))
    assert np.allclose(x, goal, atol=1e-7)


@pytest.mark.parametrize("size", [1.0, 1e9])
def test_slsqp_finds_a_large_solution(size):
    """The point of the sphere ``|x| = 2 size`` nearest to ``goal`` is on the line from 0
    to ``goal``."""
    rng = np.random.RandomState(3)
    for _ in range(100):
        n = rng.randint(2, 6)
        goal, start = 3 * size * rng.randn(n), size * rng.randn(n)
        x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal), start,
                  lambda x: np.array([x @ x - 4 * size ** 2]), lambda x: 2 * x[None])
        assert np.allclose(x / size, 2 * goal / np.linalg.norm(goal), atol=1e-6)


@pytest.mark.parametrize("steepness", [1.0, 1e-7])
def test_slsqp_does_not_stop_at_a_large_start(steepness):
    """The first step is about as long as the gradient, which is small beside ``x`` near
    1e9. The second gradient is below the rounding error of ``x``."""
    size, slope = 1e9, steepness * np.array([1.0, 2.0, 2.0])
    x = slsqp(lambda x: slope @ x, lambda x: slope, size * np.array([1.0, -0.5, 2.0]),
              lambda x: np.array([x @ x - 9 * size ** 2]), lambda x: 2 * x[None])
    assert np.allclose(x / size, [-1.0, -2.0, -2.0], atol=1e-6)


def test_slsqp_stops_at_the_rounding_error_of_x():
    """The point of ``a . x = a . goal + a . a`` nearest to ``goal`` is ``goal + a``, and
    ``a . x`` is only exact to about 1e-6."""
    a = np.array([1.0, 2.0, 3.0]) / 7
    goal = 1e9 * np.array([1.1, 1.3, 1.7])
    x = slsqp(lambda x: np.sum((x - goal) ** 2), lambda x: 2 * (x - goal),
              goal + np.array([0.3, -0.8, 0.6]),
              lambda x: np.array([a @ x - (a @ goal + a @ a)]), lambda x: a[None])
    assert np.allclose(x - goal, a, atol=1e-5)


def _points(f, slope, con, jac, max_iter):
    """The points where the search takes the gradient."""
    seen = []

    def grad(x):
        seen.append(x[0])
        return np.array([slope])

    with pytest.raises(RuntimeError, match="steps"):
        slsqp(f, grad, np.zeros(1), con, jac, max_iter=max_iter)
    return seen


def test_slsqp_damping_keeps_a_fifth_of_the_curvature():
    """``f = -x`` has no curvature. Powell's rule keeps 0.2 of the old value, so each
    step is five times the one before: 1, 5, 25."""
    seen = _points(lambda x: -x[0], -1.0, lambda x: np.zeros(0),
                   lambda x: np.zeros((0, 1)), max_iter=3)
    assert np.allclose(seen, [0.0, 1.0, 6.0, 31.0])


def test_slsqp_does_not_accept_a_step_without_gain():
    """``f = x`` and ``c = x - 1 + x^2 / 2`` from 0: the step is 1, the multiplier -2
    and the merit ``x + 2 |c|``, which is 2 at 0 and at 1. So the step is corrected by
    ``c(1) = 1/2``."""
    seen = _points(lambda x: x[0], 1.0, lambda x: x - 1 + x ** 2 / 2,
                   lambda x: 1 + x[None], max_iter=1)
    assert np.allclose(seen, [0.0, 0.5])


def test_slsqp_lets_a_penalty_weight_fall_only_half_way():
    """``f = x`` and ``c = x - 1 + x^2 / 2`` from 0. The first multiplier is -2, so the
    weight is 2 and the step goes to 0.5. The next multiplier is -0.7: the weight is
    ``(2 + 0.7) / 2 = 1.35``, which takes the full step to 0.75. A weight of 0.7 would
    refuse it."""
    seen = _points(lambda x: x[0], 1.0, lambda x: x - 1 + x ** 2 / 2,
                   lambda x: 1 + x[None], max_iter=2)
    assert np.allclose(seen, [0.0, 0.5, 0.75])
