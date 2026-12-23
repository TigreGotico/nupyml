"""G3: mathematical optimization solvers.

Each solver is checked against a problem with a known answer: an LP against its
vertex optimum, the QP against a box-clipped unconstrained solution, CG against a
direct solve, the proximal lasso solvers against the true sparse support, and the
derivative-free methods against Rosenbrock / a shifted sphere.
"""
import numpy as np
import pytest
from scipy.optimize import linprog

from nupyml.optimize import (linprog_simplex, quadratic_program,
                            conjugate_gradient, fista, soft_threshold,
                            lasso_fista, admm_lasso, nelder_mead,
                            simulated_annealing, particle_swarm)
from nupyml.optimize.linprog_simplex import _walk


def test_linprog_finds_the_vertex_optimum():
    # max x+y  (min -x-y)  s.t. x+2y<=14, -3x+y<=0, x-y<=2, x,y>=0  ->  (6,4)
    x, val = linprog_simplex([-1, -1], [[1, 2], [-3, 1], [1, -1]], [14, 0, 2])
    assert np.allclose(x, [6, 4], atol=1e-6)
    assert val == pytest.approx(-10.0)
    # the solution is feasible
    assert np.all(np.array([[1, 2], [-3, 1], [1, -1]]) @ x <= np.array([14, 0, 2]) + 1e-6)


def test_linprog_detects_unboundedness():
    with pytest.raises(ValueError):
        linprog_simplex([-1.0], [[-1.0]], [0.0])     # min -x s.t. -x<=0 -> unbounded


def test_quadratic_program_respects_constraints():
    # min 0.5||x||^2 - [1,2]x ; unconstrained optimum is (1,2), box-capped at 0.5
    P = np.eye(2); q = [-1.0, -2.0]
    x = quadratic_program(P, q, G=[[1, 0], [0, 1]], h=[0.5, 0.5])
    assert np.allclose(x, [0.5, 0.5], atol=1e-6)
    # an unconstrained QP hits the analytic solution
    x2 = quadratic_program(P, q)
    assert np.allclose(x2, [1.0, 2.0], atol=1e-8)


def test_conjugate_gradient_solves_spd_system():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    x = conjugate_gradient(A, b)
    assert np.allclose(A @ x, b, atol=1e-8)
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-8)


def test_soft_threshold_shrinks_and_clamps():
    assert soft_threshold(np.array([5.0, -0.3, 0.8]), 1.0).tolist() == [4.0, 0.0, 0.0]


@pytest.mark.parametrize("solver", [lasso_fista, admm_lasso],
                         ids=["fista", "admm"])
def test_proximal_lasso_recovers_sparse_support(solver):
    rng = np.random.RandomState(0)
    X = rng.randn(100, 20)
    w_true = np.zeros(20); w_true[[1, 5, 10]] = [3.0, -2.0, 1.0]
    y = X @ w_true + 0.1 * rng.randn(100)
    w = solver(X, y, alpha=5.0)
    support = set(np.where(np.abs(w) > 0.1)[0])
    assert support == {1, 5, 10}                     # exact support recovery


def test_fista_matches_a_smooth_quadratic_minimum():
    # min 0.5||x - t||^2 with no penalty (prox = identity) -> x == t
    t = np.array([3.0, -1.0, 2.0])
    x = fista(grad_f=lambda x: x - t, prox=lambda x, s: x, x0=np.zeros(3),
              L=1.0, n_iter=200)
    assert np.allclose(x, t, atol=1e-3)


def test_nelder_mead_minimises_rosenbrock():
    rosen = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
    x, f = nelder_mead(rosen, [-1.0, 1.0], max_iter=2000)
    assert np.allclose(x, [1.0, 1.0], atol=1e-2)
    assert f < 1e-4


def test_simulated_annealing_finds_shifted_sphere_minimum():
    f = lambda x: np.sum((x - np.array([2.0, -3.0])) ** 2)
    x, val = simulated_annealing(f, [0.0, 0.0], bounds=(-5, 5), random_state=0)
    assert val < 0.05
    assert np.allclose(x, [2.0, -3.0], atol=0.3)


def test_particle_swarm_escapes_to_global_minimum():
    # a multi-modal function where greedy descent would get stuck
    f = lambda x: np.sum(x ** 2) - 5 * np.cos(2 * x[0]) - 5 * np.cos(2 * x[1])
    x, val = particle_swarm(f, ([-5, -5], [5, 5]), random_state=0)
    assert np.allclose(x, [0.0, 0.0], atol=0.2)      # global min at the origin


def test_linprog_with_a_negative_bound_starts_from_phase_one():
    x, value = linprog_simplex([1.0], [[-1.0]], [-2.0])             # x >= 2
    assert x.tolist() == [2.0] and value == 2.0


def test_linprog_reports_an_infeasible_problem():
    with pytest.raises(ValueError, match="infeasible"):
        linprog_simplex([1.0], [[1.0], [-1.0]], [1.0, -2.0])        # x <= 1, x >= 2


def test_linprog_reports_a_walk_that_was_cut_short():
    problem = [-1, -1], [[1, 2], [-3, 1], [1, -1]], [14, 0, 2]
    with pytest.raises(RuntimeError, match="after 1 simplex pivots"):
        linprog_simplex(*problem, max_iter=1)


def test_linprog_solves_an_equality_written_as_two_rows():
    c, a = np.array([3.0, 1.0, 2.0]), np.array([[1.0, 1.0, 1.0]])
    x, value = linprog_simplex(c, np.vstack([a, -a, -a]), [4.0, -4.0, -4.0])
    assert np.allclose(x, [0, 4, 0]) and value == pytest.approx(4.0)


def test_linprog_agrees_with_scipy():
    """Small integers give many ties, degenerate vertices and all three endings."""
    rng = np.random.RandomState(0)
    endings = {0: "optimal", 2: "infeasible", 3: "unbounded"}
    seen = {name: 0 for name in endings.values()}
    for trial in range(400):
        m, n = rng.randint(1, 7), rng.randint(1, 6)
        if trial % 2:
            A, b, c = rng.randn(m, n), rng.randn(m), rng.randn(n)
        else:
            A, b, c = (rng.randint(-3, 4, s).astype(float) for s in [(m, n), m, n])
        # presolve can answer "infeasible or unbounded"
        reference = linprog(c, A, b, options={"presolve": False})
        if reference.status not in endings:
            continue
        expected = endings[reference.status]
        seen[expected] += 1
        if expected != "optimal":
            with pytest.raises(ValueError, match=expected):
                linprog_simplex(c, A, b)
            continue
        x, value = linprog_simplex(c, A, b)
        assert value == pytest.approx(reference.fun, abs=1e-8)
        assert np.all(A @ x <= b + 1e-8) and np.all(x >= -1e-9)
    assert min(seen.values()) > 50 and sum(seen.values()) > 390


def test_linprog_breaks_a_tie_by_the_lowest_variable():
    """Bland (1977): among rows with the smallest ratio, the basic variable with the
    lowest index leaves. Here variable 1 is basic in the second row."""
    tableau = np.array([[1.0, 0.0, 1.0, 0.0],
                        [1.0, 1.0, 0.0, 0.0],
                        [-1.0, 0.0, 0.0, 0.0]])
    basis = [2, 1]
    _walk(tableau, basis, max_iter=5)
    assert basis == [2, 0]


def test_linprog_finds_a_contradiction_beside_a_large_bound():
    A = [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0]]                       # x >= 1, x <= 0.5
    for bound in (1e3, 1e6, 1e9):
        with pytest.raises(ValueError, match="infeasible"):
            linprog_simplex([1.0, 1.0], A, [-1.0, 0.5, -bound])      # y >= bound
        x, _ = linprog_simplex([1.0, 1.0], A, [-0.25, 0.5, -bound])
        assert np.allclose(x, [0.25, bound], rtol=1e-12)


def test_linprog_does_not_depend_on_the_units():
    """Rows, columns and the cost in units from 1e-6 to 1e6."""
    rng = np.random.RandomState(0)
    for _ in range(100):
        m, n = rng.randint(2, 7), rng.randint(2, 6)
        A, inside = rng.randn(m, n), rng.rand(n)
        b = A @ inside + rng.rand(m)
        c = rng.rand(n) - A.T @ rng.rand(m)                 # a dual point: bounded below
        expected = linprog(c, A, b).fun
        row, col = 10.0 ** rng.randint(-6, 7, m), 10.0 ** rng.randint(-6, 7, n)
        x, value = linprog_simplex(c * col, A * row[:, None] * col, b * row)
        assert value == pytest.approx(expected, rel=1e-7, abs=1e-9)
        assert np.all(A @ (x * col) <= b + 1e-8)
        _, small = linprog_simplex(1e-12 * c, A, b)
        assert 1e12 * small == pytest.approx(expected, rel=1e-7, abs=1e-9)
