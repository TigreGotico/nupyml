"""Solve a constrained QP by walking down the MIDDLE of the feasible set"""
import numpy as np

from .linprog_simplex import linprog_simplex


def interior_point_qp(P, q, G=None, h=None, max_iter=100, tol=1e-8):
    """Solve a constrained QP by walking down the MIDDLE of the feasible set
    (Karmarkar lineage).

    Minimise ``0.5 xᵀP x + qᵀx`` subject to ``G x <= h``. The active-set approach
    guesses which constraints bind; interior-point methods avoid the guess entirely.
    They add a LOG-BARRIER that pushes the iterate away from every constraint
    boundary, then relax the barrier toward zero while taking Newton steps on the
    perturbed optimality (KKT) conditions -- so the iterate glides through the strict
    interior and homes in on the solution, active constraints and all, in a
    predictable number of steps. Returns the optimal ``x``.

    The walk needs a point with ``G x < h`` in each row. It starts at ``x = 0`` when
    that is such a point. If not, a linear program finds the start, and a
    ``ValueError`` tells that there is none: the rows contradict each other, or they
    leave no interior (as in ``x <= 1`` with ``-x <= -1``). It stops when the duality
    gap for each row and the gradient of the Lagrangian are below ``tol``, and raises
    ``RuntimeError`` when ``max_iter`` steps do not get there, as with an objective
    that has no lower bound, or when the numbers are so large that the Newton system
    becomes singular.
    """
    P = np.asarray(P, float); q = np.asarray(q, float)
    n = len(q)
    if G is None:
        return np.linalg.solve(P, -q)                    # unconstrained
    G = np.asarray(G, float); h = np.asarray(h, float)
    m = len(h)
    x = np.zeros(n) if np.all(h > 0) else _interior_point(G, h)
    s = h - G @ x                                        # slacks, all > 0
    lam = np.ones(m)                                     # multipliers
    for _ in range(max_iter):
        mu = (s @ lam) / m
        r_dual = P @ x + q + G.T @ lam
        if mu < tol and np.abs(r_dual).max() < tol * (1 + np.abs(q).max()):
            return x
        t = 0.1 * mu                                     # barrier parameter
        # residuals of the perturbed KKT system
        r_cent = s * lam - t
        Sinv = 1.0 / s
        # Schur complement on x
        H = P + G.T @ np.diag(lam * Sinv) @ G
        rhs = G.T @ (Sinv * r_cent) - r_dual
        try:
            dx = np.linalg.solve(H + 1e-9 * np.eye(n), rhs)
        except np.linalg.LinAlgError:
            raise RuntimeError("the Newton system became singular; scale the problem so "
                               "that x and the objective are near 1") from None
        ds = -(G @ dx)                                   # from h - G x = s
        dlam = -Sinv * (r_cent + lam * ds)
        # step length keeping s, lam > 0
        step = 1.0
        for arr, darr in ((s, ds), (lam, dlam)):
            neg = darr < 0
            if np.any(neg):
                step = min(step, 0.99 * np.min(-arr[neg] / darr[neg]))
        x += step * dx; s += step * ds; lam += step * dlam
    raise RuntimeError(f"no optimum after {max_iter} steps; the problem may be unbounded")


def _interior_point(G, h):
    """A point with ``G x < h``: the one with the largest smallest slack, up to 1."""
    # x = 0 has the smallest slack low = min(h) <= 0. Maximise the gain t subject to
    # G(u - v) + t <= h - low and t <= 1 - low, with u, v, t >= 0 and x = u - v.
    m, n = G.shape
    low = h.min()
    A = np.block([[G, -G, np.ones((m, 1))], [np.zeros((1, 2 * n)), np.ones((1, 1))]])
    cost = np.append(np.zeros(2 * n), -1.0)
    z, value = linprog_simplex(cost, A, np.append(h - low, 1 - low),
                               max_iter=100 * (m + n))
    if low - value < 1e-9:
        raise ValueError("no point satisfies G x < h by more than 1e-9")
    return z[:n] - z[n:2 * n]


__all__ = ["interior_point_qp"]
