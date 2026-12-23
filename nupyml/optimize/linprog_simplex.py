"""Minimise ``c·x`` subject to ``A_ub x <= b_ub`` and ``x >= 0``."""
import numpy as np


def linprog_simplex(c, A_ub, b_ub, max_iter=1000):
    """Minimise ``c·x`` subject to ``A_ub x <= b_ub`` and ``x >= 0``.

    THE SIMPLEX IDEA
    ----------------
    The feasible region of an LP is a polytope, and the optimum (if finite) sits
    at a VERTEX. Simplex walks from vertex to adjacent vertex, each step along an
    edge that lowers the objective, until no improving edge remains. Mechanically
    it pivots a tableau: pick an entering variable with negative reduced cost, a
    leaving variable by the min-ratio test (the first constraint that binds), and
    pivot. Slack variables turn the ``<=`` rows into equalities. Bland's rule (the
    lowest index enters, and the lowest index leaves among equal ratios) stops the
    walk from cycling at a degenerate vertex.

    THE STARTING VERTEX
    -------------------
    With ``b_ub >= 0`` the origin is a vertex, and the walk starts there. A negative
    ``b_ub`` cuts the origin off, so a PHASE 1 runs first: each such row gets an
    artificial variable that measures how far the row is broken, and the same pivots
    minimise their sum. If all reach 0, the vertex found is feasible for the real
    problem. If not, no point is.

    Write an equality ``a·x = b`` as the two rows ``a·x <= b`` and ``-a·x <= -b``.

    Returns (x, optimal_value). Raises ``ValueError`` when the problem is infeasible
    or unbounded, and ``RuntimeError`` when a phase needs more than ``max_iter``
    pivots.

    Bland (1977), doi:10.1287/moor.2.2.103.
    """
    c = np.asarray(c, float)
    A = np.asarray(A_ub, float)
    b = np.asarray(b_ub, float)
    m, n = A.shape
    # The tolerances of the walk are absolute, so it runs in units where the largest
    # entry of each row, of each column and of c is near 1. Powers of two change no
    # digit.
    row = _unit(A, axis=1)
    col = _unit(A * row[:, None], axis=0)
    # tableau: [A | I | b] on top, [c | 0 | 0] as the objective row
    T = np.zeros((m + 1, n + m + 1))
    T[:m, :n] = A * row[:, None] * col
    T[:m, n:n + m] = np.eye(m)
    T[:m, -1] = b * row
    basis = list(range(n, n + m))                    # start with slacks basic
    if m and b.min() < 0:
        T = _phase_one(T, basis, max_iter)
    T[-1, :n] = c * col * _unit(c * col)
    for i, bvar in enumerate(basis):                 # basic variables cost nothing
        T[-1] -= T[-1, bvar] * T[i]
    _walk(T, basis, max_iter)
    x = np.zeros(n + m)
    x[basis] = T[:m, -1]
    x = x[:n] * col
    return x, float(c @ x)


def _unit(values, axis=None):
    """The power of two that brings the largest absolute value near 1."""
    largest = np.max(np.abs(values), axis=axis, initial=0.0)
    return 2.0 ** -np.round(np.log2(np.where(largest > 0, largest, 1.0)))


def _pivot(T, basis, i, j):
    """Make variable ``j`` basic in row ``i``."""
    T[i] /= T[i, j]
    others = T[:, j].copy()
    others[i] = 0
    T -= np.outer(others, T[i])
    basis[i] = j


def _walk(T, basis, max_iter):
    """Pivot in place until no reduced cost is negative."""
    m = len(basis)
    pivots = 0
    while True:
        cols = np.where(T[-1, :-1] < -1e-9)[0]
        if len(cols) == 0:
            return                                   # optimal
        if pivots == max_iter:
            raise RuntimeError(f"no optimum after {max_iter} simplex pivots")
        j = cols[0]
        rows = np.where(T[:m, j] > 1e-9)[0]
        if len(rows) == 0:
            raise ValueError("LP is unbounded")
        ratios = T[rows, -1] / T[rows, j]
        ties = rows[ratios <= ratios.min() + 1e-12]
        _pivot(T, basis, min(ties, key=lambda i: basis[i]), j)
        pivots += 1


def _phase_one(T, basis, max_iter):
    """A tableau with a feasible basis and a zero objective row."""
    m, art = len(basis), T.shape[1] - 1
    below = np.flatnonzero(T[:m, -1] < 0)
    count = len(below)
    P = np.insert(T, [art] * count, 0.0, axis=1)
    P[below] *= -1                                   # -A x - s + artificial = -b
    P[below, art + np.arange(count)] = 1.0
    P[-1, art:-1] = 1.0
    for k, i in enumerate(below):
        basis[i] = art + k
        P[-1] -= P[i]
    _walk(P, basis, max_iter)
    x = np.zeros(art + count)
    x[basis] = P[:m, -1]
    # Each row has its own limit: a large bound in one hides no error in another.
    size = 1 + np.abs(T[below, -1]) + np.abs(T[below, :art]) @ np.abs(x[:art])
    if np.any(x[art:] > 1e-12 * size):
        raise ValueError("LP is infeasible")
    for i in range(m):
        if basis[i] >= art:                          # basic at 0: exchange it
            P[i, -1] = 0.0
            _pivot(P, basis, i, int(np.argmax(np.abs(P[i, :art]))))
    P = np.delete(P, np.s_[art:art + count], axis=1)
    P[-1] = 0.0
    return P


__all__ = ["linprog_simplex"]
