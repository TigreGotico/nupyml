"""Solve an equality-constrained problem by a sequence of QPs (Kraft, 1988)."""
import numpy as np


def _independent(J, c, x, tol):
    """A matrix ``R`` such that ``R J`` has independent rows and ``R J d = -R c`` has the
    solutions of ``J d = -c``, or None when the rows of ``J`` are independent already.

    The rank does not depend on the length of each row. It raises ``RuntimeError`` when
    no ``d`` brings each plane within ``tol``, plus rounding, of its place."""
    length = np.linalg.norm(J, axis=1)
    length = np.where(length > 0, length, 1)
    unit = J / length[:, None]
    rank = np.linalg.matrix_rank(unit)
    if rank == len(J):
        return None
    basis = np.linalg.svd(unit)[0][:, :rank]
    gap = c / length
    # The rounding error of c grows with the variables of its row, and that of the
    # projection with the gap. A large variable of another row gives no slack.
    slack = max(tol, 1e-13) + 1e-13 * (np.abs(unit) @ np.abs(x) + np.abs(gap).max())
    if (np.abs(gap - basis @ (basis.T @ gap)) > slack).any():
        raise RuntimeError("the gradients of the constraints are not independent here, and "
                           "no step meets all the constraints; they may contradict each other")
    return basis.T / length


def slsqp(f, grad, x0, eq_constraint, eq_jac, max_iter=100, tol=1e-8):
    """Solve an equality-constrained problem by a sequence of QPs (Kraft, 1988).

    Minimise ``f(x)`` subject to ``c(x) = 0``. SLSQP works like Newton's method for the
    KKT conditions: at each iterate it builds a QUADRATIC model of the Lagrangian and a
    LINEAR model of the constraints, and solves that equality-constrained QP for the
    step by its KKT linear system. A BFGS update keeps a positive-definite approximation
    of the Hessian of the LAGRANGIAN, not of ``f``: the curvature of the constraints is
    part of it, also when ``f`` is linear. When the measured curvature is too small or
    negative, it is mixed with the old one (Powell's damping). It is scipy's default
    for smooth constrained optimisation.

    Far from the solution a full step can lead away from it, so a step must lower ``f``
    plus a penalty on ``|c(x)|``. If it does not, it is corrected for the curvature of
    the constraints, and then halved until it does. Each constraint has its own weight in
    the penalty, from its own multiplier, so a constraint with large values does not need
    to be scaled by hand.

    ``eq_constraint(x)`` returns the constraint residual vector and ``eq_jac(x)`` its
    Jacobian, with one row for each constraint. The search ends when the step is
    shorter than ``tol``. For a large ``x`` it also ends when the step is below ``tol``
    relative to ``x``, or below the rounding error of ``x``, and the gradient of the
    Lagrangian is small relative to that of ``f``. The first steps are about as long as
    the gradient of ``f``, so scale ``f`` when that is near ``tol``. Scale the variables
    when one is a million times larger than the others: the search can stop too early along
    it, with no error.

    It raises ``RuntimeError`` when ``max_iter`` steps do not get there, or when no step
    exists: the constraints contradict each other, their gradients are not independent
    at a point where no step meets all of them, or ``f`` has no lower bound. A constraint
    that follows from the others, such as the sum of two of them, is allowed.

    A short step where the gradient of the Lagrangian is large comes from a matrix of the
    curvature that is far too large. The matrix starts again from the identity, one time.
    A second such step raises ``RuntimeError``, except when the curvature, measured
    along the gradient, shows that its zero is within ``tol``.

    The damping and the penalty weights are those of Powell, 1978, A fast algorithm for
    nonlinearly constrained optimization calculations, doi:10.1007/BFb0067703, as in
    the code of Kraft (1988).
    """
    def merit(x, penalty):
        return f(x) + penalty @ np.abs(np.atleast_1d(eq_constraint(x)))

    x = np.asarray(x0, float).copy()
    n = len(x)
    B = np.eye(n)
    penalty, steepest, restarted = 0.0, 0.0, False
    g, c, J = grad(x), np.atleast_1d(eq_constraint(x)), np.atleast_2d(eq_jac(x))
    for _ in range(max_iter):
        # For one singular system, np.linalg.solve raises with one BLAS kernel and
        # returns inf, NaN or huge numbers with another. So first combine the
        # constraints into independent ones.
        R, A, b = None, J, c
        if len(c) and np.isfinite(J).all() and np.isfinite(c).all():
            R = _independent(J, c, x, tol)
            if R is not None:
                A, b = R @ J, R @ c
        # KKT system for min 0.5 d'B d + g'd  s.t.  A d = -b
        KKT = np.block([[B, A.T], [A, np.zeros((len(b), len(b)))]])
        try:
            sol = np.linalg.solve(KKT, np.concatenate([-g, -b]))
        except np.linalg.LinAlgError:
            sol = None
        if sol is None or not np.isfinite(sol).all():
            raise RuntimeError("the steps grew without limit; the constraints may "
                               "contradict each other, or f has no lower bound")
        d, lam = sol[:n], sol[n:]
        if R is not None:
            lam = R.T @ lam                               # one for each constraint
        length = np.linalg.norm(d)
        # A step that is only small beside a large x can come from a wrong B, so the
        # gradient of the Lagrangian must be small beside that of f too.
        left, steep = np.abs(g + J.T @ lam).max(), np.abs(g).max()
        settled = left < tol * steep and np.all(np.abs(d) < tol * (1 + np.abs(x)))
        rounding = left < 1e-5 * steep and length < 2e-15 * np.linalg.norm(x)
        steepest = max(steepest, steep)
        if length < tol and left > 1e-5 * steepest and not restarted:
            # The gradient is not small, so the step is short because B is far too large.
            B, restarted = np.eye(n), True
            continue
        if (length < tol and not (settled or rounding)
                and left > max(tol, 1e-5 * steepest)):
            # A second such step. B is not to be trusted, so measure the curvature
            # along the gradient: it gives the distance to where the gradient is 0.
            slope = g + J.T @ lam
            h = 1e-7 * (1 + np.linalg.norm(x))
            near = x + h * slope / np.linalg.norm(slope)
            curve = np.linalg.norm(grad(near) + np.atleast_2d(eq_jac(near)).T @ lam - slope) / h
            if not left <= 10 * curve * tol * (1 + np.abs(x).max()):
                raise RuntimeError("the steps became short where the gradient of the "
                                   "Lagrangian is large; try another start")
        if length < tol or settled or rounding:
            break
        size = np.abs(lam)
        penalty = np.maximum(size, (penalty + size) / 2)    # forgets a large early value
        slope = g @ d - penalty @ np.abs(c)
        # A gain below the rounding error of the merit function is not visible in it.
        value = f(x)
        noise = np.abs(value) + penalty @ (np.abs(J) @ np.abs(x))
        start = value + penalty @ np.abs(c) + 2 * np.finfo(float).eps * noise
        s, t = d, 1.0
        if merit(x + d, penalty) > start + 1e-4 * slope:
            # A curved constraint can spoil a good step. Go back to the constraint
            # from the point that the step reached, and try again.
            ahead = np.atleast_1d(eq_constraint(x + d))
            s = d - np.linalg.lstsq(J, ahead, rcond=None)[0]
            while merit(x + s, penalty) > start + 1e-4 * t * slope and t > 1e-6:
                t /= 2
                s = t * d
        x = x + s
        old = g + J.T @ lam                               # gradient of the Lagrangian
        g, c, J = grad(x), np.atleast_1d(eq_constraint(x)), np.atleast_2d(eq_jac(x))
        yv = g + J.T @ lam - old
        Bs = B @ s
        if s @ yv < 0.2 * (s @ Bs):                       # damping
            mix = 0.8 * (s @ Bs) / (s @ Bs - s @ yv)
            yv = mix * yv + (1 - mix) * Bs
        B = B - np.outer(Bs, Bs) / (s @ Bs) + np.outer(yv, yv) / (yv @ s)
    else:
        raise RuntimeError(f"no optimum after {max_iter} steps; the largest constraint "
                           f"error is {np.abs(c).max(initial=0.0):.1e}")
    return x


__all__ = ["slsqp"]
