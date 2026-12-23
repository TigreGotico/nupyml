"""Solve an equality-constrained problem by a sequence of QPs (Kraft, 1988)."""
import numpy as np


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

    Far from the solution a full step can lead away from it, so a step
    must lower ``f`` plus a penalty on ``|c(x)|``. If it does not, it is corrected
    for the curvature of the constraints, and then halved until it does.

    ``eq_constraint(x)`` returns the constraint residual vector and ``eq_jac(x)`` its
    Jacobian.
    """
    def merit(x, penalty):
        return f(x) + penalty * np.abs(eq_constraint(x)).sum()

    x = np.asarray(x0, float).copy()
    n = len(x)
    B = np.eye(n)
    penalty = 0.0
    g, c, J = grad(x), np.atleast_1d(eq_constraint(x)), np.atleast_2d(eq_jac(x))
    for _ in range(max_iter):
        m = len(c)
        # KKT system for min 0.5 d'B d + g'd  s.t.  J d = -c
        KKT = np.block([[B, J.T], [J, np.zeros((m, m))]])
        sol = np.linalg.solve(KKT, np.concatenate([-g, -c]))
        d, lam = sol[:n], sol[n:]
        if np.linalg.norm(d) < tol:
            break
        size = np.abs(lam).max()
        penalty = max(size, (penalty + size) / 2)         # forgets a large early value
        slope = g @ d - penalty * np.abs(c).sum()
        start = merit(x, penalty)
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
    return x


__all__ = ["slsqp"]
