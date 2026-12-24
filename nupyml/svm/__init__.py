"""Support vector machines: the widest possible margin.

THE IDEA
--------
Many boundaries separate two classes; the perceptron takes whichever it trips
over first. An SVM asks which is BEST, and answers: the one furthest from both
classes. Maximising that margin is a bet about generalisation -- a boundary
squeezed against the training points is one noisy sample away from being wrong.

Only the points ON the margin matter. Everything else could be deleted without
moving the boundary an inch. Those few are the SUPPORT VECTORS, and they are why
the model is compact regardless of how much data it was fitted on.

Real data is rarely separable, so "soft margin" allows violations at a price
``C``: large C means few violations and a narrow margin (risking overfit), small
C means a wide margin that tolerates errors. That is the bias-variance dial.

THE KERNEL TRICK
----------------
The SVM optimization touches the data ONLY through inner products
``x_i . x_j`` -- never through individual coordinates. So replace every inner
product with ``k(x_i, x_j)``, and you are implicitly working in whatever space
that kernel corresponds to. An RBF kernel corresponds to an infinite-dimensional
space, in which almost any dataset is linearly separable.

Nothing is ever mapped there. That is the trick: infinite dimensions, finite
work, because the algorithm only asked for inner products in the first place.

WHY THE OPTIMIZER IS THE INTERESTING PART
-----------------------------------------
Unlike most models here, an SVM is a genuinely CONSTRAINED optimization -- box
constraints on every variable plus one equality -- so gradient descent does not
apply. ``_smo`` implements Sequential Minimal Optimization properly, and is
worth reading as a worked example of solving such a problem: KKT conditions,
working-set selection, and an incrementally maintained gradient. The same loop
solves the nu formulations and the one-class SVM. ``LinearSVC`` has no kernel
matrix and uses an interior point method on the same dual.

THE COST
--------
The kernel matrix is n-by-n, so kernel SVMs are for thousands of samples, not
millions. Beyond that either use ``LinearSVC`` (which never forms a kernel and
scales linearly), or approximate the kernel explicitly with
``nupyml.kernel_approximation`` and feed a linear model.

Note also that the margin is a distance, not a probability -- see
``probability=True`` and ``nupyml.calibration``.
"""
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from ..base import BaseEstimator, _available_if, ClassifierMixin, RegressorMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import (_check_count, _hstack, _check_not_nan, _check_tol, check_X_y, check_array,
                     check_random_state)
from ..utils._sparse import BLOCK_ENTRIES, squared_norms, used_columns


def _kernel_fn(kernel, gamma, degree, coef0):
    if kernel == "linear":
        return lambda A, B: A @ B.T
    if kernel == "rbf":
        return lambda A, B: np.exp(-gamma * cdist(A, B, "sqeuclidean"))
    if kernel == "poly":
        return lambda A, B: (gamma * (A @ B.T) + coef0) ** degree
    if kernel == "sigmoid":
        return lambda A, B: np.tanh(gamma * (A @ B.T) + coef0)
    raise ValueError(f"Unknown kernel: {kernel!r}")


def _smo(K, y, C, tol=1e-3, max_iter=-1, p=None, alpha=None, per_class=False,
         name="SVC"):
    """Sequential Minimal Optimization with second-order working-set selection.

    THE PROBLEM
    -----------
    Training an SVM means solving this quadratic program over the dual
    variables ``alpha`` (one per training sample)::

        minimize    0.5 * alpha' Q alpha  +  p' alpha
        subject to  0 <= alpha_i <= C_i          (the "box" constraint)
                    sum_i alpha_i * y_i = const  (the "linear" constraint)

    where ``Q_ij = y_i * y_j * K(x_i, x_j)``. Q is dense and n-by-n, so for
    100k samples it would need 80 GB. Any practical solver therefore has to
    avoid touching all of Q at once.

    THE IDEA
    --------
    SMO optimizes exactly TWO alphas at a time and holds the rest fixed. Two is
    the smallest number that can move at all: the linear constraint pins the
    weighted sum, so changing one alpha alone would break it. With only two
    free variables the subproblem has a closed-form solution -- no inner
    optimizer is needed.

    Each step therefore asks two questions:

    1. *Which pair should we move?*  (working-set selection, below)
    2. *How far?*  (the closed-form update, below)

    CHOOSING THE PAIR
    -----------------
    The optimum is characterised by the KKT conditions, which here reduce to a
    simple statement: define ``I_up`` as the samples whose alpha may still
    increase in the useful direction and ``I_low`` as those that may decrease.
    At the optimum::

        max_{t in I_up} (-y_t * G_t)  <=  min_{t in I_low} (-y_t * G_t)

    where ``G`` is the gradient of the objective. Any pair that violates this
    is a "violating pair", and moving it is guaranteed to improve the
    objective. The gap between those two quantities is the natural stopping
    criterion.

    Picking ``i`` as the maximal violator is first-order information: it says
    which direction is steepest, but not how much progress a step will make. A
    steep direction with a tiny feasible step is worse than a shallow one with
    a long step. So ``j`` is chosen by second-order information: for each
    candidate we can predict the exact objective decrease in closed form and
    take the best. This costs one extra O(n) scan and buys far fewer
    iterations.

    KEEPING THE GRADIENT CHEAP
    --------------------------
    Recomputing G from scratch would be O(n^2) per step and dominate
    everything. But only two alphas change per step, so::

        G += y * (K[i] * delta_i * y_i  +  K[j] * delta_j * y_j)

    updates it exactly in O(n). This is what makes SMO practical.

    THE NU FORMULATIONS
    -------------------
    nu-SVC and nu-SVR fix the sum of alpha of each class, not only the
    difference of the two sums. A pair from one class keeps both sums, so
    ``per_class`` selects both members of the pair inside one class. The
    threshold then has one value for each class (Chang & Lin 2001).

    Selection is fully determined by the gradient, so the solver is
    deterministic -- it takes no random seed.

    Parameters
    ----------
    K : (n, n) array
        Precomputed kernel matrix.
    y : (m,) array
        Signs in {-1, +1}. ``m`` is ``n``, or ``2n`` for regression, where
        variables ``t`` and ``t + n`` share row ``t`` of ``K``.
    C : float or (m,) array
        Upper bound on each alpha. Per-sample values implement sample weights.
    tol : float
        Stop once the KKT violation is this small.
    max_iter : int
        Cap on pair updates; <= 0 means a cap of at least ten million.
    p : (m,) array, optional
        Linear term. The default is -1 everywhere, the C-SVC dual.
    alpha : (m,) array, optional
        Feasible start. It fixes the constant of the linear constraint.
    per_class : bool
        Keep the sum of alpha of each sign separately.
    name : str
        What the warning calls this problem when the violation stays above
        ``tol``.

    Returns
    -------
    (alpha, b, n_iter)
        The decision value for a new point is ``sum_i alpha_i y_i K(x, x_i) + b``.
        With ``per_class`` two values follow: the margin ``r`` and the KKT
        violation that is left.

    References
    ----------
    Platt (1998), "Sequential Minimal Optimization".
    Fan, Chen & Lin (2005), "Working Set Selection Using Second Order
    Information for Training SVM", JMLR 6:1889-1918.
    """
    m, n = len(y), len(K)
    reps = m // n
    C = np.broadcast_to(np.asarray(C, dtype=np.float64), (m,))
    alpha = np.zeros(m) if alpha is None else alpha.copy()
    linear = -np.ones(m) if p is None else p

    def gradient():
        """p + Q alpha, computed from scratch."""
        coef = (alpha * y).reshape(reps, n).sum(axis=0)
        used = coef != 0
        return linear + y * np.tile(K[:, used] @ coef[used], reps)

    G, exact = gradient(), True
    Kdiag = np.tile(np.diag(K), reps)
    rows = K if reps == 1 else np.tile(K, reps)     # row t % n of K, per variable
    groups = (y > 0, y < 0) if per_class else (np.ones(m, dtype=bool),)
    tau = 1e-12 * min(1.0, float(np.abs(Kdiag).max()))
    cap = max_iter if max_iter and max_iter > 0 else max(10_000_000, 100 * n)

    it = 0
    for it in range(1, cap + 1):
        neg_yG = -y * G
        free_up = alpha < C
        free_low = alpha > 0
        # I_up and I_low: the directions each alpha is still free to move in
        up = (free_up & (y > 0)) | (free_low & (y < 0))
        low = (free_low & (y > 0)) | (free_up & (y < 0))
        # the pair comes from one group: all variables, or one class
        gap, best, i, j = 0.0, 0.0, -1, -1
        for group in groups:
            g_up, g_low = up & group, low & group
            if not g_up.any() or not g_low.any():
                continue
            t = int(np.where(g_up, neg_yG, -np.inf).argmax())
            m_up = neg_yG[t]
            gap = max(gap, m_up - np.where(g_low, neg_yG, np.inf).min())
            # second-order pick of j: the candidate promising the biggest drop
            # in the objective, not merely the biggest violation
            b_t = m_up - neg_yG
            cand = g_low & (b_t > 0)
            if not cand.any():
                continue
            # Q_ii + Q_tt - 2 Q_it collapses to ||phi_i - phi_t||^2, always >= 0
            a_t = np.maximum(Kdiag[t] + Kdiag - 2.0 * rows[t % n], tau)
            obj = np.where(cand, -(b_t ** 2) / a_t, np.inf)
            u = int(obj.argmin())
            if obj[u] < best:
                best, i, j = obj[u], t, u
        if gap <= tol or i < 0:            # KKT satisfied within tolerance
            if exact:
                break
            # the updated gradient drifts, so a fresh one has to agree
            fresh, exact = gradient(), True
            drift = np.abs(fresh - G).max()
            if drift <= 0.1 * tol:
                break
            gap += 2 * drift        # a bound, if this was the last step
            G = fresh
            continue

        K_i, K_j = rows[i % n], rows[j % n]
        quad = max(Kdiag[i] + Kdiag[j] - 2.0 * K_i[j], tau)
        ai_old, aj_old = alpha[i], alpha[j]
        if y[i] != y[j]:
            # the pair moves along a_i - a_j = const
            delta = (-G[i] - G[j]) / quad
            diff = ai_old - aj_old
            ai, aj = ai_old + delta, aj_old + delta
            if diff > 0:
                if aj < 0:
                    aj, ai = 0.0, diff
            else:
                if ai < 0:
                    ai, aj = 0.0, -diff
            if diff > C[i] - C[j]:
                if ai > C[i]:
                    ai, aj = C[i], C[i] - diff
            else:
                if aj > C[j]:
                    aj, ai = C[j], C[j] + diff
        else:
            # the pair moves along a_i + a_j = const
            delta = (G[i] - G[j]) / quad
            total = ai_old + aj_old
            ai, aj = ai_old - delta, aj_old + delta
            if total > C[i]:
                if ai > C[i]:
                    ai, aj = C[i], total - C[i]
            else:
                if aj < 0:
                    aj, ai = 0.0, total
            if total > C[j]:
                if aj > C[j]:
                    aj, ai = C[j], total - C[j]
            else:
                if ai < 0:
                    ai, aj = 0.0, total
        alpha[i], alpha[j] = ai, aj
        exact = False
        # only coordinates i and j changed, so the gradient updates in O(n)
        G += y * (K_i * ((ai - ai_old) * y[i]) + K_j * ((aj - aj_old) * y[j]))

    if gap > tol:
        warnings.warn(
            f"{name}: the solver stopped after {it} steps with a KKT violation "
            f"of {gap:.2g}, where it needs {tol:.2g}. The model can be far from "
            "the optimum. Scale the features or raise max_iter.", stacklevel=3)

    at_upper, at_lower = alpha >= C, alpha <= 0
    free = ~(at_upper | at_lower)

    def threshold(v, sign, group):
        """rho: the mean of v over the free variables, else the KKT bracket."""
        group = group & (C > 0)        # a row of weight zero bounds nothing
        if (free & group).any():
            return float(v[free & group].mean())
        ub = v[group & ((at_upper & (sign < 0)) | (at_lower & (sign > 0)))]
        lb = v[group & ((at_upper & (sign > 0)) | (at_lower & (sign < 0)))]
        ends = [f(side) for f, side in ((np.min, ub), (np.max, lb)) if len(side)]
        return float(np.mean(ends)) if ends else 0.0

    if not per_class:
        return alpha, -threshold(y * G, y, groups[0]), it
    r1, r2 = (threshold(G, np.ones(m), group) for group in groups)
    return alpha, -(r1 - r2) / 2, it, (r1 + r2) / 2, gap


def _fill(upper, total):
    """A feasible start: fill variables to their bound, in order, up to total."""
    return np.clip(total - (np.cumsum(upper) - upper), 0.0, upper)


class SVC(BaseEstimator, ClassifierMixin):
    """Kernel SVM classifier (one-vs-one for multiclass).

    ``max_iter`` counts SMO pair updates. A fit that stops above ``tol`` warns.
    """

    _tol_floor = False

    def __init__(self, C=1.0, kernel="rbf", gamma="scale", degree=3, coef0=0.0,
                 tol=1e-3, probability=False, max_iter=-1,
                 random_state=None):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.tol = tol
        self.probability = probability
        self.max_iter = max_iter
        self.random_state = random_state

    def _gamma_value(self, X):
        if self.gamma == "scale":
            return 1.0 / (X.shape[1] * X.var())
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        return float(self.gamma)

    def _kernel(self):
        return _kernel_fn(self.kernel, self._gamma, self.degree, self.coef0)

    def fit(self, X, y, sample_weight=None):
        _check_not_nan(self)
        _check_tol(self.tol)
        # at 0 only max_iter or the floor of NuSVC ends the solver
        if self.tol == 0 and not (self._tol_floor or self.max_iter and self.max_iter > 0):
            raise ValueError("tol must be above 0 when max_iter sets no limit, got "
                             f"tol={self.tol!r} and max_iter={self.max_iter!r}")
        if not self.C > 0:
            raise ValueError(f"C must be above 0, got {self.C!r}")
        X, y = check_X_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        w = np.ones(len(X)) if sample_weight is None \
            else np.asarray(sample_weight, dtype=np.float64)
        self._gamma = self._gamma_value(X)
        kfn = self._kernel()
        k = len(self.classes_)
        self._models = {}
        self.n_iter_ = 0
        for a in range(k):
            for bcls in range(a + 1, k):
                mask = (y_idx == a) | (y_idx == bcls)
                Xa = X[mask]
                ya = np.where(y_idx[mask] == bcls, 1.0, -1.0)
                K = kfn(Xa, Xa)
                name = (f"{type(self).__name__}, classes {self.classes_[a]} "
                        f"and {self.classes_[bcls]}")
                coef, b, n_it = self._solve(K, ya, w[mask], name)
                self.n_iter_ = max(self.n_iter_, n_it)
                if coef is None:
                    warnings.warn(f"{name}: no margin (w = 0), so the pair "
                                  "casts no vote", stacklevel=2)
                    continue
                sv = coef != 0
                self._models[(a, bcls)] = (Xa[sv], coef[sv], b)
        if k > 1 and not self._models:
            raise ValueError("no pair of classes has a margin (w = 0)")
        self.support_vectors_ = np.vstack([m[0] for m in self._models.values()]) \
            if self._models else np.empty((0, X.shape[1]))
        if self.probability:
            self._fit_platt(X, y)
        return self

    def _solve(self, K, t, w, name):
        """One binary problem: the coefficient of each row, the bias, the steps."""
        alpha, b, n_iter = _smo(K, t, self.C * w, tol=self.tol,
                                max_iter=self.max_iter, name=name)
        return t * alpha, b, n_iter

    def _fit_platt(self, X, y):
        """SVM margins are not probabilities; fit a sigmoid to cross-validated
        decision values (Platt 1999) so predict_proba is calibrated."""
        from ..calibration import CalibratedClassifierCV
        from ..base import clone
        base = clone(self).set_params(probability=False)
        self._calibrator = CalibratedClassifierCV(
            base, method="sigmoid", cv=3).fit(X, y)

    def _has_proba(self):
        if not self.probability:
            raise AttributeError(
                "predict_proba is only available when probability=True; a "
                "decision_function value is a margin, not a probability")
        return True

    @_available_if(_has_proba)
    def predict_proba(self, X):
        check_is_fitted(self, "_calibrator")
        return self._calibrator.predict_proba(X)

    @_available_if(_has_proba)
    def predict_log_proba(self, X):
        return np.log(self.predict_proba(X))

    def _binary_decision(self, model, X):
        sv, coef, b = model
        if len(sv) == 0:
            return np.full(len(X), b)
        return self._kernel()(X, sv) @ coef + b

    def decision_function(self, X):
        check_is_fitted(self, "_models")
        X = check_array(X)
        k = len(self.classes_)
        if k == 2:
            return self._binary_decision(self._models[(0, 1)], X)
        votes = np.zeros((len(X), k))
        for (a, bcls), model in self._models.items():
            d = self._binary_decision(model, X)
            votes[:, bcls] += d > 0
            votes[:, a] += d <= 0
        return votes

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[np.argmax(scores, axis=1)]


class SVR(BaseEstimator, RegressorMixin):
    """Epsilon-SVR.

    Solved in the 2n-variable dual (alpha, alpha*) rather than collapsed to
    beta = alpha - alpha*: the collapsed form needs |beta|, which is
    non-smooth at zero and which a quasi-Newton solver cannot drive to exact
    zeros, so no sample is ever dropped from the support set. The bias is
    folded into the kernel (K + 1), which removes the equality constraint and
    leaves a smooth box-constrained QP.
    """

    def __init__(self, C=1.0, epsilon=0.1, kernel="rbf", gamma="scale",
                 degree=3, coef0=0.0, max_iter=2000):
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.max_iter = max_iter

    def _gamma_value(self, X):
        if self.gamma == "scale":
            return 1.0 / (X.shape[1] * X.var())
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        return float(self.gamma)

    def _kernel(self):
        return _kernel_fn(self.kernel, self._gamma, self.degree, self.coef0)

    def fit(self, X, y, sample_weight=None):
        _check_not_nan(self)
        import scipy.optimize
        if not self.C > 0:
            raise ValueError(f"C must be above 0, got {self.C!r}")
        X, y = check_X_y(X, y, y_numeric=True)
        n = len(y)
        w = np.ones(n) if sample_weight is None \
            else np.asarray(sample_weight, dtype=np.float64)
        self._gamma = self._gamma_value(X)
        kfn = self._kernel()
        K = kfn(X, X)
        Kb = K + 1.0
        eps = self.epsilon
        upper = self.C * w

        def obj(z):
            a, astar = z[:n], z[n:]
            beta = a - astar
            Kbb = Kb @ beta
            val = 0.5 * beta @ Kbb + eps * z.sum() - y @ beta
            gb = Kbb - y
            return val, np.concatenate([gb + eps, -gb + eps])

        res = scipy.optimize.minimize(
            obj, np.zeros(2 * n), jac=True, method="L-BFGS-B",
            bounds=[(0.0, u) for u in np.r_[upper, upper]],
            options={"maxiter": self.max_iter})
        beta = res.x[:n] - res.x[n:]
        sv = np.abs(beta) > 1e-8
        self._sv_X = X[sv]
        self._sv_coef = beta[sv]
        self.support_ = np.where(sv)[0]
        self.support_vectors_ = X[sv]
        self.dual_coef_ = beta[sv][None, :]
        # the folded bias is just the sum of the dual coefficients
        self.intercept_ = float(beta.sum())
        return self

    def predict(self, X):
        check_is_fitted(self, "_sv_X")
        X = check_array(X)
        if len(self._sv_X) == 0:
            return np.full(len(X), self.intercept_)
        return self._kernel()(X, self._sv_X) @ self._sv_coef + self.intercept_


# A sparse X with more columns than this goes to coordinate descent. Newton steps
# need a matrix of columns by columns, but the scale of the columns does not matter.
FEW_COLUMNS = 200


def _factor(M):
    """Cholesky factor of M scaled to a unit diagonal, with the scale.

    None if M overflows or has no factor. Rounding can make an ill-conditioned M indefinite. A small shift of the
    diagonal then costs some accuracy of one Newton step, not of the result.
    """
    scale = 1.0 / np.sqrt(M.diagonal())
    M = M * scale * scale[:, None]
    if not np.isfinite(M).all():
        return None
    for shift in (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6):
        try:
            return scale, cho_factor(M + shift * np.eye(len(M)))
        except np.linalg.LinAlgError:
            pass
    return None


def _hinge_svm(Z, C, tol, max_iter):
    """The L1-loss linear SVM by a primal-dual interior point method.

    ``Z`` holds the rows ``t_i * x_i``. The problem and its dual are::

        min_w  0.5 ||w||^2 + C sum max(0, 1 - Z w)
        max_a  sum(a) - 0.5 ||Z' a||^2,   0 <= a <= C

    with ``w = Z' a`` at the optimum. Each step is a Newton step on the KKT
    conditions, where ``s`` and ``u`` are the multipliers of ``a >= 0`` and
    ``a <= C`` (Ferris & Munson 2002). ``w`` is a variable of its own: with
    large features and a large C, the terms of ``Z' a`` cancel, and a ``w``
    computed from them is noise.

    With D diagonal, a step solves ``(I + Z' D^-1 Z) dw = ...``, one unknown
    for each column, or ``(D + Z Z') da = ...``, one for each row.

    Returns ``(w, steps, gap)``. The duality gap, relative to the objective,
    bounds the distance of ``w`` from the optimum.
    """
    n, d = Z.shape
    w = np.zeros(d)
    a, slack = np.full(n, C / 2), np.full(n, C / 2)      # slack = C - a
    s, u = np.ones(n), np.full(n, 2.0)                   # s - u = Z w - 1
    gram = Z @ Z.T if d >= n else None
    best, best_w, lower = np.inf, w, -np.inf
    for it in range(max_iter + 1):
        margin = Z @ w
        primal = 0.5 * w @ w + C * np.maximum(0.0, 1.0 - margin).sum()
        v = Z.T @ a
        lower = max(lower, a.sum() - 0.5 * v @ v)
        if primal < best:
            best, best_w = primal, w
        if best - lower <= 0.01 * tol * best or it == max_iter:
            break
        D = s / a + u / slack
        r_w = w - v
        factor = _factor(np.eye(d) + Z.T @ (Z / D[:, None]) if gram is None
                         else gram + np.diag(D))
        if factor is None:
            break
        scale, chol = factor

        def newton(mu, cross_s, cross_u):
            rhs = 1.0 - margin + (mu - cross_s) / a - (mu - cross_u) / slack
            if gram is None:
                dw = scale * cho_solve(chol, scale * (Z.T @ (rhs / D) - r_w),
                                       check_finite=False)
                da = (rhs - Z @ dw) / D
            else:
                da = scale * cho_solve(chol, scale * (rhs + Z @ r_w),
                                       check_finite=False)
                dw = Z.T @ da - r_w
            ds = (mu - cross_s - s * da) / a - s
            du = (mu - cross_u + u * da) / slack - u
            return dw, da, ds, du

        def longest(da, ds, du):
            step = 1.0
            for value, change in ((a, da), (slack, -da), (s, ds), (u, du)):
                falling = change < 0
                if falling.any():
                    step = min(step, 0.99 * (-value[falling] / change[falling]).min())
            return step

        # predictor (mu = 0) sets how far to aim, the corrector takes the step
        _, da, ds, du = newton(0.0, 0.0, 0.0)
        step = longest(da, ds, du)
        mu = (s @ a + u @ slack) / (2 * n)
        ahead = ((s + step * ds) @ (a + step * da)
                 + (u + step * du) @ (slack - step * da)) / (2 * n)
        dw, da, ds, du = newton(mu * (ahead / mu) ** 3, ds * da, -du * da)
        step = longest(da, ds, du)
        if not (np.isfinite(dw).all() and step > 1e-12):
            break
        w = w + step * dw
        a += step * da
        slack -= step * da
        s += step * ds
        u += step * du
        # rounding must not put a variable on its bound, where D is infinite
        np.maximum(a, 1e-300, out=a)
        np.maximum(slack, 1e-300, out=slack)
    return best_w, it, (best - lower) / best


def _squared_hinge_svm(Z, C, tol, max_iter):
    """The L2-loss linear SVM by Newton steps on the primal problem.

    ``Z`` holds the rows ``t_i * x_i``. The problem and its dual are::

        min_w  0.5 ||w||^2 + C sum max(0, 1 - Z w)^2
        max_a  sum(a) - 0.5 ||Z' a||^2 - ||a||^2 / (4 C),   0 <= a

    The rows with a margin below 1 define a ridge regression. A step solves
    it, and then looks which rows are below 1 (Keerthi & DeCoste 2005).

    Returns ``(w, steps, gap)`` as ``_hinge_svm`` does.
    """
    n, d = Z.shape
    w = np.zeros(d)

    def objective(w):
        return 0.5 * w @ w + C * (np.maximum(0.0, 1.0 - Z @ w) ** 2).sum()

    best, lower = objective(w), -np.inf
    for it in range(max_iter + 1):
        short = np.maximum(0.0, 1.0 - Z @ w)
        a = 2.0 * C * short
        v = Z.T @ a
        lower = max(lower, a.sum() - 0.5 * v @ v - a @ a / (4.0 * C))
        if best - lower <= 0.01 * tol * best or it == max_iter:
            break
        R = Z[short > 0]
        rows = R.shape[0]
        primal = d <= rows                  # one unknown for each column, or row
        factor = _factor(np.eye(d) + 2.0 * C * R.T @ R if primal
                         else R @ R.T + np.eye(rows) / (2.0 * C))
        if factor is None:
            break
        scale, chol = factor
        rhs = 2.0 * C * R.sum(axis=0) if primal else np.ones(rows)
        target = scale * cho_solve(chol, scale * rhs, check_finite=False)
        step = (target if primal else R.T @ target) - w
        slope = (w - v) @ step
        size = 1.0
        while not (value := objective(w + size * step)) <= best + 1e-4 * size * slope:
            size *= 0.5
            if size < 1e-12:                # only rounding is left
                return w, it, (best - lower) / best
        w, best = w + size * step, value
    return w, it, (best - lower) / best


def _sparse_linear_svm(X, y, signs, C, squared, tol, max_iter):
    """All one-vs-rest linear SVMs of a CSR ``X``, by dual coordinate descent.

    ``signs[y[i], c]`` is the label, -1 or 1, of row i in problem c. The dual
    of each problem has one variable for each row (Hsieh et al. 2008)::

        max_b  sum |b| - 0.5 ||X' b||^2 - 0.5 r ||b||^2,   w = X' b

    ``b_i`` has the sign of the label. For the hinge loss, ``|b_i| <= C`` and
    ``r = 0``. For the squared hinge, ``b_i`` has no bound and ``r = 1 / 2C``.
    With all other variables fixed, the best ``b_i`` has a closed form, and it
    needs only the weights of the features in row i. One visit of a row
    updates all the problems together, as a vector over the classes.

    The visits find quickly which variables are at a bound, and then come
    slowly to the values of the others. When the bounded ones are known, the
    others solve a linear system. ``_solve_free`` does that after some passes.

    Returns ``(W, passes, gap)``: a row of weights for each problem, with the
    intercept at the end, and the relative duality gap of each problem.
    """
    n, k = X.shape[0], signs.shape[1]
    X = _hstack([X, np.ones((n, 1))])
    upper, ridge = (np.inf, 0.5 / C) if squared else (C, 0.0)
    size = squared_norms(X) + ridge
    W, B = np.zeros((X.shape[1], k)), np.zeros((n, k))
    weights, gaps, it = np.zeros((k, X.shape[1])), np.ones(k), 0
    live = np.arange(k)                     # the problems that are not solved
    start, rows = X.indptr.tolist(), np.arange(n)
    first_solve = 30 if squared else 10
    rng = np.random.RandomState(0)
    for it in range(1, max_iter + 1):
        low, high = np.where(signs > 0, 0.0, -upper), np.where(signs > 0, upper, 0.0)
        for i in rng.permutation(rows):
            values = slice(start[i], start[i + 1])
            idx, x, b, label = X.indices[values], X.data[values], B[i], y[i]
            step = signs[label] - x @ W[idx]
            if ridge:
                step -= ridge * b
            step /= size[i]
            step += b
            np.maximum(step, low[label], out=step)
            np.minimum(step, high[label], out=step)
            change = step - b
            if change.any():
                B[i] = step
                W[idx] += x[:, None] * change
        if it >= first_solve and it % 2 == 0:
            for c in range(len(live)):
                _solve_free(X, signs[y, c], low[y, c], high[y, c], ridge, size,
                            B[:, c], W[:, c])
        T, scores = signs[y], X @ W
        short = np.maximum(0.0, 1.0 - T * scores)
        half = 0.5 * (W ** 2).sum(axis=0)
        primal = half + C * (short ** 2 if squared else short).sum(axis=0)
        dual = np.abs(B).sum(axis=0) - half - 0.5 * ridge * (B ** 2).sum(axis=0)
        gap = (primal - dual) / primal
        solved = gap <= 0.01 * tol
        # a row counts in the next pass if a problem can still move it
        ascent = T - scores - ridge * B
        moves = ((ascent > 1e-9) & (B < high[y])) | ((ascent < -1e-9) & (B > low[y]))
        rows = np.flatnonzero(moves[:, ~solved].any(axis=1))
        if it == max_iter or len(rows) == 0:
            solved[:] = True
        weights[live[solved]], gaps[live[solved]] = W.T[solved], gap[solved]
        live = live[~solved]
        if len(live) == 0:
            break
        if solved.any():
            W, B, signs = (np.ascontiguousarray(M[:, ~solved]) for M in (W, B, signs))
    return weights, it, gaps


def _solve_free(X, t, low, high, ridge, size, b, w):
    """Move the variables between their bounds to the solution of one system.

    A solution outside the bounds is clipped, and the step along the clipped
    direction has the length that is best for the dual. Changes ``b`` and
    ``w`` in place.
    """
    free = np.flatnonzero((b > low) & (b < high))
    if len(free) == 0 or len(free) ** 2 > BLOCK_ENTRIES:
        return
    Z = X[free]
    ascent = t[free] - Z @ w - ridge * b[free]
    Q = (Z @ Z.T).toarray()
    Q[np.diag_indices(len(free))] += ridge + 1e-10 * size[free]     # equal rows
    best = b[free] + cho_solve(cho_factor(Q), ascent)
    np.clip(best, low[free], high[free], out=best)
    step = best - b[free]
    change = Z.T @ step
    slope = ascent @ step
    if slope <= 0:
        return
    curvature = change @ change + ridge * step @ step
    if slope < curvature:
        length = slope / curvature
        b[free] += length * step
        w += length * change
    else:
        b[free] = best
        w += change


class LinearSVC(BaseEstimator, ClassifierMixin):
    """Linear SVM, one-vs-rest for multiclass.

    ``loss`` is "hinge" or "squared_hinge". The squared hinge punishes a large
    violation more and a small one less, and it keeps more support vectors. It
    is the default of ``sklearn.svm.LinearSVC``.

    The intercept is the weight of a constant column, so it is penalised too.
    The solver is deterministic: ``random_state`` has no effect. The solver
    aims for a duality gap of ``tol / 100`` of the objective, and warns when
    the gap stays above ``tol``. ``max_iter`` counts the steps of the solver.

    Newton steps on the whole problem solve a dense ``X``, and a sparse ``X``
    with 200 columns or fewer. For a wider sparse ``X``, the solver visits one
    row at a time, for all classes together. A sparse ``X`` stays sparse. The
    two solvers agree to the duality gap, not to the last digit.
    """

    n_iter_ = None          # a saved model can lack it
    loss = "hinge"

    def __init__(self, C=1.0, max_iter=1000, tol=1e-4, random_state=None,
                 loss="hinge"):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.loss = loss

    def fit(self, X, y):
        _check_not_nan(self)
        _check_tol(self.tol)
        if not 0 < self.C < np.inf:
            raise ValueError(f"C must be a finite number above 0, got {self.C!r}")
        _check_count(self.max_iter, "max_iter", minimum=0)
        X, y = check_X_y(X, y, accept_sparse=True)
        if self.loss not in ("hinge", "squared_hinge"):
            raise ValueError(f"loss must be 'hinge' or 'squared_hinge', got {self.loss!r}")
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        if len(self.classes_) < 2:
            raise ValueError("LinearSVC needs at least two classes in y, got 1")
        y_idx = self._le.transform(y)
        # two classes need one problem, more need one against the rest each
        k = len(self.classes_)
        positive = [1] if k == 2 else range(k)
        squared = self.loss == "squared_hinge"
        if sp.issparse(X) and X.shape[1] > FEW_COLUMNS:
            signs = np.where(np.arange(k)[:, None] == positive, 1.0, -1.0)
            W, self.n_iter_, gaps = _sparse_linear_svm(
                X, y_idx, signs, self.C, squared, self.tol, self.max_iter)
        else:
            Xb = _hstack([X, np.ones((X.shape[0], 1))])
            solve = _squared_hinge_svm if squared else _hinge_svm
            found = []
            for c in positive:
                Z = np.where(y_idx == c, 1.0, -1.0)[:, None] * Xb
                found.append(solve(Z.tocsr() if sp.issparse(Z) else Z, self.C,
                                   self.tol, self.max_iter))
            W, steps, gaps = (np.array(part) for part in zip(*found))
            self.n_iter_ = int(steps.max())
        for c, gap in zip(positive, gaps):
            if gap > self.tol:
                warnings.warn(
                    f"LinearSVC, class {self.classes_[c]}: the solver stopped "
                    f"after {self.n_iter_} steps with a relative duality gap of "
                    f"{gap:.2g}, above tol={self.tol:.2g}. Scale the features "
                    "or raise max_iter.", stacklevel=2)
        self.coef_, self.intercept_ = W[:, :-1], W[:, -1]
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, accept_sparse=True)
        if sp.issparse(X):
            x, coef_T = used_columns(X, self.coef_)
            scores = x @ coef_T + self.intercept_
        else:
            scores = X @ self.coef_.T + self.intercept_
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[np.argmax(scores, axis=1)]


def _check_nu(nu):
    if not 0 < nu <= 1:
        raise ValueError(f"nu must be in (0, 1], got {nu}")


class NuSVC(SVC):
    """SVC parameterized by nu: an upper bound on the training-error fraction
    and a lower bound on the support-vector fraction.

    Scholkopf's nu-SVC dual, solved by SMO (Chang & Lin 2001)::

        min 0.5 a'Qa   s.t. 0 <= a_i <= w_i,  a'y = 0,  sum(a) = nu sum(w)

    where ``w`` is the sample weight. Dividing by the margin ``r`` gives
    decision values of +-1 on the margin, as in ``SVC``, and ``tol`` applies
    to the divided problem. ``max_iter`` counts SMO pair updates. A fit that
    stops at this limit warns.
    """

    n_iter_ = None          # a saved model can lack it

    _tol_floor = True

    def __init__(self, nu=0.5, kernel="rbf", gamma="scale", degree=3,
                 coef0=0.0, tol=1e-3, probability=False, max_iter=1_000_000,
                 random_state=None):
        super().__init__(C=1.0, kernel=kernel, gamma=gamma, degree=degree,
                         coef0=coef0, tol=tol, probability=probability,
                         max_iter=max_iter, random_state=random_state)
        self.nu = nu

    @classmethod
    def _get_param_names(cls):
        return ["coef0", "degree", "gamma", "kernel", "max_iter", "nu",
                "probability", "random_state", "tol"]

    def _solve(self, K, t, w, name):
        _check_nu(self.nu)
        total = self.nu * w.sum() / 2          # the sum of alpha of each class
        if total > min(w[t > 0].sum(), w[t < 0].sum()):
            raise ValueError("specified nu is infeasible")
        alpha = np.zeros(len(t))
        for sign in (1.0, -1.0):
            alpha[t == sign] = _fill(w[t == sign], total)

        # the margin r is only as exact as tol, so tol has to be small beside
        # it: solve, and continue from alpha with a smaller tol until it is
        rounding = 1e-13 * total * np.abs(np.diag(K)).max()
        tol, steps = max(self.tol, rounding), 0
        while True:
            left = self.max_iter - steps if self.max_iter > 0 else -1
            alpha, b, n_iter, r, gap = _smo(
                K, t, w, tol, left, p=np.zeros(len(t)), alpha=alpha,
                per_class=True, name=name)
            steps += n_iter
            target = max(self.tol * min(r, 1.0), rounding)
            if tol <= 2 * target:
                break
            if n_iter == left:
                if gap <= tol:          # else _smo has warned
                    warnings.warn(
                        f"{name}: the solver stopped at "
                        f"max_iter={self.max_iter}, before its tolerance suited "
                        "the margin. The model can be far from the optimum. "
                        "Scale the features or raise max_iter.", stacklevel=3)
                break
            tol = max(target, tol * 1e-3)
        if r > 10 * rounding:
            return t * alpha / r, b / r, steps
        if n_iter == left:        # stopped early, and warned: r says nothing yet
            return t * alpha, b, steps
        return None, 0.0, steps


class NuSVR(SVR):
    """SVR where nu bounds the fraction of support vectors.

    The tube width is not a parameter: it is a result, ``epsilon_``. The dual
    has ``2n`` variables (alpha, alpha*) with one sum for each half, so the
    nu-SMO of ``NuSVC`` solves it (Chang & Lin 2002). ``max_iter`` counts SMO
    pair updates. A fit that stops at this limit warns.
    """

    n_iter_ = None          # a saved model can lack it

    def __init__(self, nu=0.5, C=1.0, kernel="rbf", gamma="scale", degree=3,
                 coef0=0.0, max_iter=1_000_000, tol=1e-3):
        super().__init__(C=C, kernel=kernel, gamma=gamma, degree=degree,
                         coef0=coef0, max_iter=max_iter)
        self.nu = nu
        self.tol = tol

    @classmethod
    def _get_param_names(cls):
        return ["C", "coef0", "degree", "gamma", "kernel", "max_iter", "nu",
                "tol"]

    def fit(self, X, y):
        _check_not_nan(self)
        _check_tol(self.tol)
        if self.tol == 0 and not (self.max_iter and self.max_iter > 0):
            raise ValueError("tol must be above 0 when max_iter sets no limit, got "
                             f"tol={self.tol!r} and max_iter={self.max_iter!r}")
        if not 0 < self.C < np.inf:
            raise ValueError(f"C must be a finite number above 0, got {self.C!r}")
        X, y = check_X_y(X, y, y_numeric=True)
        _check_nu(self.nu)
        n = len(y)
        self._gamma = self._gamma_value(X)
        K = self._kernel()(X, X)
        upper = np.full(n, float(self.C))
        start = _fill(upper, self.C * self.nu * n / 2)
        # the gradient is in the units of y, so a small y needs a small tol
        alpha, b, self.n_iter_, r, _ = _smo(
            K, np.repeat([1.0, -1.0], n), np.tile(upper, 2),
            self.tol * min(1.0, np.ptp(y)), self.max_iter, p=np.r_[-y, y],
            alpha=np.tile(start, 2), per_class=True, name="NuSVR")
        beta = alpha[:n] - alpha[n:]
        sv = np.abs(beta) > 1e-12 * np.abs(beta).max()
        self._sv_X = X[sv]
        self._sv_coef = beta[sv]
        self.support_ = np.where(sv)[0]
        self.support_vectors_ = X[sv]
        self.dual_coef_ = beta[sv][None, :]
        self.intercept_ = b
        self.epsilon_ = -r
        self.sv_fraction_ = len(self.support_) / n
        return self


__all__ = ["SVC", "SVR", "LinearSVC", "NuSVC", "NuSVR"]
