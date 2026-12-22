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
import numpy as np
from scipy.spatial.distance import cdist

from ..base import BaseEstimator, ClassifierMixin, RegressorMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import check_X_y, check_array, check_random_state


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


def _smo(K, y, C, tol=1e-3, max_iter=-1, p=None, alpha=None, per_class=False):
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
        Stop once the KKT violation falls below this.
    max_iter : int
        Cap on pair updates; <= 0 means run to convergence.
    p : (m,) array, optional
        Linear term. The default is -1 everywhere, the C-SVC dual.
    alpha : (m,) array, optional
        Feasible start. It fixes the constant of the linear constraint.
    per_class : bool
        Keep the sum of alpha of each sign separately.

    Returns
    -------
    (alpha, b, n_iter)
        The decision value for a new point is ``sum_i alpha_i y_i K(x, x_i) + b``.
        With ``per_class`` a fourth value follows: the margin ``r``.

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
    # gradient of the dual objective: p + Q alpha
    G = -np.ones(m) if p is None else p.copy()
    if alpha.any():
        coef = (alpha * y).reshape(reps, n).sum(axis=0)
        G += y * np.tile(K @ coef, reps)
    Kdiag = np.tile(np.diag(K), reps)
    rows = K if reps == 1 else np.tile(K, reps)     # row t % n of K, per variable
    groups = (y > 0, y < 0) if per_class else (np.ones(m, dtype=bool),)
    tau = 1e-12
    eps = 1e-12
    cap = max_iter if max_iter and max_iter > 0 else max(10_000_000, 100 * n)

    it = 0
    for it in range(1, cap + 1):
        neg_yG = -y * G
        free_up = alpha < C - eps
        free_low = alpha > eps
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
        if gap < tol or i < 0:            # KKT satisfied within tolerance
            break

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
        # only coordinates i and j changed, so the gradient updates in O(n)
        G += y * (K_i * ((ai - ai_old) * y[i]) + K_j * ((aj - aj_old) * y[j]))

    at_upper, at_lower = alpha >= C - eps, alpha <= eps
    free = ~(at_upper | at_lower)

    def threshold(v, sign, group):
        """rho: the mean of v over the free variables, else the KKT bracket."""
        if (free & group).any():
            return float(v[free & group].mean())
        ub = v[group & ((at_upper & (sign < 0)) | (at_lower & (sign > 0)))]
        lb = v[group & ((at_upper & (sign > 0)) | (at_lower & (sign < 0)))]
        ends = [f(side) for f, side in ((np.min, ub), (np.max, lb)) if len(side)]
        return float(np.mean(ends)) if ends else 0.0

    if not per_class:
        return alpha, -threshold(y * G, y, groups[0]), it
    r1, r2 = (threshold(G, np.ones(m), group) for group in groups)
    return alpha, -(r1 - r2) / 2, it, (r1 + r2) / 2


def _fill(upper, total):
    """A feasible start: fill variables to their bound, in order, up to total."""
    return np.clip(total - (np.cumsum(upper) - upper), 0.0, upper)


class SVC(BaseEstimator, ClassifierMixin):
    """Kernel SVM classifier (one-vs-one for multiclass)."""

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
                coef, b, n_it = self._solve(K, ya, w[mask])
                sv = np.abs(coef) > 1e-8
                self.n_iter_ = max(self.n_iter_, n_it)
                self._models[(a, bcls)] = (Xa[sv], coef[sv], b)
        self.support_vectors_ = np.vstack([m[0] for m in self._models.values()]) \
            if self._models else np.empty((0, X.shape[1]))
        if self.probability:
            self._fit_platt(X, y)
        return self

    def _solve(self, K, t, w):
        """One binary problem: the coefficient of each row, the bias, the steps."""
        alpha, b, n_iter = _smo(K, t, self.C * w, tol=self.tol,
                                max_iter=self.max_iter)
        return t * alpha, b, n_iter

    def _fit_platt(self, X, y):
        """SVM margins are not probabilities; fit a sigmoid to cross-validated
        decision values (Platt 1999) so predict_proba is calibrated."""
        from ..calibration import CalibratedClassifierCV
        from ..base import clone
        base = clone(self).set_params(probability=False)
        self._calibrator = CalibratedClassifierCV(
            base, method="sigmoid", cv=3).fit(X, y)

    def predict_proba(self, X):
        if not self.probability:
            raise AttributeError(
                "predict_proba is only available when probability=True; a "
                "decision_function value is a margin, not a probability")
        check_is_fitted(self, "_calibrator")
        return self._calibrator.predict_proba(X)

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
        import scipy.optimize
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


def _hinge_svm(Z, C, tol, max_iter):
    """The L1-loss linear SVM by a primal-dual interior point method.

    ``Z`` holds the rows ``t_i * x_i``. The problem and its dual are::

        min_w  0.5 ||w||^2 + C sum max(0, 1 - Z w)
        max_a  sum(a) - 0.5 ||Z' a||^2,   0 <= a <= C,   w = Z' a

    Each step is a Newton step on the KKT conditions of the dual, where ``s``
    and ``u`` are the multipliers of ``a >= 0`` and ``a <= C``. The system is
    ``(D + Z Z') da = rhs`` with D diagonal, so for fewer columns than rows it
    reduces to one column-sized solve (Ferris & Munson 2002). The duality gap
    bounds the distance of the objective from the optimum.
    """
    n, d = Z.shape
    a, slack = np.full(n, C / 2), np.full(n, C / 2)      # slack = C - a
    # start with s - u equal to the dual gradient, Z Z' a - 1
    gradient = Z @ (Z.T @ a) - 1.0
    s, u = np.maximum(gradient, 0.0) + 1.0, np.maximum(-gradient, 0.0) + 1.0
    gram = Z @ Z.T if d >= n else None
    it = 0
    for it in range(1, max_iter + 1):
        w = Z.T @ a
        margin = Z @ w
        primal = 0.5 * w @ w + C * np.maximum(0.0, 1.0 - margin).sum()
        if primal - (a.sum() - 0.5 * w @ w) <= 0.01 * tol * max(primal, 1.0):
            break
        D = s / a + u / slack
        if gram is None:
            small = np.eye(d) + Z.T @ (Z / D[:, None])

            def solve(rhs):
                return (rhs - Z @ np.linalg.solve(small, Z.T @ (rhs / D))) / D
        else:
            system = gram + np.diag(D)

            def solve(rhs):
                return np.linalg.solve(system, rhs)

        def newton(mu, cross_s, cross_u):
            da = solve(1.0 - margin + (mu - cross_s) / a - (mu - cross_u) / slack)
            ds = (mu - cross_s - s * da) / a - s
            du = (mu - cross_u + u * da) / slack - u
            return da, ds, du

        def longest(da, ds, du):
            step = 1.0
            for value, change in ((a, da), (slack, -da), (s, ds), (u, du)):
                falling = change < 0
                if falling.any():
                    step = min(step, 0.99 * (-value[falling] / change[falling]).min())
            return step

        # predictor (mu = 0) sets how far to aim, the corrector takes the step
        da, ds, du = newton(0.0, 0.0, 0.0)
        step = longest(da, ds, du)
        mu = (s @ a + u @ slack) / (2 * n)
        ahead = ((s + step * ds) @ (a + step * da)
                 + (u + step * du) @ (slack - step * da)) / (2 * n)
        da, ds, du = newton(mu * (ahead / mu) ** 3, ds * da, -du * da)
        step = longest(da, ds, du)
        a += step * da
        slack -= step * da
        s += step * ds
        u += step * du
    return Z.T @ a, it


class LinearSVC(BaseEstimator, ClassifierMixin):
    """Linear SVM with the hinge loss, one-vs-rest for multiclass.

    The intercept is the weight of a constant column, so it is penalised too.
    The solver is deterministic: ``random_state`` has no effect. It stops when
    the duality gap is below ``tol / 100`` of the objective.
    """

    def __init__(self, C=1.0, max_iter=1000, tol=1e-4, random_state=None):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        # two classes need one problem, more need one against the rest each
        positive = [1] if len(self.classes_) == 2 else range(len(self.classes_))
        fits = [_hinge_svm(np.where(y_idx == c, 1.0, -1.0)[:, None] * Xb,
                           self.C, self.tol, self.max_iter) for c in positive]
        W = np.array([w for w, _ in fits])
        self.coef_, self.intercept_ = W[:, :-1], W[:, -1]
        self.n_iter_ = max(n_iter for _, n_iter in fits)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        scores = check_array(X) @ self.coef_.T + self.intercept_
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
    decision values of +-1 on the margin, as in ``SVC``.
    """

    def __init__(self, nu=0.5, kernel="rbf", gamma="scale", degree=3,
                 coef0=0.0, tol=1e-3, probability=False, max_iter=-1,
                 random_state=None):
        super().__init__(C=1.0, kernel=kernel, gamma=gamma, degree=degree,
                         coef0=coef0, tol=tol, probability=probability,
                         max_iter=max_iter, random_state=random_state)
        self.nu = nu

    @classmethod
    def _get_param_names(cls):
        return ["coef0", "degree", "gamma", "kernel", "max_iter", "nu",
                "probability", "random_state", "tol"]

    def _solve(self, K, t, w):
        _check_nu(self.nu)
        total = self.nu * w.sum() / 2          # the sum of alpha of each class
        if total > min(w[t > 0].sum(), w[t < 0].sum()):
            raise ValueError("specified nu is infeasible")
        alpha = np.zeros(len(t))
        for sign in (1.0, -1.0):
            alpha[t == sign] = _fill(w[t == sign], total)
        alpha, b, n_iter, r = _smo(K, t, w, self.tol, self.max_iter,
                                   p=np.zeros(len(t)), alpha=alpha,
                                   per_class=True)
        if r <= 0:
            raise ValueError("nu-SVC found no margin (w = 0) for two classes; "
                             "use a larger nu")
        return t * alpha / r, b / r, n_iter


class NuSVR(SVR):
    """SVR where nu bounds the fraction of support vectors.

    The tube width is not a parameter: it is a result, ``epsilon_``. The dual
    has ``2n`` variables (alpha, alpha*) with one sum for each half, so the
    nu-SMO of ``NuSVC`` solves it (Chang & Lin 2002).
    """

    def __init__(self, nu=0.5, C=1.0, kernel="rbf", gamma="scale", degree=3,
                 coef0=0.0, max_iter=-1, tol=1e-3):
        super().__init__(C=C, kernel=kernel, gamma=gamma, degree=degree,
                         coef0=coef0, max_iter=max_iter)
        self.nu = nu
        self.tol = tol

    @classmethod
    def _get_param_names(cls):
        return ["C", "coef0", "degree", "gamma", "kernel", "max_iter", "nu",
                "tol"]

    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True)
        _check_nu(self.nu)
        n = len(y)
        self._gamma = self._gamma_value(X)
        K = self._kernel()(X, X)
        upper = np.full(n, float(self.C))
        start = _fill(upper, self.C * self.nu * n / 2)
        alpha, b, self.n_iter_, r = _smo(
            K, np.repeat([1.0, -1.0], n), np.tile(upper, 2), self.tol,
            self.max_iter, p=np.r_[-y, y], alpha=np.tile(start, 2),
            per_class=True)
        beta = alpha[:n] - alpha[n:]
        sv = np.abs(beta) > 1e-8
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
