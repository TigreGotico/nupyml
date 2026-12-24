"""Linear models: predictions that are weighted sums of the features.

Every model here computes ``X @ w + b`` and differs only in two choices: what
it does with that number, and what it penalises ``w`` for.

WHAT THE NUMBER MEANS
---------------------
- Regression uses it directly as the prediction.
- Classification pushes it through a squashing function to get a probability
  (``LogisticRegression``), or just reads its sign (``Perceptron``,
  ``LinearSVC``).

The boundary between classes is therefore always a flat surface -- a line in
2-D, a plane in 3-D. That is the defining limitation, and also why these models
are so well understood: the problems are usually convex, so "the" solution
exists and is unique, with no local minima to escape.

WHAT THE PENALTY DOES
---------------------
Left alone, a linear model with many features will fit noise. A penalty on
``w`` trades a little bias for a large drop in variance:

============ ================== ==============================================
penalty      model              effect
============ ================== ==============================================
none         LinearRegression   fits whatever the data says, noise included
L2 ``w^2``   Ridge              shrinks weights smoothly toward zero
L1 ``|w|``   Lasso              drives weights to EXACTLY zero: selection
both         ElasticNet         shrinks, selects, and shares among correlates
============ ================== ==============================================

Why L1 selects and L2 does not is the most useful geometric fact in this file,
and is explained in ``Lasso``.

HOW THEY ARE SOLVED
-------------------
The penalty also decides the algorithm, which is why these are separate classes
rather than one class with a flag:

- ``LinearRegression``, ``Ridge`` -- the optimum has a closed form; just solve
  a linear system.
- ``Lasso``, ``ElasticNet`` -- ``|w|`` has no derivative at zero, so no
  gradient method reaches an exact zero. Coordinate descent instead.
- ``LogisticRegression`` -- convex but no closed form; hand the gradient to a
  quasi-Newton solver.
- ``SGDClassifier``, ``SGDRegressor`` -- same objectives, approximated one
  mini-batch at a time, for data too large to hold at once.
"""
import warnings

import numpy as np
import scipy.optimize
import scipy.sparse as sp

from ..base import BaseEstimator, ClassifierMixin, RegressorMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import (_check_count, _check_not_nan, _check_penalty, _check_tol, check_X_y,
                     check_array, check_random_state, check_two_classes, softmax, sigmoid)
from ._ridge import solve_ridge
from ._sgd import SGDClassifier, SGDRegressor, one_entry_per_cell


def _add_intercept_stats(X, y):
    X_mean = np.asarray(X.mean(axis=0)).ravel()
    y_mean = y.mean(axis=0)
    return X_mean, y_mean


def _weighted_means(X, y, sample_weight):
    """The means of the columns of X, dense or sparse, and of y."""
    if sample_weight is None:
        return _add_intercept_stats(X, y)
    w = np.asarray(sample_weight, dtype=np.float64)
    return X.T @ w / w.sum(), np.average(y, axis=0, weights=w)


class LinearRegression(BaseEstimator, RegressorMixin):
    """Ordinary least squares: minimise ``||y - Xw||^2``.

    THE GEOMETRY
    ------------
    The reachable predictions ``Xw`` form a subspace -- everything the columns
    of X can build. Usually ``y`` does not lie in it. The closest point that
    does is the perpendicular projection of ``y`` onto that subspace, and
    "perpendicular" means the residual is orthogonal to every column::

        X'(y - Xw) = 0    ==>    X'X w = X'y

    Those are the normal equations, and they are what makes OLS a linear-algebra
    problem rather than an optimization one.

    WHY ``lstsq`` AND NOT ``inv(X'X) @ X'y``
    ----------------------------------------
    The textbook formula is a numerical trap. Forming ``X'X`` squares the
    condition number, so correlated features -- exactly the case where the fit
    is delicate -- lose about half the available precision. Worse, if features
    are perfectly collinear, ``X'X`` is singular and the inverse does not exist,
    though a best fit still does (many, in fact).

    ``lstsq`` sidesteps both by factorising X directly and returning the
    minimum-norm solution when the problem is degenerate.

    THE INTERCEPT
    -------------
    Centring X and y, fitting without an intercept, then recovering
    ``b = mean(y) - mean(X) @ w`` gives the same answer as appending a column
    of ones, but keeps the penalty in the subclasses off the intercept -- where
    it does not belong, since shifting the units of y should not be penalised.
    """

    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse="dense",
                         multi_output=True)
        if self.fit_intercept:
            if sample_weight is not None:
                w = np.asarray(sample_weight, dtype=np.float64)
                X_mean = np.average(X, axis=0, weights=w)
                y_mean = np.average(y, axis=0, weights=w)
            else:
                X_mean, y_mean = _add_intercept_stats(X, y)
            Xc, yc = X - X_mean, y - y_mean
        else:
            Xc, yc = X, y
        if sample_weight is not None:
            sw = np.sqrt(np.asarray(sample_weight, dtype=np.float64))
            Xc, yc = Xc * sw[:, None], (yc.T * sw).T
        coef, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        self.coef_ = coef.T
        self.intercept_ = (y_mean - X_mean @ coef) if self.fit_intercept else 0.0
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return check_array(X, accept_sparse=True) @ self.coef_.T + self.intercept_


class Ridge(BaseEstimator, RegressorMixin):
    """Least squares with an L2 penalty: ``||y - Xw||^2 + alpha*||w||^2``.

    Setting the gradient to zero gives a barely-changed normal equation::

        (X'X + alpha*I) w = X'y

    A diagonal ridge added to ``X'X`` -- hence the name. That tiny change buys
    a great deal:

    *It always has a solution.* ``X'X`` may be singular; ``X'X + alpha*I`` never
    is for ``alpha > 0``, since it lifts every eigenvalue by alpha. Ridge works
    with more features than samples, where OLS is undefined.

    *It stabilises correlated features.* Given two near-identical features, OLS
    is free to put a huge positive weight on one and a huge negative weight on
    the other -- the predictions cancel, the fit looks fine, and the weights are
    nonsense driven by noise. The penalty makes that expensive, so ridge splits
    the weight between them instead.

    *It shrinks, but never to zero.* The penalty's gradient is ``2*alpha*w``,
    which vanishes as w approaches zero, so the pull weakens exactly when it
    would need to be decisive. Every feature keeps a small weight. For actual
    selection, see ``Lasso``.

    ``alpha`` chooses where on the bias-variance curve to sit: 0 is OLS,
    infinity is the null model. ``RidgeCV`` picks it by cross-validation.

    WHAT IT COSTS
    -------------
    With more features than samples, the fit solves a system of ``n`` equations
    in place of ``d`` (see ``_ridge.py``). A sparse X stays sparse, so ``Ridge``
    fits wide text features. ``LinearRegression`` makes a dense copy.
    """

    def __init__(self, alpha=1.0, fit_intercept=True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X, y, sample_weight=None):
        _check_not_nan(self)
        _check_penalty(self.alpha, infinite=True)
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse=True,
                         multi_output=True)
        X_mean, y_mean = np.zeros(X.shape[1]), 0.0
        if self.fit_intercept:
            X_mean, y_mean = _weighted_means(X, y, sample_weight)
        coef = solve_ridge(X, y - y_mean, self.alpha, X_mean, sample_weight)
        self.coef_ = coef.T
        self.intercept_ = (y_mean - X_mean @ coef) if self.fit_intercept else 0.0
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return check_array(X, accept_sparse=True) @ self.coef_.T + self.intercept_


class _CoordinateDescent(BaseEstimator, RegressorMixin):
    """Cyclic coordinate descent for the L1-penalised objectives.

    THE PROBLEM WITH GRADIENTS HERE
    -------------------------------
    ``|w|`` has a corner at zero -- no derivative. Gradient descent hovers
    around the corner, and floating point ensures it lands on 1e-17 rather than
    0.0, so "sparse" solutions are not actually sparse. Yet exact zeros are the
    entire reason to use L1.

    THE FIX: OPTIMIZE ONE WEIGHT AT A TIME
    --------------------------------------
    Freeze every weight but ``w_j``. The objective in that single variable is a
    parabola plus ``alpha*|w_j|``, and that one-dimensional problem has a
    closed-form minimum -- corner included. Cycle over j until nothing moves.

    The closed form is the soft-thresholding operator::

        w_j = sign(rho) * max(|rho| - alpha, 0) / (norm + l2)

    Read it directly: ``rho`` is how much feature j correlates with what the
    other features left unexplained. If that correlation is weaker than alpha,
    ``max(..., 0)`` returns exactly 0.0 -- a real zero, produced by a max, not
    by a limit. Otherwise the weight is pulled toward zero by alpha and stops.
    That single line is what makes lasso a selector.

    Convexity is what licenses the whole approach: coordinate descent can stall
    at a non-optimal corner on a general function, but for this objective --
    smooth plus separable-convex -- coordinate-wise optimality implies global
    optimality.

    THE RESIDUAL TRICK
    ------------------
    Recomputing ``y - Xw`` after each weight would cost O(n*d) per coordinate.
    Instead the residual is updated in place by the one column that changed::

        resid += X[:, j] * (w_j_old - w_j_new)

    O(n) per coordinate, and the reason this scales.
    """

    def __init__(self, alpha=1.0, l1_ratio=1.0, fit_intercept=True,
                 max_iter=1000, tol=1e-4):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        _check_not_nan(self)
        _check_penalty(self.alpha, infinite=True)
        _check_count(self.max_iter, "max_iter")
        X, y = check_X_y(X, y, y_numeric=True, accept_sparse="dense",
                         multi_output=True)
        n, d = X.shape
        if self.fit_intercept:
            X_mean, y_mean = _add_intercept_stats(X, y)
            Xc, yc = X - X_mean, y - y_mean
        else:
            Xc, yc = X, y
        alpha = np.minimum(self.alpha, 1e300)      # inf * 0 would be NaN
        l1 = alpha * self.l1_ratio * n
        l2 = alpha * (1 - self.l1_ratio) * n
        col_sq = (Xc ** 2).sum(axis=0)
        # each target column is a separate problem
        fits = [self._descend(Xc, column, col_sq, l1, l2) for column in np.atleast_2d(yc.T)]
        if y.ndim == 1:
            self.coef_, self.n_iter_ = fits[0]
        else:
            self.coef_ = np.array([w for w, _ in fits])
            self.n_iter_ = [n_iter for _, n_iter in fits]
        self.intercept_ = (y_mean - self.coef_ @ X_mean) if self.fit_intercept else 0.0
        return self

    def _descend(self, Xc, yc, col_sq, l1, l2):
        d = Xc.shape[1]
        w = np.zeros(d)
        resid = yc.copy()
        for it in range(self.max_iter):
            max_delta = 0.0
            for j in range(d):
                if col_sq[j] == 0.0:
                    continue
                w_j = w[j]
                rho = Xc[:, j] @ resid + col_sq[j] * w_j
                new_w = np.sign(rho) * max(abs(rho) - l1, 0.0) / (col_sq[j] + l2)
                if new_w != w_j:
                    resid += Xc[:, j] * (w_j - new_w)
                    w[j] = new_w
                    max_delta = max(max_delta, abs(new_w - w_j))
            if max_delta < self.tol:
                break
        return w, it + 1

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return check_array(X, accept_sparse=True) @ self.coef_.T + self.intercept_


class Lasso(_CoordinateDescent):
    """L1-penalised least squares: ``||y - Xw||^2 + alpha*||w||_1``.

    WHY L1 SELECTS AND L2 DOES NOT
    ------------------------------
    Both penalties can be read as "minimise the error subject to a budget on
    w". The shape of the budget region decides everything.

    L2's region is a ball. L1's is a diamond -- ``|w1| + |w2| <= t`` -- with
    corners ON the axes, and a corner is exactly a point where some coordinate
    is zero.

    The solution is where the growing error contours first touch the budget
    region. A smooth ball is usually touched on a smooth part, at some generic
    point with all coordinates non-zero. A pointy diamond is most easily
    touched at a corner: corners stick out. So L1 lands on the axes, and lands
    there for a whole range of alpha, not by coincidence.

    That geometric picture is exactly what soft-thresholding does numerically:
    it flattens a whole interval of ``rho`` onto zero rather than passing
    through it.

    WHAT TO WATCH OUT FOR
    ---------------------
    Given a group of correlated features, lasso tends to keep one arbitrarily
    and zero the rest -- convenient for parsimony, misleading if you read the
    survivor as "the important one". ``ElasticNet`` exists for that case.
    """

    def __init__(self, alpha=1.0, fit_intercept=True, max_iter=1000, tol=1e-4):
        super().__init__(alpha=alpha, l1_ratio=1.0, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol)

    @classmethod
    def _get_param_names(cls):
        return ["alpha", "fit_intercept", "max_iter", "tol"]


class ElasticNet(_CoordinateDescent):
    """Both penalties at once: ``alpha * (l1_ratio*||w||_1 + (1-l1_ratio)/2*||w||^2)``.

    Lasso's weakness is correlated features: it picks one and discards its
    twins, and which one it picks can flip with a small change in the data.
    Ridge's weakness is that it never selects.

    Mixing them gives the "grouping effect": the L1 part still zeroes whole
    irrelevant features, while the L2 part encourages correlated survivors to
    share weight rather than fight over it. The result is stabler than lasso
    and sparser than ridge.

    ``l1_ratio`` slides between them -- 1.0 is lasso, 0.0 is ridge.
    """

    def __init__(self, alpha=1.0, l1_ratio=0.5, fit_intercept=True,
                 max_iter=1000, tol=1e-4):
        super().__init__(alpha=alpha, l1_ratio=l1_ratio,
                         fit_intercept=fit_intercept, max_iter=max_iter, tol=tol)


class LogisticRegression(BaseEstimator, ClassifierMixin):
    """Linear classification by maximum likelihood. A classifier, despite the name.

    THE MODEL
    ---------
    A linear score ``z = Xw + b`` is unbounded, and probabilities are not. The
    sigmoid maps one onto the other::

        p = 1 / (1 + exp(-z))

    This is not an arbitrary squashing choice. Rearranged, it says the model is
    linear in the LOG-ODDS::

        log(p / (1 - p)) = z

    which is what "linear model" means here, and why coefficients are read as
    "a unit of this feature multiplies the odds by ``exp(w_j)``". For more than
    two classes, softmax generalises it.

    THE LOSS
    --------
    Fit by maximising the likelihood of the observed labels, equivalently
    minimising the negative log-likelihood::

        -sum_i [ y_i*log(p_i) + (1-y_i)*log(1-p_i) ]

    Squared error is a poor fit here: it is non-convex under the sigmoid, and
    it barely punishes confident mistakes. Log-loss is convex, and its penalty
    for a confidently wrong answer grows without bound -- which is what you
    want a classifier to fear.

    THE GRADIENT
    ------------
    Despite the sigmoid and the log, the gradient collapses to::

        dL/dw = X' (p - y)

    "error times input", the same form as least squares. The sigmoid's
    derivative cancels exactly against the log-loss's -- not a coincidence, but
    a property of matching an exponential-family likelihood to its canonical
    link.

    NO CLOSED FORM
    --------------
    ``p`` depends on ``w`` non-linearly, so unlike least squares there is
    nothing to solve directly. The problem is convex with no local minima, so
    the analytic gradient is handed to L-BFGS, which builds a curvature
    estimate from successive gradients and converges in far fewer passes than
    plain gradient descent -- without ever forming the Hessian.

    THE PENALTY
    -----------
    ``C`` is INVERSE regularisation strength (small C, strong penalty), which
    is the SVM convention rather than the ``alpha`` used by Ridge. With
    ``r = l1_ratio``, the penalty of the weights is::

        (r * sum |w| + (1 - r) / 2 * sum w^2) / C

    * ``l1_ratio=0`` (default): L2. The fastest fit, and usually the best
      accuracy.
    * ``l1_ratio=1``: L1. Most weights are exactly zero. Use it to select
      features, or for a small model.
    * between 0 and 1: elastic net. Use it when features are correlated and
      you want to keep the group.

    ``|w|`` has no derivative at zero, so L1 needs one trick: write
    ``w = u - v`` with ``u, v >= 0``. Then ``|w|`` is ``u + v``, the problem is
    smooth, and the bounds make exact zeros. L-BFGS-B solves it (Kazama and
    Tsujii, "Evaluation and Extension of Maximum Entropy Models with Inequality
    Constraints", EMNLP 2003). The fit stops when no weight violates its
    optimality condition by more than ``tol``, for the mean loss of a row.
    """

    l1_ratio = 0.0          # for a model that an older version saved

    def __init__(self, C=1.0, fit_intercept=True, max_iter=200, tol=1e-6,
                 l1_ratio=0.0):
        self.C = C
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.l1_ratio = l1_ratio

    def fit(self, X, y, sample_weight=None):
        _check_not_nan(self)
        _check_tol(self.tol)
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError(f"l1_ratio must be from 0 to 1, got {self.l1_ratio!r}")
        l2 = 1 - self.l1_ratio
        X, y = check_X_y(X, y, accept_sparse=True)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        n, d = X.shape
        k = len(self.classes_)
        n_out = 1 if k == 2 else k
        Y = None if k == 2 else np.eye(k)[y_idx]
        sw = np.ones(n) if sample_weight is None \
            else np.asarray(sample_weight, dtype=np.float64)

        def unpack(theta):
            W = theta[: d * n_out].reshape(d, n_out)
            b = theta[d * n_out:] if self.fit_intercept else np.zeros(n_out)
            return W, b

        def loss_grad(theta):
            W, b = unpack(theta)
            Z = X @ W + b
            if k == 2:
                z = Z.ravel()
                p = sigmoid(z)
                eps = 1e-15
                nll = -np.sum(sw * (y_idx * np.log(p + eps)
                                    + (1 - y_idx) * np.log(1 - p + eps)))
                dz = (sw * (p - y_idx))[:, None]
            else:
                P = softmax(Z, axis=1)
                nll = -np.sum(sw * np.log(P[np.arange(n), y_idx] + 1e-15))
                dz = (P - Y) * sw[:, None]
            reg = l2 * (0.5 / self.C * np.sum(W ** 2))
            gW = X.T @ dz + l2 * (W / self.C)
            gW = np.asarray(gW)
            grad = [gW.ravel()]
            if self.fit_intercept:
                grad.append(dz.sum(axis=0))
            return nll + reg, np.concatenate(grad)

        n_params = d * n_out + (n_out if self.fit_intercept else 0)
        if self.l1_ratio == 0:
            res = scipy.optimize.minimize(
                loss_grad, np.zeros(n_params), jac=True, method="L-BFGS-B",
                options={"maxiter": self.max_iter, "gtol": self.tol})
        else:
            res = self._minimise_with_l1(loss_grad, n_params, d * n_out, sw.sum())
        if not res.success:
            warnings.warn(
                f"LogisticRegression did not converge in {res.nit} iterations. "
                "Scale the features or raise max_iter.", UserWarning, stacklevel=2)
        W, b = unpack(res.x)
        self.coef_ = W.T
        self.intercept_ = b
        self.n_iter_ = res.nit
        return self

    def _minimise_with_l1(self, loss_grad, n_params, n_weights, total_weight):
        """The smooth problem in ``u``, the intercepts and ``v``, where ``w = u - v``."""
        l1 = self.l1_ratio / self.C

        def split_loss_grad(params):
            theta, v = params[:n_params].copy(), params[n_params:]
            penalty = l1 * (theta[:n_weights].sum() + v.sum())
            theta[:n_weights] -= v
            loss, grad = loss_grad(theta)
            grad_v = l1 - grad[:n_weights]
            grad[:n_weights] += l1
            # the mean loss, so that tol does not depend on the number of rows
            return ((loss + penalty) / total_weight,
                    np.concatenate([grad, grad_v]) / total_weight)

        lower = np.zeros(n_params + n_weights)
        lower[n_weights:n_params] = -np.inf             # the intercepts
        x, n_iter = np.zeros(len(lower)), 0
        while True:
            res = scipy.optimize.minimize(
                split_loss_grad, x, jac=True, method="L-BFGS-B",
                bounds=scipy.optimize.Bounds(lower, np.inf),
                options={"maxiter": self.max_iter - n_iter, "maxfun": 10 * self.max_iter,
                         "gtol": self.tol, "ftol": 0})
            x, n_iter = res.x, n_iter + res.nit
            # how far a unit step down the slope moves inside the bounds, at most
            violation = np.abs(np.minimum(res.jac, x - lower)).max()
            # L-BFGS-B reports success after one step that leaves the loss equal,
            # also far from the optimum. A new start forgets the bad curvature.
            if violation <= self.tol or n_iter >= self.max_iter or res.nit == 0:
                break
        res.nit, res.success = n_iter, violation <= self.tol
        v = res.x[n_params:]
        res.x = res.x[:n_params]
        res.x[:n_weights] -= v
        return res

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, accept_sparse=True)
        scores = X @ self.coef_.T + self.intercept_
        scores = np.asarray(scores)
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict_proba(self, X):
        scores = self.decision_function(X)
        if len(self.classes_) == 1:
            return np.ones((len(scores), 1))
        if scores.ndim == 1:
            p = sigmoid(scores)
            return np.column_stack([1 - p, p])
        return softmax(scores, axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class Perceptron(BaseEstimator, ClassifierMixin):
    """Correct the weights after each mistake, and only then.

    For each row, predict. When the prediction is right, do nothing. When it is
    wrong, add the row to the weights of the true class and take it off the
    weights of the class that won. There is no loss to tune and no step size
    that matters: ``eta0`` only scales the weights.

    When a flat boundary separates the classes, the perceptron makes a finite
    number of mistakes and then stops (Novikoff, 1962). When none does, the
    weights never settle.

    MORE THAN TWO CLASSES
    ---------------------
    This is the multiclass perceptron (Crammer and Singer, JMLR 3, 2003, with
    the whole step on the strongest wrong class), not one-vs-rest as in
    scikit-learn. One-vs-rest needs each class to be separable from all the
    others together. This rule needs only that the true class can win, which is
    true more often, and each step compares the scores that ``predict``
    compares. With two classes the two forms are the same.

    WHEN IT STOPS
    -------------
    After an epoch with no mistake, or after ``max_iter`` epochs. With a number
    for ``tol``, also after ``n_iter_no_change`` epochs in sequence that did not
    lower the best loss by ``tol``. The loss is the mean distance by which the
    wrong class won. This saves time when no flat boundary separates the classes.

    Use it for a quick linear baseline. ``SGDClassifier`` has a margin, so it
    usually predicts better.
    """

    # the values for a model that an older version saved without them
    tol = None
    n_iter_no_change = 5

    def __init__(self, max_iter=1000, eta0=1.0, shuffle=True, random_state=None,
                 tol=None, n_iter_no_change=5):
        self.max_iter = max_iter
        self.eta0 = eta0
        self.shuffle = shuffle
        self.random_state = random_state
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change

    def fit(self, X, y):
        _check_not_nan(self)
        _check_count(self.max_iter, "max_iter")
        X, y = check_X_y(X, y, accept_sparse=True)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        check_two_classes(self, self.classes_)
        y_idx = self._le.transform(y)
        n, d = X.shape
        k = len(self.classes_)
        if k == 2:
            weights, learn, target = np.zeros(d), self._learn_sign, 2.0 * y_idx - 1.0
            intercept = np.zeros(1)
        else:
            weights, learn, target = np.zeros((d, k)), self._learn_class, y_idx
            intercept = np.zeros(k)
        rows = _rows(X)
        rng = check_random_state(self.random_state)
        best, stale = np.inf, 0
        for epoch in range(self.max_iter):
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            misses = [learn(weights, intercept, *rows[i], target[i]) for i in order]
            misses = [miss for miss in misses if miss is not None]
            if not misses:
                break
            if self.tol is not None:
                loss = sum(misses) / n
                stale = 0 if loss < best - self.tol else stale + 1
                best = min(best, loss)
                if stale >= self.n_iter_no_change:
                    break
        self.n_iter_ = epoch + 1
        self.coef_ = weights.T
        self.intercept_ = float(intercept[0]) if k == 2 else intercept
        return self

    # Each rule returns None for a right prediction, else the size of the miss.

    def _learn_sign(self, w, b, columns, x, sign):
        margin = sign * (x @ w[columns] + b[0])
        if margin > 0:
            return None
        w[columns] += self.eta0 * sign * x
        b += self.eta0 * sign
        return -margin

    def _learn_class(self, W, b, columns, x, true):
        scores = x @ W[columns] + b
        own = scores[true]
        scores[true] = -np.inf
        rival = scores.argmax()
        if own > scores[rival]:
            return None
        W[columns, true] += self.eta0 * x
        W[columns, rival] -= self.eta0 * x
        b[true] += self.eta0
        b[rival] -= self.eta0
        return scores[rival] - own

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        return check_array(X, accept_sparse=True) @ self.coef_.T + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[np.argmax(scores, axis=1)]


def _rows(X):
    """The rows of X as pairs (columns, values)."""
    if not sp.issparse(X):
        return [(slice(None), x) for x in X]
    X = one_entry_per_cell(X)
    return [(X.indices[start:stop], X.data[start:stop])
            for start, stop in zip(X.indptr[:-1], X.indptr[1:])]


from ._robust import (  # noqa: E402
    HuberRegressor, QuantileRegressor, TheilSenRegressor, RANSACRegressor,
)
from ._bayes_glm import (  # noqa: E402
    BayesianRidge, ARDRegression, PoissonRegressor, GammaRegressor,
    TweedieRegressor, RidgeCV, LassoCV, ElasticNetCV, LogisticRegressionCV,
    OrthogonalMatchingPursuit,
)

from ._lars import (Lars, LassoLars, LinearSVR, RidgeClassifier,
                    MultiTaskLasso, MultiTaskElasticNet)
from ._nb_svm import NBSVMClassifier
from ._online import (PassiveAggressiveClassifier, PassiveAggressiveRegressor,
                      AROWClassifier, SCWClassifier, WinnowClassifier)
from ._analytic import AnalyticIncrementalClassifier

__all__ = [
    "LinearRegression", "Ridge", "Lasso", "ElasticNet", "LogisticRegression",
    "Perceptron", "SGDClassifier", "SGDRegressor",
    "HuberRegressor", "QuantileRegressor", "TheilSenRegressor",
    "RANSACRegressor", "BayesianRidge", "ARDRegression", "PoissonRegressor",
    "GammaRegressor", "TweedieRegressor", "RidgeCV", "LassoCV", "ElasticNetCV",
    "LogisticRegressionCV", "OrthogonalMatchingPursuit", "NBSVMClassifier",
    "PassiveAggressiveClassifier", "PassiveAggressiveRegressor",
    "AROWClassifier", "SCWClassifier", "WinnowClassifier",
    "Lars", "LassoLars", "LinearSVR", "RidgeClassifier", "MultiTaskLasso",
    "MultiTaskElasticNet", "AnalyticIncrementalClassifier",
]
