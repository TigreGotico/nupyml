"""The ridge equations for a dense and for a sparse X.

WHICH SIDE TO SOLVE
-------------------
With centred data ``A`` (n rows, d columns) the weights have two forms::

    w = (A'A + alpha*I)^-1 A' y        d equations (primal)
    w = A' (A A' + alpha*I)^-1 y       n equations (dual)

They are equal for ``alpha > 0`` (Saunders, Gammerman and Vovk, ICML 1998), so
the solver takes the smaller side.

SPARSE DATA STAYS SPARSE
------------------------
Centring would fill every zero, so it stays a formula: ``A = X - r m'``, with
the column means ``m`` and a vector ``r`` of ones (or of root sample weights).
A small system goes to a direct solver. A large one goes to conjugate gradients
(Hestenes and Stiefel, 1952), which need only products with ``A``, for all the
targets at once.

The formula subtracts large numbers when the mean of a column is far above its
spread. A CSR matrix with more than a third of its cells filled takes about the
memory of an array, so it becomes one and the centring is exact.

COLUMNS WITH VERY DIFFERENT SCALES
----------------------------------
In the primal system each column has its own row, so its scale does no harm. The
dual system adds the columns up, and a large one hides the small ones. The solver
therefore checks ``y - A w - alpha u`` of a dual solution ``w = A' u``, and solves
the primal system directly when the dual one, or conjugate gradients, did not
reach the solution.
"""
import warnings

import numpy as np
import scipy.sparse as sp

_DIRECT_SIDE = 1000         # a Gram matrix of this side takes 8 MB
_CG_TOL = 1e-10
_CG_MAX_ITER = 2000
_FALLBACK_SIDE = 10_000     # 800 MB
_DUAL_TOL = 1e-8


def solve_ridge(X, Y, alpha, mean, sample_weight=None):
    """Minimise ``||Y - (X - mean) W||^2 + alpha ||W||^2``; returns ``W``.

    ``Y`` is centred by the caller and has one or two dimensions, and ``W`` has
    the same number of dimensions. ``sample_weight`` multiplies the squared
    error of each row.
    """
    if np.ndim(alpha) == 0 and alpha == np.inf:
        return np.zeros((X.shape[1],) + Y.shape[1:])
    if sp.issparse(X) and 3 * X.nnz > X.shape[0] * X.shape[1]:
        X = X.toarray()
    root = np.ones(X.shape[0])
    if sample_weight is not None:
        root = np.sqrt(np.asarray(sample_weight, dtype=np.float64))
        Y = (Y.T * root).T
    if sp.issparse(X):
        if sample_weight is not None:
            X = X.copy()
            X.data *= np.repeat(root, np.diff(X.indptr))
        W = _solve_sparse(X, Y.reshape(len(Y), -1), alpha, mean, root)
        return W.reshape((-1,) + Y.shape[1:])
    A = X - mean
    if sample_weight is not None:
        A = A * root[:, None]
    return _solve_dense(A, Y, alpha)


def _solve_dense(A, Y, alpha):
    n, d = A.shape
    if n < d and alpha > 0:
        S = np.linalg.solve(A @ A.T + alpha * np.eye(n), Y)
        W = A.T @ S
        if _is_small(Y - A @ W - alpha * S, Y):
            return W
        if d > _FALLBACK_SIDE:
            _warn_inexact()
            return W
    return np.linalg.solve(A.T @ A + alpha * np.eye(d), A.T @ Y)


def _is_small(residual, Y):
    return np.all(np.linalg.norm(residual, axis=0) <= _DUAL_TOL * np.linalg.norm(Y, axis=0))


def _warn_inexact():
    warnings.warn("The ridge solver did not converge. Scale the features or raise alpha.",
                  UserWarning, stacklevel=5)


def _solve_sparse(X, Y, alpha, mean, root):
    n, d = X.shape
    dual = n < d

    def times(V):                               # A V
        return X @ V - np.outer(root, mean @ V)

    def transposed_times(U):                    # A' U
        return X.T @ U - np.outer(mean, root @ U)

    if dual:
        # after centring, the dual system without a penalty is singular
        if n <= _DIRECT_SIDE and alpha > 0:
            S = np.linalg.solve(_centred_gram(X.T, root, mean, alpha), Y)
        else:
            S, _ = _conjugate_gradients(lambda V: times(transposed_times(V)) + alpha * V,
                                        Y, _gram_diagonal(X.T, root, mean, alpha))
        W = transposed_times(S)
        solved = _is_small(Y - times(W) - alpha * S, Y)
    elif d > _DIRECT_SIDE:
        W, solved = _conjugate_gradients(lambda V: transposed_times(times(V)) + alpha * V,
                                         transposed_times(Y),
                                         _gram_diagonal(X, mean, root, alpha))
    else:
        return np.linalg.solve(_centred_gram(X, mean, root, alpha), transposed_times(Y))
    if solved:
        return W
    if alpha > 0 and d <= _FALLBACK_SIDE:
        return np.linalg.solve(_centred_gram(X, mean, root, alpha), transposed_times(Y))
    _warn_inexact()
    return W


def _gram_diagonal(Z, u, v, alpha):
    """The diagonal of ``_centred_gram``."""
    squares = np.asarray(Z.multiply(Z).sum(axis=0)).ravel()
    return squares - 2 * u * (Z.T @ v) + (v @ v) * u ** 2 + alpha


def _centred_gram(Z, u, v, alpha):
    """``(Z - v u')' (Z - v u') + alpha I`` as an array."""
    shift = np.outer(u, Z.T @ v)
    system = (Z.T @ Z).toarray() - shift - shift.T + (v @ v) * np.outer(u, u)
    system[np.diag_indices_from(system)] += alpha
    return system


def _conjugate_gradients(product, B, diagonal):
    """Solve ``M S = B`` for each column of B, preconditioned with the diagonal.

    Returns ``S`` and whether each column converged.
    """
    inverse = np.divide(1.0, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0)[:, None]
    S = np.zeros_like(B)
    residual = B.copy()
    direction = inverse * residual
    rho = np.sum(residual * direction, axis=0)
    limit = _CG_TOL * np.linalg.norm(B, axis=0)
    for _ in range(_CG_MAX_ITER):
        if np.all(np.linalg.norm(residual, axis=0) <= limit):
            return S, True
        image = product(direction)
        curvature = np.sum(direction * image, axis=0)
        # a column that is solved to the last digit has no direction left
        step = np.divide(rho, curvature, out=np.zeros_like(rho), where=curvature > 0)
        S += step * direction
        residual -= step * image
        scaled = inverse * residual
        rho_next = np.sum(residual * scaled, axis=0)
        direction = scaled + np.divide(rho_next, rho, out=np.zeros_like(rho),
                                       where=rho > 0) * direction
        rho = rho_next
    return S, False
