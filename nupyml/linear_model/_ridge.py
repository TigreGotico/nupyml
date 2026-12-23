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
"""
import warnings

import numpy as np
import scipy.sparse as sp

_DIRECT_SIDE = 1000         # a Gram matrix of this side takes 8 MB
_CG_TOL = 1e-10
_CG_MAX_ITER = 2000


def solve_ridge(X, Y, alpha, mean, sample_weight=None):
    """Minimise ``||Y - (X - mean) W||^2 + alpha ||W||^2``; returns ``W``.

    ``Y`` is centred by the caller and has one or two dimensions, and ``W`` has
    the same number of dimensions. ``sample_weight`` multiplies the squared
    error of each row.
    """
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
    n, d = A.shape
    if n < d and alpha > 0:
        return A.T @ np.linalg.solve(A @ A.T + alpha * np.eye(n), Y)
    return np.linalg.solve(A.T @ A + alpha * np.eye(d), A.T @ Y)


def _solve_sparse(X, Y, alpha, mean, root):
    n, d = X.shape
    dual = n < d

    def times(V):                               # A V
        return X @ V - np.outer(root, mean @ V)

    def transposed_times(U):                    # A' U
        return X.T @ U - np.outer(mean, root @ U)

    # With Z = X or X', the system is Z'Z less the centring, a matrix of rank two:
    # Z'Z - u c' - c u' + (v'v) u u'
    if dual:
        Z, u, v, B = X.T, root, mean, Y
    else:
        Z, u, v, B = X, mean, root, transposed_times(Y)
    c = Z.T @ v
    # after centring, the dual system without a penalty is singular
    if min(n, d) <= _DIRECT_SIDE and not (dual and alpha == 0):
        shift = np.outer(u, c)
        system = (Z.T @ Z).toarray() - shift - shift.T + (v @ v) * np.outer(u, u)
        system[np.diag_indices_from(system)] += alpha
        S = np.linalg.solve(system, B)
    else:
        squares = np.asarray(Z.multiply(Z).sum(axis=0)).ravel()
        diagonal = squares - 2 * u * c + (v @ v) * u ** 2 + alpha
        first, second = (transposed_times, times) if dual else (times, transposed_times)
        S = _conjugate_gradients(lambda V: second(first(V)) + alpha * V, B, diagonal)
    return transposed_times(S) if dual else S


def _conjugate_gradients(product, B, diagonal):
    """Solve ``M S = B`` for each column of B, preconditioned with the diagonal."""
    inverse = np.divide(1.0, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0)[:, None]
    S = np.zeros_like(B)
    residual = B.copy()
    direction = inverse * residual
    rho = np.sum(residual * direction, axis=0)
    limit = _CG_TOL * np.linalg.norm(B, axis=0)
    for _ in range(_CG_MAX_ITER):
        if np.all(np.linalg.norm(residual, axis=0) <= limit):
            return S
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
    warnings.warn(
        f"The ridge solver did not converge in {_CG_MAX_ITER} iterations. "
        "Scale the features or raise alpha.", UserWarning, stacklevel=5)
    return S
