"""Least squares that does not square the condition number of the table."""
import numpy as np


def _triangle(A):
    """The R factor of ``A = QR``, by blocks of rows when ``A`` is tall."""
    rows = max(1000, 2 * A.shape[1])
    blocks = len(A) // rows
    if blocks > 1:      # the R of the stacked R of the blocks, which is faster
        heads = np.linalg.qr(A[:blocks * rows].reshape(blocks, rows, A.shape[1]), mode="r")
        A = np.vstack([heads.reshape(-1, A.shape[1]), A[blocks * rows:]])
    return np.linalg.qr(A, mode="r")


def least_squares(X, y, one=None, precision=0.0):
    """Fit ``y`` on the columns of ``X``; return ``(coef, half, rank, constant)``.

    ``half @ half.T`` is ``pinv(X.T @ X)``, and the columns of ``X @ half`` are
    orthonormal. Each column is divided by its largest value, so that a column
    of large or small values counts as the others do. ``coef`` comes from the QR
    of the table and ``y`` together: a product of ``pinv(X)`` with ``y`` loses
    digits.

    ``constant`` says whether ``one`` is a sum of the columns, apart from the
    rounding of the columns, whose relative size is ``precision``. It is
    ``False`` without ``one``.
    """
    n, p = X.shape
    size = np.abs(X).max(axis=0, initial=0.0)
    size[size == 0] = 1.0
    R = _triangle(np.column_stack([X / size, y] if one is None else [X / size, y, one]))
    U, s, Vt = np.linalg.svd(R[:, :p])
    eps = np.finfo(float).eps
    rank = int((s > max(n, p) * eps * s.max(initial=0.0)).sum())
    U, s, row_space, null_space = U[:, :rank], s[:rank], Vt[:rank].T, Vt[rank:].T
    constant = False
    if one is not None:
        target = R[:, -1]
        inside = U.T @ target
        weights = np.abs(row_space @ (inside / s))
        # the largest error that rounding leaves, for an exact sum of columns
        limit = max(max(n, p) * eps, 8 * precision) * (
            np.linalg.norm(target) + weights @ np.linalg.norm(R[:, :p], axis=0))
        constant = bool(np.linalg.norm(target - U @ inside) <= limit)
    half = row_space / s / size[:, None]
    if rank < p:
        # of all solutions, the shortest in the units of X
        null = np.linalg.qr(null_space / size[:, None])[0]
        half -= null @ (null.T @ half)
    return half @ (U.T @ R[:, p]), half, rank, constant
