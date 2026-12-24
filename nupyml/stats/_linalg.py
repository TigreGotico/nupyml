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


def least_squares(X, y):
    """Fit ``y`` on the columns of ``X``; return ``(coef, half, rank)``.

    ``half @ half.T`` is ``pinv(X.T @ X)``, and the columns of ``X @ half`` are
    orthonormal. Each column is divided by its largest value, so that a column
    of large values does not hide the others. ``coef`` comes from the QR of the
    table and ``y`` together: a product of ``pinv(X)`` with ``y`` loses digits.
    """
    p = X.shape[1]
    size = np.abs(X).max(axis=0, initial=0.0)
    size[size == 0] = 1.0
    R = _triangle(np.column_stack([X / size, y]))
    U, s, Vt = np.linalg.svd(R[:, :p])
    rank = int((s > max(X.shape) * np.finfo(float).eps * s.max(initial=0.0)).sum())
    half = Vt[:rank].T / s[:rank] / size[:, None]
    if rank < p:
        # of all solutions, the shortest in the units of X
        null = np.linalg.qr(Vt[rank:].T / size[:, None])[0]
        half -= null @ (null.T @ half)
    return half @ (U[:, :rank].T @ R[:, p]), half, rank
