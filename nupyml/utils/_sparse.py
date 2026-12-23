"""Helpers for estimators that keep a CSR matrix sparse."""
import numpy as np
import scipy.sparse as sp

# Entries of the largest dense array that a block of rows may need.
BLOCK_ENTRIES = 2 ** 21


def canonical_csr(X):
    """``X`` as a ``csr_array`` with sorted columns, no duplicates and no stored zeros.

    ``X`` itself does not change.
    """
    out = sp.csr_array(X)
    if not out.has_canonical_format or not out.data.all():
        out = out.copy()
        out.sum_duplicates()
        out.eliminate_zeros()
    return out


def row_blocks(n_rows, width):
    """Slices over the rows, each with at most ``BLOCK_ENTRIES`` entries of ``width``."""
    step = max(1, BLOCK_ENTRIES // max(width, 1))
    return [slice(i, min(i + step, n_rows)) for i in range(0, n_rows, step)]


def squared_norms(X):
    """The squared Euclidean norm of each row, for a dense or a sparse ``X``."""
    if sp.issparse(X):
        return X.multiply(X).sum(axis=1)
    return np.einsum("ij,ij->i", X, X)


def used_columns(X, M):
    """``X`` and ``M.T`` cut down to the columns where ``X`` has values.

    The cost of a product then depends on the values of ``X``, not on its
    width: one short text against a wide ``M`` is cheap.
    """
    if X.shape[1] != M.shape[1]:
        raise ValueError(f"X has {X.shape[1]} features, but the model was fitted "
                         f"with {M.shape[1]}")
    used, place = np.unique(X.indices, return_inverse=True)
    return (sp.csr_array((X.data, place, X.indptr), shape=(X.shape[0], len(used))),
            M.T[used])
