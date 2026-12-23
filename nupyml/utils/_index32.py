"""Index width of the sparse arrays that nupyml builds."""
import numpy as np


def narrow_indices(A):
    """Give a CSR array 32-bit indices when they fit.

    A sparse array keeps the width of the indices it was built from. csgraph
    of older scipy and many other libraries accept only 32 bits.
    """
    if max(A.nnz, *A.shape) <= np.iinfo(np.int32).max:
        A.indices = A.indices.astype(np.int32, copy=False)
        A.indptr = A.indptr.astype(np.int32, copy=False)
    return A
