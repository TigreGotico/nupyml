"""Exact neighbour search that compares each query with each training row."""
import numpy as np
import scipy.sparse as sp

from ..utils._sparse import canonical_csr, row_blocks, squared_norms
from ._extreme import safe_rows


class _BruteForce:
    """Brute-force search with the query methods of ``cKDTree``.

    A tree splits on coordinates, so it needs dense rows. A product of two
    sparse matrices gives all the inner products of a block of queries, and
    the distances follow from them::

        euclidean    |q - x|^2 = |q|^2 + |x|^2 - 2 q.x
        cosine       1 - q.x / (|q| |x|)

    A row of zeros has no direction. Its cosine distance to each row is 1, the
    distance of two rows that share no feature.

    Rows at the same distance are in the order of the training data.
    """

    def __init__(self, X, metric):
        self.metric = metric
        self.X = self._prepare(X)
        # one row for each feature: the training rows that contain it
        self.X_T = sp.csr_array(self.X.T) if sp.issparse(X) else None
        self.sq_norms = squared_norms(self.X)
        self.n, self.m = X.shape

    def _prepare(self, X):
        """CSR input in one canonical form; rows of length one for the cosine."""
        if sp.issparse(X):
            X = canonical_csr(X)
        if self.metric != "cosine":
            return X
        X = safe_rows(X)
        length = np.sqrt(squared_norms(X))
        length[length == 0] = 1.0
        if not sp.issparse(X):
            return X / length[:, None]
        return sp.csr_array((X.data / np.repeat(length, np.diff(X.indptr)),
                             X.indices, X.indptr), shape=X.shape)

    def _blocks(self, Q):
        """Rows of ``Q`` with their distances; squared for the Euclidean metric."""
        if sp.issparse(self.X) and not sp.issparse(Q):
            Q = sp.csr_array(Q)
        Q = self._prepare(Q)
        for rows in row_blocks(Q.shape[0], self.n):
            q = Q[rows]
            products = ((q @ self.X_T).toarray() if sp.issparse(self.X)
                        else np.asarray(q @ self.X.T))
            if self.metric == "cosine":
                yield rows, np.clip(1.0 - products, 0.0, 2.0)
                continue
            size = squared_norms(q)[:, None] + self.sq_norms
            D = size - 2.0 * products
            # the subtraction leaves only rounding for rows that are almost equal,
            # and nothing when a square overflowed
            near, x = np.nonzero((D < 1e-3 * size) | ~np.isfinite(size))
            longest = np.diff(q.indptr).max() + np.diff(self.X.indptr).max()
            for part in row_blocks(len(near), longest):
                difference = q[near[part]] - self.X[x[part]]
                D[near[part], x[part]] = squared_norms(difference)
            yield rows, D

    def query(self, Q, k):
        """Distances and indices of the ``k`` nearest rows, nearest first."""
        dist = np.empty((Q.shape[0], k))
        idx = np.empty((Q.shape[0], k), dtype=np.intp)
        for rows, D in self._blocks(Q):
            last = np.partition(D, k - 1, axis=1)[:, k - 1:k]
            tied = D == last
            # an empty query is equally far from all rows: k ties are enough
            row, col = np.nonzero((D < last) | tied & (np.cumsum(tied, axis=1) <= k))
            order = np.lexsort((col, D[row, col], row))
            first = np.searchsorted(row, np.arange(len(D)))
            chosen = order[first[:, None] + np.arange(k)]
            idx[rows] = col[chosen]
            dist[rows] = np.take_along_axis(D, idx[rows], axis=1)
        return dist if self.metric == "cosine" else np.sqrt(dist), idx

    def query_ball_point(self, Q, r):
        """For each query, the indices of the rows at distance ``r`` or less."""
        limit = r if self.metric == "cosine" else r * r
        return [np.flatnonzero(row <= limit) for _, D in self._blocks(Q) for row in D]
