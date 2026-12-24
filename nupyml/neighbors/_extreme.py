"""Distances for values whose squares do not fit in a float.

A squared distance is infinite above about 1e154 and 0 below about 1e-162.
The searches compute as usual and use these functions only when a value or a
result shows that the squares failed.
"""
import numpy as np
import scipy.sparse as sp

from ..utils._sparse import row_blocks, squared_norms

SMALL, LARGE = 1e-150, 1e150    # outside, a square loses precision or overflows


def largest(X):
    """The largest absolute value of a dense or a sparse ``X``."""
    return np.abs(X.data if sp.issparse(X) else X).max(initial=0.0)


def _row_largest(X):
    if not sp.issparse(X):
        return np.abs(X).max(axis=1, initial=0.0)
    return abs(X).max(axis=1).toarray().ravel()


def _divide_rows(X, by):
    if not sp.issparse(X):
        return X / by[:, None]
    return sp.csr_array((X.data / np.repeat(by, np.diff(X.indptr)), X.indices, X.indptr),
                        shape=X.shape)


def _unit(top):
    """The power of two below ``top``: a division by it changes no digit."""
    return np.ldexp(1.0, np.frexp(top)[1] - 1)


def extreme_rows(X):
    """Mark each row whose largest absolute value is too large or too small to square."""
    top = _row_largest(X)
    return (top > LARGE) | ((0 < top) & (top < SMALL))


def safe_rows(X):
    """``X`` with each row of extreme values brought near 1.

    For the cosine, which does not depend on the length of a row.
    """
    size = squared_norms(X)
    bad = ~((size > SMALL ** 2) & (size < LARGE ** 2))
    if not bad.any():
        return X
    top = _row_largest(X)
    top[~bad | (top == 0)] = 1.0
    return _divide_rows(X, _unit(top))


def distances(data, q):
    """Euclidean distance of the one-row ``q`` to each row of ``data``."""
    if sp.issparse(data):
        q = sp.csr_array(q)
        width = q.nnz + np.diff(data.indptr).max()
    else:
        q = q.toarray() if sp.issparse(q) else q
        width = data.shape[1]
    return np.concatenate([_distances(data[rows], q)
                           for rows in row_blocks(data.shape[0], width)])


def _distances(data, q):
    if sp.issparse(data):
        difference = sp.csr_array(data - q[np.zeros(data.shape[0], dtype=int)])
    else:
        difference = data - q
    top = _row_largest(difference)
    unit = _unit(np.where(np.isfinite(top), top, 1.0))
    with np.errstate(invalid="ignore", over="ignore"):
        d = unit * np.sqrt(squared_norms(_divide_rows(difference, unit)))
    d[np.isinf(top)] = np.inf
    return d


def _differ(data, Q, row, col):
    """Mark each pair where query ``row`` and training row ``col`` are not equal."""
    out = np.zeros(len(row), dtype=bool)
    if sp.issparse(data):
        Q = sp.csr_array(Q)
    for part in row_blocks(len(row), data.shape[1]):
        q = Q[row[part]]
        if sp.issparse(q) and not sp.issparse(data):
            q = q.toarray()
        out[part] = np.asarray((data[col[part]] != q).sum(axis=1) > 0).ravel()
    return out


def keep_within(data, Q, found, r):
    """Cut the rows that a search found for a radius below ``SMALL`` to the true ones.

    A search sees a square below ``SMALL ** 2`` as 0, so it finds rows that differ.
    """
    if not sum(map(len, found)):
        return found
    row = np.repeat(np.arange(len(found)), [len(f) for f in found])
    ends = np.cumsum([len(f) for f in found])
    col = np.concatenate(found)
    keep = ~_differ(data, Q, row, col)
    if r > 0:           # a row that differs is never at distance 0
        for i in np.unique(row[~keep]):
            start = ends[i] - len(found[i])
            at = start + np.flatnonzero(~keep[start:ends[i]])
            keep[at] = distances(data[col[at]], Q[[i]]) <= r
    return [f[k] for f, k in zip(found, np.split(keep, ends[:-1]))]


def repair(data, Q, dist, idx):
    """Search again, in place, for the queries whose squared distances failed."""
    bad = ~np.isfinite(dist).all(axis=1)
    row, col = np.nonzero(dist < SMALL)
    if len(row):        # a small distance is right only between equal rows
        bad[row[_differ(data, Q, row, idx[row, col])]] = True
    for i in np.flatnonzero(bad):
        d = distances(data, Q[[i]])
        order = np.argsort(d, kind="stable")[:dist.shape[1]]
        dist[i], idx[i] = d[order], order
