"""Shared validation and numerical helpers.

VALIDATION
----------
``check_array`` and ``check_X_y`` normalise input once, at the top of ``fit``,
so the algorithms below can assume a float64 2-D array and nothing else. Failing
loudly at the boundary beats a shape error twenty frames deep, or -- worse --
silently broadcasting into a wrong answer.

``force_all_finite="allow-nan"`` is how the tree estimators opt in to missing
values, which they route rather than reject. Infinities are still refused: a NaN
can be handled, an infinity poisons every arithmetic operation downstream.

A meta-estimator does not know what its inner estimator accepts: a table, a CSR
matrix or a list of documents. It takes ``X`` through ``_as_rows``, selects rows
from it and leaves the check of the values to the inner estimator.

RANDOM STATE
------------
``check_random_state`` accepts ``None``, an int, or an existing
``RandomState``, and always returns a generator. Passing a generator (rather
than a seed) through nested calls is what keeps a forest's trees from all being
identical while the whole fit stays reproducible.

NUMERICAL HELPERS
-----------------
``softmax`` and ``sigmoid`` here are the stable versions, and worth reading
alongside their autograd counterparts. ``sigmoid`` in particular branches on the
sign of its input: ``1/(1+exp(-x))`` overflows for very negative x, while the
algebraically identical ``exp(x)/(1+exp(x))`` does not -- and vice versa for
large positive x. Picking the safe form per element is the whole trick.
"""
import datetime
import inspect
import numbers

import numpy as np
import scipy.sparse as sp

from ._index32 import narrow_indices as _narrow_indices


def check_random_state(seed):
    """Turn seed into a ``np.random.RandomState`` instance."""
    if seed is None or seed is np.random:
        return np.random.mtrand._rand
    if isinstance(seed, numbers.Integral):
        return np.random.RandomState(int(seed))
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(f"{seed!r} cannot be used to seed a RandomState instance")


def _check_count(value, name, minimum=1):
    """Raise ValueError unless ``value`` is a whole number of at least ``minimum``."""
    # a 0-d array is read as its scalar; NaN and infinity fail ``number % 1 == 0``
    number = np.asarray(value).item() if np.ndim(value) == 0 else value
    if not (isinstance(number, numbers.Real) and number % 1 == 0 and number >= minimum):
        raise ValueError(f"{name} must be a whole number of at least {minimum}, got {value!r}")


def check_array(X, dtype=np.float64, accept_sparse=False, ensure_2d=True,
                allow_nd=False, copy=False, force_all_finite=True):
    """Input validation on an array-like.

    ``accept_sparse`` sets what happens to a ``scipy.sparse`` matrix: False
    refuses it, True gives it back as CSR, and ``"dense"`` gives a dense array
    for a solver that needs dense columns. A CSR result gets the same dtype
    and finite-value checks as a dense array. With ``ensure_2d`` a 1-D sparse
    array is refused: it is what ``X[i]`` gives for one row.
    """
    if sp.issparse(X):
        if ensure_2d:
            _refuse_sparse_row(X)
        if not accept_sparse:
            raise TypeError(
                "Sparse input is not supported by this estimator; "
                "convert with .toarray()"
            )
        if accept_sparse == "dense":
            X = X.toarray()
    if sp.issparse(X):
        if X.ndim == 2:     # tocsr refuses a 1-D array before scipy 1.14
            X = X.tocsr().astype(dtype, copy=copy) if dtype is not None else X.tocsr()
    else:
        X = np.array(X, dtype=dtype) if copy else np.asarray(X, dtype=dtype)
    if ensure_2d:
        if X.ndim == 1:
            raise ValueError(
                f"Expected 2D array, got 1D array instead: {X!r}. "
                "Reshape your data with .reshape(-1, 1) or .reshape(1, -1)."
            )
        if X.ndim != 2 and not allow_nd:
            raise ValueError(f"Expected 2D array, got {X.ndim}D array")
    if X.dtype.kind == "f" and force_all_finite:
        data = X.data if sp.issparse(X) else X
        bad = ~np.isfinite(data) if force_all_finite is True \
            else np.isinf(data)          # "allow-nan": only infinities fail
        if bad.any():
            what = "NaN or infinity" if force_all_finite is True else "infinity"
            raise ValueError(f"Input contains {what}")
    return X


def check_X_y(X, y, dtype=np.float64, accept_sparse=False, y_numeric=False,
              force_all_finite=True, multi_output=False):
    """Validate ``X`` and ``y``.

    ``y`` is 1-D, and a single column becomes 1-D. With ``multi_output`` a
    ``y`` of two or more columns stays 2-D.
    """
    X = check_array(X, dtype=dtype, accept_sparse=accept_sparse,
                    force_all_finite=force_all_finite)
    given, y = y, np.asarray(y)
    if not (multi_output and y.ndim == 2 and y.shape[1] > 1):
        y = column_or_1d(y)
        if not y_numeric:
            check_labels(given, array=y)
    n = X.shape[0]
    if y.shape[0] != n:
        raise ValueError(
            f"Found input variables with inconsistent numbers of samples: "
            f"[{n}, {y.shape[0]}]"
        )
    if y_numeric:
        y = y.astype(np.float64)
    return X, y


def _as_rows_y(X, y, y_numeric=False):
    """``_as_rows(X)`` and a 1-D ``y`` with one value for each row."""
    X, given, y = _as_rows(X), y, column_or_1d(y)
    if not y_numeric:
        check_labels(given, array=y)
    if y.shape[0] != X.shape[0]:
        raise ValueError(
            f"Found input variables with inconsistent numbers of samples: "
            f"[{X.shape[0]}, {y.shape[0]}]"
        )
    return X, y.astype(np.float64) if y_numeric else y


def _refuse_sparse_row(X):
    if X.ndim == 1:
        raise ValueError("Expected 2D array, got a 1D sparse array. For one "
                         "row use X[[i]], not X[i]; for one column X[:, [j]].")


def _as_rows(X):
    """``X`` in a form that takes a row index, with its values unchecked.

    A sparse matrix comes back as CSR and other input as an array. A list of
    strings gives an object array, because a string array has the width of the
    longest text in each row.
    """
    if sp.issparse(X):
        _refuse_sparse_row(X)
        return X.tocsr()
    is_text = isinstance(X, (list, tuple)) and len(X) > 0 and isinstance(X[0], str)
    X = np.asarray(X, dtype=object if is_text else None)
    if X.ndim == 0:
        raise ValueError(f"Expected one row for each sample, got {X.item()!r}")
    return X


def _as_weights(sample_weight, n):
    """``sample_weight`` as a float array with one value for each of the ``n`` rows."""
    w = column_or_1d(sample_weight).astype(np.float64)
    if len(w) != n:
        raise ValueError(f"sample_weight has {len(w)} values for {n} samples")
    return w


def _fit_weighted(est, X, y, sample_weight):
    """Fit ``est``, with the weights when there are any. An estimator that cannot use them raises."""
    if sample_weight is None:
        return est.fit(X, y)
    if "sample_weight" not in inspect.signature(est.fit).parameters:
        raise ValueError(f"{type(est).__name__}.fit takes no sample_weight, so the weights would have no effect")
    return est.fit(X, y, sample_weight=sample_weight)


def _index(X, rows):
    """The given rows of ``X``: a table, a sparse matrix or a list of documents."""
    return _as_rows(X)[rows]


def _hstack(blocks):
    """The blocks side by side, as a ``csr_array`` when one of them is sparse."""
    if any(sp.issparse(b) for b in blocks):
        blocks = [sp.csr_array(b) if sp.issparse(b) else b for b in blocks]
        return _narrow_indices(sp.hstack(blocks, format="csr"))
    return np.hstack(blocks)


def _kind(t):
    """The kind of a value of type ``t``. Other types share one kind."""
    if issubclass(t, str):
        return "text"
    if issubclass(t, bytes):
        return "bytes"
    if issubclass(t, (datetime.date, np.datetime64)):
        return "date"
    if issubclass(t, (numbers.Number, np.bool_)):
        return "number"
    return "object"


def check_labels(y, unlabeled=None, array=None):
    """``y`` as an array; refuse a missing value and a mix of kinds.

    The kinds are text, bytes, numbers and dates. Give ``y`` as the caller got it:
    numpy turns a number or a NaN beside text into text. A value equal to
    ``unlabeled`` is not a label, so it can stand beside labels of any kind.
    In an object array with several columns, each column is a target of its own kind.
    ``array`` is ``np.asarray(y)``, if the caller has it.
    """
    a = np.asarray(y) if array is None else array
    kind = a.dtype.kind
    if kind in "fc" and np.isnan(a).any():
        raise ValueError("y holds a missing value: NaN")
    if kind in "mM" and np.isnat(a).any():
        raise ValueError("y holds a missing value: NaT")
    # an array of text or bytes holds one kind; a list that gave one may not
    if not (kind == "O" or kind in "US" and not isinstance(y, np.ndarray)):
        return a
    if kind == "O" and a.ndim == 2 and a.shape[1] > 1:
        for column in a.T:
            check_labels(column, unlabeled)
        return a
    if kind in "US" and isinstance(y, (list, tuple)):
        # the common case, without a second array: a list of text or of bytes
        if {_kind(t) for t in set(map(type, y))} in ({"text"}, {"bytes"}):
            return a
    values = np.asarray(y, dtype=object)
    labels = values.ravel().tolist()
    if unlabeled is not None:
        kept = [v for v in labels if _kind(type(v)) != "number" or v != unlabeled]
        if len(kept) < len(labels):
            labels, a = kept, values      # keep the mark a number beside text
    types = set(map(type, labels))
    kinds = {_kind(t) for t in types if t is not type(None)}
    missing = "None" if type(None) in types else None
    # only a number or a date can differ from itself
    if missing is None and kinds & {"number", "date"}:
        missing = next(("NaN" if _kind(type(v)) == "number" else "NaT"
                        for v in labels if v != v), None)
    if missing is not None:
        rest = sorted({_kind(type(v)) for v in labels if v is not None and v == v})
        beside = f" beside {' and '.join(rest)} values" if rest else ""
        raise ValueError(f"y holds a missing value: {missing}{beside}")
    if len(kinds) > 1:
        raise ValueError(f"y mixes {' and '.join(sorted(kinds))} values")
    return a


def column_or_1d(y):
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"y should be a 1d array, got shape {y.shape}")
    return y


def check_two_classes(estimator, classes):
    """Refuse a target that gives a classifier no boundary to find."""
    if len(classes) < 2:
        raise ValueError(
            f"{type(estimator).__name__} needs at least two classes in y, "
            f"got {len(classes)}"
        )


def _reads_decision(estimator, decision_first):
    """True if a wrapper scores with ``decision_function``, not ``predict_proba``.

    A saved wrapper without ``_decision_first`` was fitted on the probabilities
    of a search, if the search has them.
    """
    return hasattr(estimator, "decision_function") and (decision_first or not (
        getattr(estimator, "_proba_first", False) and hasattr(estimator, "predict_proba")))


def _decision(estimator, X):
    """``decision_function``, as one score for each row when there are two classes."""
    d = estimator.decision_function(X)
    return d[:, 1] - d[:, 0] if d.ndim == 2 and d.shape[1] == 2 else d


def _positive_proba(estimator, X, positive=1):
    """The probability of the label ``positive`` for a classifier of two classes.

    A classifier that saw one class gives one column, not two.
    """
    proba = estimator.predict_proba(X)
    if proba.shape[1] == 1:
        return (estimator.predict(X) == positive).astype(float)
    return proba[:, 1]


def _proba_for(estimator, X, classes):
    """``predict_proba`` with one column for each label in ``classes``.

    ``classes`` is sorted. A model that saw some of them only gives a zero
    column for each other label. A model that saw one gives one column, or two
    for some kinds, and its prediction says which column is 1. Of a model
    without ``classes_``, only the number of columns is known.
    """
    proba = estimator.predict_proba(X)
    seen = getattr(estimator, "classes_", classes)
    if len(seen) == 1 or (proba.shape[1] != len(classes) and 1 in (proba.shape[1], len(classes))):
        return (estimator.predict(X)[:, None] == classes).astype(float)
    if len(seen) < len(classes):
        full = np.zeros((len(proba), len(classes)))
        full[:, np.searchsorted(classes, seen)] = proba
        return full
    return proba


def num_samples(X):
    """Number of rows of ``X``. ``len`` refuses a sparse matrix."""
    return X.shape[0] if hasattr(X, "shape") else len(X)


def check_consistent_length(*arrays):
    lengths = {len(a) for a in arrays if a is not None}
    if len(lengths) > 1:
        raise ValueError(
            f"Found input variables with inconsistent numbers of samples: "
            f"{sorted(lengths)}"
        )


def _binary_classes(y):
    """The two labels of ``y``, sorted. 0 and 1 when ``y`` holds no other value."""
    found = np.unique(y)
    if len(found) == 2:
        return found
    if np.isin(found, [0, 1]).all():
        return np.array([0, 1])
    raise ValueError(f"y must hold two classes, or only 0 and 1; got {len(found)} values")


def unique_labels(*ys):
    return np.unique(np.concatenate([np.asarray(y).ravel() for y in ys]))


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def sigmoid(x):
    x = np.asarray(x)
    dtype = x.dtype if x.dtype == np.float32 else np.float64
    out = np.empty_like(x, dtype=dtype)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


__all__ = [
    "check_random_state", "check_array", "check_X_y", "column_or_1d",
    "check_labels", "check_consistent_length", "num_samples", "unique_labels", "softmax", "sigmoid",
]
