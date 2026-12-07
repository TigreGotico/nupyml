"""The round trip of one registry estimator through ``nupyml.save`` and ``nupyml.load``."""
import os
import tempfile
import warnings

import numpy as np
from scipy import sparse

import nupyml
from nupyml.utils.estimator_checks import _fit, _make_data

from registry_cases import ARGUMENTS

METHODS = ("predict", "predict_proba", "decision_function", "transform", "score_samples")


def same(a, b):
    """True when two method results are equal bit for bit, ``nan`` equal to ``nan``."""
    if sparse.issparse(a) or sparse.issparse(b):
        return sparse.issparse(a) and sparse.issparse(b) and a.format == b.format \
            and same(a.toarray(), b.toarray())
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.kind in "fc":
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


def failure(step, exc):
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return {"step": step, "error": f"{type(exc).__name__}: {text[:120]}"}


def round_trip(name, cls):
    """Return None when the estimator survives a round trip, else ``{"step", "error"}``."""
    estimator = cls(**ARGUMENTS.get(name, {}))
    X, y = _make_data(estimator)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit(estimator, X, y)
        with tempfile.TemporaryDirectory(dir=os.path.expanduser("~/tmp")) as folder:
            path = os.path.join(folder, "model.npz")
            try:
                nupyml.save(estimator, path)
            except Exception as exc:
                return failure("save", exc)
            try:
                loaded = nupyml.load(path)
            except Exception as exc:
                return failure("load", exc)
        for method in METHODS:
            if not hasattr(estimator, method):
                continue
            try:
                expected = getattr(estimator, method)(X)
            except Exception:
                continue
            try:
                got = getattr(loaded, method)(X)
                if not same(expected, got):
                    return {"step": "compare", "error": f"{method} differs"}
            except Exception as exc:
                return failure("compare", exc)
    return None
