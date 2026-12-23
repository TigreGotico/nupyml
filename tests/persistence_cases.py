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


def same(a, b, rel=0.0):
    """True when two results are equal, ``nan`` equal to ``nan``; floats may differ by ``rel`` of the largest value."""
    if sparse.issparse(a) or sparse.issparse(b):
        return sparse.issparse(a) and sparse.issparse(b) and a.format == b.format \
            and same(a.toarray(), b.toarray(), rel)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.kind in "fc":
            if np.array_equal(a, b, equal_nan=True):
                return True
            scale = max(1.0, float(np.max(np.abs(a[np.isfinite(a)]), initial=0.0)))
            return rel > 0 and bool(np.allclose(a, b, rtol=rel, atol=rel * scale, equal_nan=True))
        return bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rel) for k in a)
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


def failure(step, exc):
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return {"step": step, "error": f"{type(exc).__name__}: {text[:120]}"}


ROUND_TRIP_REL = 1e-12


def round_trip(name, cls):
    """Return None when the estimator survives a round trip, else ``{"step", "error"}``."""
    estimator = cls(**ARGUMENTS.get(name, {}))
    X, y = _make_data(estimator)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit(estimator, X, y)
        with tempfile.TemporaryDirectory() as folder:
            path, again = os.path.join(folder, "model.npz"), os.path.join(folder, "again.npz")
            try:
                nupyml.save(estimator, path)
            except Exception as exc:
                return failure("save", exc)
            try:
                loaded = nupyml.load(path)
            except Exception as exc:
                return failure("load", exc)
            # with no predict, compare the whole fitted state: save the loaded copy again
            if not hasattr(estimator, "predict"):
                nupyml.save(loaded, again)
                with np.load(path) as first, np.load(again) as second:
                    if not same(dict(first), dict(second)):
                        return {"step": "compare", "error": "state differs"}
        if hasattr(estimator, "forecast") and not same(estimator.forecast(5), loaded.forecast(5),
                                                       rel=ROUND_TRIP_REL):
            return {"step": "compare", "error": "forecast differs"}
        for method in METHODS:
            if not hasattr(estimator, method):
                continue
            try:
                expected = getattr(estimator, method)(X)
            except Exception:
                continue
            try:
                got = getattr(loaded, method)(X)
                # a view comes back as a contiguous copy, and BLAS can then add in another order
                if not same(expected, got, rel=ROUND_TRIP_REL):
                    return {"step": "compare", "error": f"{method} differs"}
            except Exception as exc:
                return failure("compare", exc)
    return None
