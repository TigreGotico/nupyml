"""A conformance suite for estimators: does this class honour the API contract?"""
import inspect
import warnings

import numpy as np
from scipy import sparse

from ..base import clone, get_tags


# For a series with a ``forecast`` method the checks call ``forecast(HORIZON)``.
FORECAST_INPUTS = ("series", "multiseries", "demand")
HORIZON = 5

_TOPICS = (
    ("cat", "dog", "bird", "fish", "horse", "mouse", "sheep", "goat", "farm", "barn"),
    ("bank", "money", "price", "market", "stock", "trade", "loan", "coin", "cash", "fund"),
)
_COMMON = ("the", "a", "and", "with", "near", "small", "big", "old", "new", "red")


def _documents(n_documents=40, length=8):
    """Word lists of two topics with shared filler words, and the topic of each."""
    rng = np.random.RandomState(0)
    topics = np.arange(n_documents) % 2
    documents = [[str(w) for w in rng.choice(_TOPICS[t] + _COMMON, size=length)]
                 for t in topics]
    return documents, topics


def _id_lists(n_lists=40, length=5):
    """Lists of item ids: ids 0 to 3 for topic 0, ids 4 to 7 for topic 1."""
    rng = np.random.RandomState(0)
    topics = np.arange(n_lists) % 2
    return [[int(i) for i in rng.randint(4 * t, 4 * t + 4, size=length)] for t in topics], topics


def _graph(n_nodes=30):
    """A ring with chords to the third neighbour, and three more chords at node 0
    so that the degrees differ: connected, and each edge joins an even node to an
    odd node. The node types are ``"a"`` and ``"b"``."""
    A = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for step in (1, 3):
            j = (i + step) % n_nodes
            A[i, j] = A[j, i] = 1.0
    for j in (5, 9, 13):
        A[0, j] = A[j, 0] = 1.0
    types = np.array(["a", "b"] * (n_nodes // 2))
    return A, types


def _sentences(n_sentences=30, n_slots=3, n_ids=40):
    """Tagger sentences: slot 0 is a word id, the other slots are ids or ``-1``.
    The label of a token is its word id modulo 3."""
    rng = np.random.RandomState(0)
    X, y = [], []
    for _ in range(n_sentences):
        n_tokens = rng.randint(3, 8)
        words = rng.randint(0, n_ids, size=n_tokens)
        slots = rng.randint(-1, n_ids, size=(n_tokens, n_slots - 1))
        X.append(np.column_stack([words, slots]).astype(np.int64))
        y.append(words % 3)
    return X, y


def _series(n_times=120):
    """A positive series with a trend and a period of 12."""
    rng = np.random.RandomState(0)
    t = np.arange(n_times)
    return 10.0 + 0.05 * t + 2.0 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.3, n_times)


def _panel(n_series=30, n_times=32):
    """Rows of two classes: a slow sine and a fast sine, each with noise."""
    rng = np.random.RandomState(0)
    y = np.arange(n_series) % 2
    t = np.linspace(0, 1, n_times)
    X = np.sin(2 * np.pi * np.where(y[:, None] == 0, 2, 5) * t) \
        + rng.normal(0, 0.2, (n_series, n_times))
    return X, y


def _bags(n_bags=40):
    """Bags of 2 to 6 rows; a positive bag holds one row that is moved."""
    rng = np.random.RandomState(0)
    y = np.arange(n_bags) % 2
    X = [rng.normal(size=(rng.randint(2, 7), 4)) for _ in range(n_bags)]
    for bag, label in zip(X, y):
        bag[0] += 3.0 * label
    return X, y


def _images(n_images=20, size=16):
    """Noise images of two classes; class 1 also holds a bright upright bar."""
    rng = np.random.RandomState(0)
    y = np.arange(n_images) % 2
    X = rng.normal(0, 0.1, (n_images, size, size))
    X[y == 1, :, 6:10] += 1.0
    return X, y


def _detections(n_frames=12):
    """Detections ``(x1, y1, x2, y2)`` of two boxes that move to the right."""
    size = np.array([0.0, 0.0, 20.0, 40.0])
    return [np.array([[5.0 * t, 0.0, 5.0 * t, 0.0], [3.0 * t, 100.0, 3.0 * t, 100.0]]) + size
            for t in range(n_frames)]


def _table(estimator):
    from ..datasets import make_blobs, make_regression
    tags = get_tags(estimator)
    kind = getattr(estimator, "_estimator_type", None)
    if kind == "regressor":
        X, y = make_regression(n_samples=80, n_features=4, noise=1.0,
                               random_state=0)
        y = y / np.abs(y).max()
        if tags["requires_positive_y"]:
            y = np.abs(y) + 0.5
        return (np.abs(X) if tags["requires_positive_X"] else X), y
    n_centers = 2 if tags["binary_only"] else 3
    X, y = make_blobs(n_samples=90, n_features=4, centers=n_centers,
                      cluster_std=1.0, random_state=0)
    if tags["requires_positive_X"]:
        X = np.abs(X)
    return X, y


def _make_data(estimator):
    """Return ``(X, y)`` of the kind that the tag ``input`` names.

    ``y`` holds a target for each sample of ``X``; the graph kind gives the
    node types, and a series kind gives ``None``.
    """
    kind = get_tags(estimator)["input"]
    if kind == "table":
        return _table(estimator)
    if kind in ("text", "tokens"):
        documents, topics = _documents()
        if kind == "text":
            documents = [" ".join(d) for d in documents]
        return documents, topics
    if kind == "fields":
        documents, topics = _documents()
        return [{"title": d[:2], "body": d[2:]} for d in documents], topics
    if kind == "pairs":
        words = ["ship", "shop", "fish", "dish", "cash", "hat", "that", "thin"] * 2
        return [(w, w.replace("sh", "S").replace("th", "T")) for w in words], None
    if kind == "records":
        X, y = _table(estimator)
        return [{"group": "abc"[i % 3], "x": a, "y": b} for i, (a, b) in enumerate(X[:, :2].tolist())], y
    if kind == "ids":
        return _id_lists()
    if kind in ("graph", "edges"):
        A, types = _graph()
        if kind == "edges":
            return np.argwhere(np.triu(A) > 0), None
        return A, types
    if kind == "sequence":
        return _sentences()
    if kind == "frames":
        X, labels = _sentences()
        return X, [(int(s[0, 0] % 2), y) for s, y in zip(X, labels)]
    if kind == "series":
        return _series(), None
    if kind == "unit_series":
        return np.random.RandomState(0).beta(2, 5, 120), None
    if kind == "demand":
        series = _series()
        series[np.arange(len(series)) % 3 != 0] = 0.0
        return series, None
    if kind == "multiseries":
        base = _series()
        rng = np.random.RandomState(1)
        return np.column_stack([base, 0.5 * base + rng.normal(0, 0.3, len(base)),
                                np.roll(base, 3)]), None
    if kind == "panel":
        return _panel()
    rng = np.random.RandomState(0)
    if kind == "triples":
        return rng.randint([20, 3, 20], size=(60, 3)), None
    if kind == "scores":
        scores = rng.rand(90)
        return scores, (rng.rand(90) < scores).astype(int)
    if kind == "probabilities":
        probabilities = rng.dirichlet([1, 1, 1], 90)
        return probabilities, np.array([rng.choice(3, p=p) for p in probabilities])
    if kind == "images":
        return _images()
    if kind == "bags":
        return _bags()
    if kind == "detections":
        return _detections(), None
    raise ValueError(f"unknown input kind {kind!r}")


def _fit(estimator, X, y):
    """``fit`` gets ``y`` by name when it has a parameter ``y`` after the first.
    It gets it by position when the second parameter has no default (a target
    under another name, such as ``labels``)."""
    if y is None:
        return estimator.fit(X)
    params = list(inspect.signature(estimator.fit).parameters.values())[1:]
    if any(p.name == "y" and p.kind is not p.POSITIONAL_ONLY for p in params):
        return estimator.fit(X, y=y)
    if params and params[0].default is inspect.Parameter.empty \
            and params[0].kind in (params[0].POSITIONAL_ONLY, params[0].POSITIONAL_OR_KEYWORD):
        return estimator.fit(X, y)
    return estimator.fit(X)


def _forecasts(estimator):
    return get_tags(estimator)["input"] in FORECAST_INPUTS and hasattr(estimator, "forecast")


def _predicts(estimator):
    return _forecasts(estimator) or hasattr(estimator, "predict")


def _predict(estimator, X):
    """``forecast(HORIZON)`` for a forecaster, else ``predict(X)``. The labels
    of the sentences of a tagger come back as one flat array."""
    if _forecasts(estimator):
        return estimator.forecast(HORIZON)
    pred = estimator.predict(X)
    if get_tags(estimator)["input"] == "sequence":
        return np.concatenate([np.asarray(p) for p in pred])
    if get_tags(estimator)["input"] == "frames":
        return np.concatenate([np.r_[intent, labels] for intent, labels in pred])
    return pred


def _n_outputs(estimator, X):
    """The number of rows that ``_predict`` must return."""
    if _forecasts(estimator):
        return HORIZON
    if get_tags(estimator)["input"] == "sequence":
        return sum(len(s) for s in X)
    if get_tags(estimator)["input"] == "frames":
        return sum(1 + len(s) for s in X)
    return len(X)


# ---------------------------------------------------------------------------
# individual checks
# ---------------------------------------------------------------------------

def check_get_params_returns_init_args(name, estimator):
    """get_params must expose exactly the constructor arguments."""
    init_params = set(type(estimator)._get_param_names())
    got = set(estimator.get_params(deep=False))
    if init_params != got:
        raise AssertionError(
            f"{name}: get_params returned {sorted(got)}, expected "
            f"{sorted(init_params)}")


def _equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    # nan != nan, but a nan default stored as nan is unchanged
    if isinstance(a, float) and isinstance(b, float) \
            and np.isnan(a) and np.isnan(b):
        return True
    try:
        return bool(a == b)
    except Exception:
        return a is b


def check_init_does_not_modify_params(name, estimator):
    """__init__ must store parameters unchanged: no validation, no coercion.

    Compares against the signature defaults rather than get_params, since
    get_params reads back the very attribute a buggy __init__ mutated.
    """
    cls = type(estimator)
    defaults = {
        p.name: p.default
        for p in inspect.signature(cls.__init__).parameters.values()
        if p.name != "self" and p.default is not inspect.Parameter.empty
    }
    required = {key: value for key, value in estimator.get_params(deep=False).items()
                if key not in defaults}
    fresh = cls(**required)
    for key, value in required.items():
        if getattr(fresh, key, "<missing>") is not value:
            raise AssertionError(
                f"{name}: __init__ did not store the required argument "
                f"{key!r} unchanged")
    for key, default in defaults.items():
        stored = getattr(fresh, key, "<missing>")
        if not _equal(stored, default):
            raise AssertionError(
                f"{name}: __init__ changed parameter {key!r} from its default "
                f"{default!r} to {stored!r}; validation belongs in fit")
    # an array argument also goes in as a nested list: __init__ must not
    # convert it, and np.asarray of an array is the array itself
    as_lists = {key: value.tolist() for key, value in required.items()
                if isinstance(value, np.ndarray)}
    if as_lists:
        try:
            fresh = cls(**{**required, **as_lists})
        except Exception as exc:
            raise AssertionError(
                f"{name}: __init__ raised {type(exc).__name__} for the nested "
                f"list of {sorted(as_lists)}; validation belongs in fit") from exc
        for key, value in as_lists.items():
            if getattr(fresh, key, "<missing>") is not value:
                raise AssertionError(
                    f"{name}: __init__ did not store the nested list of the "
                    f"required argument {key!r} unchanged")
    # and explicitly-passed values must survive untouched too; set_params
    # accepts each of them, so __init__ must accept them as well
    for key, default in defaults.items():
        probe = _probe_value(default)
        if probe is None:
            continue
        try:
            est = cls(**required, **{key: probe})
        except Exception as exc:
            raise AssertionError(
                f"{name}: __init__ raised {type(exc).__name__} for {key}={probe!r}, "
                f"which set_params accepts; validation belongs in fit") from exc
        if not _equal(getattr(est, key, "<missing>"), probe):
            raise AssertionError(
                f"{name}: __init__ did not store {key}={probe!r} unchanged")


def _probe_value(default):
    """A distinct-but-plausible value of the same type as ``default``."""
    if isinstance(default, bool) or default is None:
        return None
    if isinstance(default, int):
        return default + 3
    if isinstance(default, float):
        return default + 0.5 if default else 0.5
    return None


def check_set_params_roundtrip(name, estimator):
    params = estimator.get_params(deep=False)
    est = clone(estimator).set_params(**params)
    for key, value in params.items():
        got = getattr(est, key)
        if isinstance(value, np.ndarray):
            continue
        if got is not value and got != value:
            raise AssertionError(f"{name}: set_params lost {key!r}")


def check_clone_is_independent(name, estimator):
    cloned = clone(estimator)
    if cloned is estimator:
        raise AssertionError(f"{name}: clone returned the same object")
    if type(cloned) is not type(estimator):
        raise AssertionError(f"{name}: clone changed the type")
    if any(k.endswith("_") and not k.startswith("__") for k in vars(cloned)):
        raise AssertionError(f"{name}: clone carried over fitted attributes")


def check_fit_returns_self(name, estimator):
    X, y = _make_data(estimator)
    est = clone(estimator)
    out = _fit(est, X, y)
    if out is not est:
        raise AssertionError(f"{name}: fit must return self")


def check_fitted_attributes_have_trailing_underscore(name, estimator):
    X, y = _make_data(estimator)
    before = set(vars(clone(estimator)))
    est = clone(estimator)
    _fit(est, X, y)
    new = set(vars(est)) - before
    public_new = {k for k in new if not k.startswith("_")}
    if public_new and not any(k.endswith("_") for k in public_new):
        raise AssertionError(
            f"{name}: fit set public attributes without a trailing "
            f"underscore: {sorted(public_new)}")


def check_predict_before_fit_raises(name, estimator):
    if not _predicts(estimator):
        return
    X, _ = _make_data(estimator)
    est = clone(estimator)
    try:
        _predict(est, X)
    except (RuntimeError, AttributeError, ValueError):
        return
    raise AssertionError(f"{name}: predict before fit must raise")


def check_predict_shape_and_dtype(name, estimator):
    if not _predicts(estimator):
        return
    X, y = _make_data(estimator)
    est = clone(estimator)
    _fit(est, X, y)
    pred = _predict(est, X)
    n_rows = _n_outputs(est, X)
    if len(pred) != n_rows:
        raise AssertionError(
            f"{name}: predict returned {len(pred)} rows, expected {n_rows}")
    if getattr(est, "_estimator_type", None) == "classifier":
        unseen = set(np.unique(pred)) - set(np.unique(est.classes_))
        if unseen:
            raise AssertionError(f"{name}: predict emitted unknown labels {unseen}")


def check_predict_proba_is_a_distribution(name, estimator):
    if not hasattr(estimator, "predict_proba"):
        return
    X, y = _make_data(estimator)
    est = clone(estimator)
    _fit(est, X, y)
    try:
        proba = est.predict_proba(X)
    except AttributeError:
        return          # legitimately gated (e.g. SVC(probability=False))
    proba = np.asarray(proba)
    if proba.ndim != 2:
        return          # multi-output estimators return a list
    if not np.allclose(proba.sum(axis=1), 1):
        raise AssertionError(f"{name}: predict_proba rows must sum to 1")
    if (proba < -1e-9).any() or (proba > 1 + 1e-9).any():
        raise AssertionError(f"{name}: predict_proba outside [0, 1]")


def check_fit_is_deterministic(name, estimator):
    if get_tags(estimator)["non_deterministic"] \
            or "random_state" not in type(estimator)._get_param_names():
        return
    X, y = _make_data(estimator)
    a = clone(estimator).set_params(random_state=0)
    b = clone(estimator).set_params(random_state=0)
    _fit(a, X, y)
    _fit(b, X, y)
    if _predicts(a):
        if not np.array_equal(np.asarray(_predict(a, X)), np.asarray(_predict(b, X))):
            raise AssertionError(
                f"{name}: same random_state produced different predictions")


def check_refit_overwrites(name, estimator):
    """A second fit must not blend with the first.

    Only meaningful once randomness is pinned: with random_state=None a refit
    is legitimately allowed to land somewhere else.
    """
    if get_tags(estimator)["non_deterministic"]:
        return
    base = clone(estimator)
    if "random_state" in type(estimator)._get_param_names():
        base.set_params(random_state=0)
    if getattr(base, "warm_start", False):
        return
    X, y = _make_data(base)
    est = clone(base)
    _fit(est, X, y)
    _fit(est, X, y)
    fresh = clone(base)
    _fit(fresh, X, y)
    if _predicts(est):
        if not np.array_equal(np.asarray(_predict(est, X)),
                              np.asarray(_predict(fresh, X))):
            raise AssertionError(
                f"{name}: refitting did not reset the model state")


def check_transform_shape(name, estimator):
    if not hasattr(estimator, "transform"):
        return
    X, y = _make_data(estimator)
    est = clone(estimator)
    _fit(est, X, y)
    Xt = est.transform(X)
    n_rows = Xt.shape[0] if sparse.issparse(Xt) else len(Xt)
    if n_rows != len(X):
        raise AssertionError(f"{name}: transform changed the number of rows")


def check_repr_does_not_raise(name, estimator):
    text = repr(estimator)
    if type(estimator).__name__ not in text:
        raise AssertionError(f"{name}: repr should name the class")


_CHECKS = [
    check_get_params_returns_init_args,
    check_init_does_not_modify_params,
    check_set_params_roundtrip,
    check_clone_is_independent,
    check_repr_does_not_raise,
    check_fit_returns_self,
    check_fitted_attributes_have_trailing_underscore,
    check_predict_before_fit_raises,
    check_predict_shape_and_dtype,
    check_predict_proba_is_a_distribution,
    check_transform_shape,
    check_fit_is_deterministic,
    check_refit_overwrites,
]


def check_estimator(estimator, generate_only=False):
    """Run every conformance check against ``estimator``.

    Returns the list of check names that ran; raises AssertionError on the
    first violation. With ``generate_only=True`` yields (estimator, check)
    pairs instead of running them.
    """
    name = type(estimator).__name__
    if generate_only:
        return [(estimator, check) for check in _CHECKS]
    passed = []
    for check in _CHECKS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check(name, estimator)
        passed.append(check.__name__)
    return passed


__all__ = ["check_estimator"]
