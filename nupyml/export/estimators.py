"""The graph of a fitted estimator.

Contract with the consumer:

* input ``X``: float ``[n_samples, n_features]``; the batch axis is dynamic and
  ``n_features`` is the width that the estimator was fitted on (``"n_features"``,
  dynamic, for a ``Normalizer``, which keeps no fitted values);
* a regressor gives ``predictions``, as ``predict`` does;
* a classifier gives ``labels`` (int64, the values of ``classes_``, which must be
  integers) and, when the class has ``predict_proba``, ``probabilities``;
* a transformer gives ``transformed``;
* ``KMeans`` gives ``labels`` (int64) and ``distances``, as ``transform`` does;
* a ``Pipeline`` gives the outputs of its last step.

Each graph repeats the Python ``predict``, ``predict_proba`` and ``transform``
of the class, so that a tie goes to the same label.
"""
import numpy as np

from ..base import is_fitted
from ..cluster import KMeans
from ..decomposition import PCA, TruncatedSVD
from ..linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor,
    Lars, Lasso, LassoCV, LassoLars, LinearRegression, LinearSVR, LogisticRegression,
    LogisticRegressionCV, MultiTaskElasticNet, MultiTaskLasso, OrthogonalMatchingPursuit,
    Perceptron, PoissonRegressor, QuantileRegressor, Ridge, RidgeClassifier, RidgeCV,
    SGDClassifier, SGDRegressor, TheilSenRegressor, TweedieRegressor)
from ..naive_bayes import GaussianNB
from ..pipeline import Pipeline
from ..preprocessing import MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler, StandardScaler
from .graph import GraphBuilder

FLOAT = np.dtype(np.float64)  # stands for the float type of the file
INT64 = np.dtype(np.int64)
TO_INT64 = 7  # TensorProto.INT64
DYNAMIC_WIDTH = "n_features"


def _param(b, value):
    """A float constant of the graph; the fitted values must be finite."""
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("the fitted values of the estimator are not finite")
    return b.const(value, np.float64)


def _rows(b, x):
    """``x`` with an axis for the rows of a fitted table: ``[n_samples, 1, n_features]``."""
    return b.add("Unsqueeze", x, b.const([1]))


def _sum_over(b, x, axis, keepdims=0):
    return b.add("ReduceSum", x, b.const([axis]), keepdims=keepdims)


def _linear(b, x, coef, intercept):
    """``x @ coef.T + intercept``; ``coef`` is ``[n_features]`` or ``[n_out, n_features]``."""
    coef = np.asarray(coef)
    weights = coef if coef.ndim == 1 else coef.T
    return b.add("Add", b.add("MatMul", x, _param(b, weights)), _param(b, intercept))


def _labels(b, estimator, index):
    classes = np.asarray(estimator.classes_)
    if classes.dtype.kind not in "iu":
        raise ValueError("the classes are not integers; fit on integer labels to export")
    return b.add("Gather", b.const(classes), index, axis=0)


def _arg_max(b, scores):
    return b.add("ArgMax", scores, axis=1, keepdims=0)


# ----------------------------------------------------------------------------
# linear models
# ----------------------------------------------------------------------------

def _regressor(b, estimator, x):
    coef = np.asarray(estimator.coef_)
    scores = _linear(b, x, coef, estimator.intercept_)
    return {"predictions": (scores, FLOAT, coef.shape[:-1])}


def _glm(b, estimator, x):
    eta = _linear(b, x, estimator.coef_, estimator.intercept_)
    predictions = eta if estimator._resolve_link() == "identity" else b.add("Exp", eta)
    return {"predictions": (predictions, FLOAT, ())}


def _scores(b, estimator, x):
    """Decision scores: ``[n_samples]`` for two classes, else ``[n_samples, n_classes]``."""
    coef, intercept = np.asarray(estimator.coef_), np.asarray(estimator.intercept_)
    if coef.ndim == 2 and len(coef) == 1:
        coef, intercept = coef[0], intercept[0]
    return _linear(b, x, coef, intercept), coef.ndim


def _hard_labels(b, estimator, x):
    """Labels of a classifier that takes the sign of the score, or the best score."""
    scores, ndim = _scores(b, estimator, x)
    if ndim == 1:
        index = b.add("Cast", b.add("Greater", scores, b.const(0.0, np.float64)), to=TO_INT64)
    else:
        index = _arg_max(b, scores)
    return {"labels": (_labels(b, estimator, index), INT64, ())}


def _centred_hard_labels(b, estimator, x):
    return _hard_labels(b, estimator, b.add("Sub", x, _param(b, estimator._mean)))


def _logistic(b, estimator, x):
    scores, ndim = _scores(b, estimator, x)
    if ndim == 1:
        p = b.add("Sigmoid", scores)
        columns = [b.add("Unsqueeze", b.add("Sub", b.const(1.0, np.float64), p), b.const([1])),
                   b.add("Unsqueeze", p, b.const([1]))]
        probabilities = b.add("Concat", *columns, axis=1)
    else:
        probabilities = b.add("Softmax", scores, axis=1)
    labels = _labels(b, estimator, _arg_max(b, probabilities))
    n_classes = 2 if ndim == 1 else len(estimator.coef_)
    return {"labels": (labels, INT64, ()),
            "probabilities": (probabilities, FLOAT, (n_classes,))}


# ----------------------------------------------------------------------------
# preprocessing
# ----------------------------------------------------------------------------

def _transformed(tensor, width):
    return {"transformed": (tensor, FLOAT, (width,))}


def _centre_and_scale(centre):
    def run(b, estimator, x):
        centred = b.add("Sub", x, _param(b, getattr(estimator, centre)))
        return _transformed(b.add("Div", centred, _param(b, estimator.scale_)),
                            len(estimator.scale_))
    return run


def _min_max(b, estimator, x):
    scaled = b.add("Mul", x, _param(b, estimator.scale_))
    return _transformed(b.add("Add", scaled, _param(b, estimator.min_)), len(estimator.scale_))


def _max_abs(b, estimator, x):
    return _transformed(b.add("Div", x, _param(b, estimator.scale_)), len(estimator.scale_))


def _normalizer(b, estimator, x):
    if estimator.norm == "l2":
        norms = b.add("Sqrt", _sum_over(b, b.add("Mul", x, x), 1, keepdims=1))
    elif estimator.norm == "l1":
        norms = _sum_over(b, b.add("Abs", x), 1, keepdims=1)
    elif estimator.norm == "max":
        norms = b.add("ReduceMax", b.add("Abs", x), axes=[1], keepdims=1)
    else:
        raise ValueError(f"Unknown norm: {estimator.norm!r}")
    is_zero = b.add("Equal", norms, b.const(0.0, np.float64))
    norms = b.add("Where", is_zero, b.const(1.0, np.float64), norms)
    return _transformed(b.add("Div", x, norms), DYNAMIC_WIDTH)


# ----------------------------------------------------------------------------
# decomposition, naive Bayes, clustering
# ----------------------------------------------------------------------------

def _pca(b, estimator, x):
    transformed = b.add("MatMul", b.add("Sub", x, _param(b, estimator.mean_)),
                        _param(b, estimator.components_.T))
    if estimator.whiten:
        if not (estimator.explained_variance_ > 0).all():
            raise ValueError("cannot whiten a component with no variance")
        transformed = b.add("Div", transformed, _param(b, np.sqrt(estimator.explained_variance_)))
    return _transformed(transformed, len(estimator.components_))


def _truncated_svd(b, estimator, x):
    transformed = b.add("MatMul", x, _param(b, estimator.components_.T))
    return _transformed(transformed, len(estimator.components_))


def _gaussian_nb(b, estimator, x):
    """The joint log likelihood of ``_joint_log_likelihood``, with the sum over features."""
    diff = b.add("Sub", _rows(b, x), _param(b, estimator.theta_))
    squares = b.add("Div", b.add("Mul", diff, diff), _param(b, estimator.var_))
    per_feature = b.add("Add", _param(b, np.log(2 * np.pi * estimator.var_)), squares)
    total = b.add("Mul", _sum_over(b, per_feature, 2), b.const(-0.5, np.float64))
    with np.errstate(divide="ignore"):
        log_prior = np.log(estimator.class_prior_)
    jll = b.add("Add", total, _param(b, log_prior))
    peak = b.add("ReduceMax", jll, axes=[1], keepdims=1)
    exps = b.add("Exp", b.add("Sub", jll, peak))
    log_norm = b.add("Add", b.add("Log", _sum_over(b, exps, 1, keepdims=1)), peak)
    probabilities = b.add("Exp", b.add("Sub", jll, log_norm))
    labels = _labels(b, estimator, _arg_max(b, jll))
    return {"labels": (labels, INT64, ()),
            "probabilities": (probabilities, FLOAT, (len(estimator.classes_),))}


def _kmeans(b, estimator, x):
    diff = b.add("Sub", _rows(b, x), _param(b, estimator.cluster_centers_))
    distances = b.add("Sqrt", _sum_over(b, b.add("Mul", diff, diff), 2))
    labels = b.add("ArgMin", distances, axis=1, keepdims=0)
    return {"labels": (labels, INT64, ()),
            "distances": (distances, FLOAT, (len(estimator.cluster_centers_),))}


# ----------------------------------------------------------------------------
# pipeline
# ----------------------------------------------------------------------------

def _skipped(step):
    return step is None or (isinstance(step, str) and step == "passthrough")


def _pipeline(b, estimator, x):
    *front, (_, last) = estimator.steps
    width = None
    for name, step in front:
        if _skipped(step):
            continue
        outputs = _export(b, step, x)
        key = "transformed" if "transformed" in outputs else "distances"
        if key not in outputs:
            raise TypeError(f"the step {name!r} of the pipeline gives no transformed values")
        x, _, (width,) = outputs[key]
    if _skipped(last):
        return _transformed(x, _pipeline_width(estimator) if width is None else width)
    return _export(b, last, x)


def _coef_width(estimator):
    return np.shape(estimator.coef_)[-1]


def _scale_width(estimator):
    return len(estimator.scale_)


def _components_width(estimator):
    return estimator.components_.shape[1]


def _theta_width(estimator):
    return estimator.theta_.shape[1]


def _centers_width(estimator):
    return estimator.cluster_centers_.shape[1]


def _dynamic_width(estimator):
    return DYNAMIC_WIDTH


def _pipeline_width(estimator):
    for _, step in estimator.steps:
        if not _skipped(step):
            return _width(step)
    return DYNAMIC_WIDTH


_LINEAR_REGRESSORS = (
    LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, HuberRegressor,
    QuantileRegressor, TheilSenRegressor, BayesianRidge, ARDRegression, RidgeCV, LassoCV,
    ElasticNetCV, OrthogonalMatchingPursuit, Lars, LassoLars, LinearSVR, MultiTaskLasso,
    MultiTaskElasticNet)

# (classes, graph function, input width of a fitted estimator)
_FAMILIES = [
    (_LINEAR_REGRESSORS, _regressor, _coef_width),
    ((PoissonRegressor, GammaRegressor, TweedieRegressor), _glm, _coef_width),
    ((LogisticRegression, LogisticRegressionCV), _logistic, _coef_width),
    ((Perceptron, SGDClassifier), _hard_labels, _coef_width),
    ((RidgeClassifier,), _centred_hard_labels, _coef_width),
    ((StandardScaler,), _centre_and_scale("mean_"), _scale_width),
    ((RobustScaler,), _centre_and_scale("center_"), _scale_width),
    ((MinMaxScaler,), _min_max, _scale_width),
    ((MaxAbsScaler,), _max_abs, _scale_width),
    ((Normalizer,), _normalizer, _dynamic_width),
    ((PCA,), _pca, _components_width),
    ((TruncatedSVD,), _truncated_svd, _components_width),
    ((GaussianNB,), _gaussian_nb, _theta_width),
    ((KMeans,), _kmeans, _centers_width),
    ((Pipeline,), _pipeline, _pipeline_width),
]
_EXPORTERS = {cls: export for classes, export, _ in _FAMILIES for cls in classes}
_WIDTHS = {cls: width for classes, _, width in _FAMILIES for cls in classes}
_STATELESS = (Normalizer,)


def _width(estimator):
    return _WIDTHS[type(estimator)](estimator)


def _export(b, estimator, x):
    cls = type(estimator)
    if cls not in _EXPORTERS:
        raise TypeError(f"cannot export an object of class {cls.__name__} to ONNX")
    if cls not in _STATELESS and not is_fitted(estimator):
        raise ValueError("the estimator is not fitted")
    return _EXPORTERS[cls](b, estimator, x)


def estimator_graph(estimator):
    """The ``Graph`` of a fitted estimator of one of the classes in this module."""
    b = GraphBuilder()
    results = _export(b, estimator, "X")
    outputs = []
    for name, (tensor, dtype, tail) in results.items():
        b.nodes.append(("Identity", [tensor], [name], {}))
        outputs.append((name, dtype, ("n_samples", *tail)))
    return b.graph([("X", FLOAT, ("n_samples", _width(estimator)))], outputs)
