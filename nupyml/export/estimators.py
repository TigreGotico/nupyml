"""The graph of a fitted estimator.

Contract with the consumer:

* input ``X``: float ``[n_samples, n_features]``; the batch axis is dynamic and
  ``n_features`` is the width that the estimator was fitted on (``"n_features"``,
  dynamic, for a ``Normalizer``, which keeps no fitted values);
* a regressor gives ``predictions``, as ``predict`` does;
* a classifier gives ``labels`` (int64, the values of ``classes_``, which must be
  integers) and, when the class has ``predict_proba``, ``probabilities``;
* a tree, a forest or a boosted ensemble gives the outputs of its kind; its graph
  walks the tables of ``trees.tree_tables``;
* a transformer gives ``transformed``;
* ``KMeans`` gives ``labels`` (int64) and ``distances``, as ``transform`` does;
* a ``Pipeline`` gives the outputs of its last step.

Each graph repeats the Python ``predict``, ``predict_proba`` and ``transform``
of the class, so that a tie of exact sums goes to the same label.
"""
from operator import attrgetter

import numpy as np

from ..base import is_fitted
from ..cluster import KMeans
from ..decomposition import PCA, TruncatedSVD
from ..ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from ..linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor,
    Lars, Lasso, LassoCV, LassoLars, LinearRegression, LinearSVR, LogisticRegression,
    LogisticRegressionCV, MultiTaskElasticNet, MultiTaskLasso, OrthogonalMatchingPursuit,
    Perceptron, PoissonRegressor, QuantileRegressor, Ridge, RidgeClassifier, RidgeCV,
    SGDClassifier, SGDRegressor, TheilSenRegressor, TweedieRegressor)
from ..naive_bayes import GaussianNB
from ..pipeline import SKIPPED, Pipeline
from ..preprocessing import MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler, StandardScaler
from ..tree import DecisionTreeClassifier, DecisionTreeRegressor
from .graph import GraphBuilder
from .trees import tree_tables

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
    if classes.dtype.kind == "u" and classes.max() > np.iinfo(np.int64).max:
        raise ValueError("a class is above the range of int64")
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
    n_classes = len(estimator.classes_)
    if n_classes == 1:      # fitted on one class: one column of ones
        ones = b.add("Add", b.add("Mul", scores, b.const(0.0, np.float64)),
                     b.const(1.0, np.float64))
        probabilities = b.add("Unsqueeze", ones, b.const([1]))
    elif ndim == 1:
        p = b.add("Sigmoid", scores)
        columns = [b.add("Unsqueeze", b.add("Sub", b.const(1.0, np.float64), p), b.const([1])),
                   b.add("Unsqueeze", p, b.const([1]))]
        probabilities = b.add("Concat", *columns, axis=1)
    else:
        probabilities = b.add("Softmax", scores, axis=1)
    labels = _labels(b, estimator, _arg_max(b, probabilities))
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
# trees, forests, boosting
# ----------------------------------------------------------------------------

def _leaf_values(b, x, roots):
    """The leaf ``value`` that each row reaches in each tree: ``[n_samples, n_trees, n_out]``.

    All trees walk together over the tables of ``tree_tables``, ``depth`` steps; a leaf
    stays in place. A row goes left when ``x <= threshold``, or when ``x`` is ``nan`` and
    the node has ``missing_left``.
    """
    t = tree_tables(roots)
    feature, left, right = b.const(t.feature), b.const(t.left), b.const(t.right)
    threshold, missing_left = _param(b, t.threshold), b.const(t.missing_left, bool)
    rows = b.add("Gather", b.add("Shape", x), b.const([0]), axis=0)
    node = b.add("Expand", b.const(t.roots),
                 b.add("Concat", rows, b.const([len(t.roots)]), axis=0))

    def at(table):
        return b.add("Gather", table, node, axis=0)

    for _ in range(t.depth):
        column = b.add("GatherElements", x, at(feature), axis=1)
        missing = b.add("And", b.add("IsNaN", column), at(missing_left))
        go_left = b.add("Or", missing, b.add("LessOrEqual", column, at(threshold)))
        node = b.add("Where", go_left, at(left), at(right))
    return b.add("Gather", _param(b, t.value), node, axis=0)


def _per_tree(b, x, trees):
    """``[n_samples, n_trees]``, the prediction of each regression tree."""
    return b.add("Squeeze", _leaf_values(b, x, [tree.tree_ for tree in trees]), b.const([2]))


def _probabilities_of(b, counts):
    return b.add("Div", counts, _sum_over(b, counts, -1, keepdims=1))


def _class_outputs(b, estimator, scores, probabilities):
    labels = _labels(b, estimator, _arg_max(b, scores))
    return {"labels": (labels, INT64, ()),
            "probabilities": (probabilities, FLOAT, (len(estimator.classes_),))}


def _tree_regressor(b, estimator, x):
    predictions = b.add("Squeeze", _per_tree(b, x, [estimator]), b.const([1]))
    return {"predictions": (predictions, FLOAT, ())}


def _tree_classifier(b, estimator, x):
    counts = b.add("Squeeze", _leaf_values(b, x, [estimator.tree_]), b.const([1]))
    return _class_outputs(b, estimator, counts, _probabilities_of(b, counts))


def _forest_regressor(b, estimator, x):
    mean = b.add("ReduceMean", _per_tree(b, x, estimator.estimators_), axes=[1], keepdims=0)
    return {"predictions": (mean, FLOAT, ())}


def _forest_classifier(b, estimator, x):
    values = _leaf_values(b, x, [tree.tree_ for tree in estimator.estimators_])
    total = _sum_over(b, _probabilities_of(b, values), 1)
    probabilities = b.add("Div", total, b.const(float(len(estimator.estimators_)), np.float64))
    return _class_outputs(b, estimator, probabilities, probabilities)


def _boosted_regressor(b, estimator, x):
    steps = _sum_over(b, _per_tree(b, x, estimator.estimators_), 1)
    scaled = b.add("Mul", steps, _param(b, estimator.learning_rate))
    return {"predictions": (b.add("Add", scaled, _param(b, estimator.init_)), FLOAT, ())}


def _boosted_classifier(b, estimator, x):
    """One tree per class in each round, in the order of ``estimators_``."""
    n_rounds, n_classes = len(estimator.estimators_), len(estimator.classes_)
    values = _leaf_values(
        b, x, [tree.tree_ for round_ in estimator.estimators_ for tree in round_])
    by_round = b.add("Reshape", values, b.const([0, n_rounds, n_classes]))
    steps = b.add("Mul", _sum_over(b, by_round, 1), _param(b, estimator.learning_rate))
    scores = b.add("Add", steps, _param(b, estimator.init_))
    return _class_outputs(b, estimator, scores, b.add("Softmax", scores, axis=1))


# ----------------------------------------------------------------------------
# pipeline
# ----------------------------------------------------------------------------

def _pipeline(b, estimator, x):
    """The steps in a chain; a ``Normalizer`` keeps the width of the step before it."""
    steps = [(name, step) for name, step in estimator.steps if step not in SKIPPED]
    if not steps:
        return _transformed(x, DYNAMIC_WIDTH)
    *front, (_, last) = steps
    width = DYNAMIC_WIDTH
    for name, step in front:
        outputs = _export(b, step, x)
        key = "transformed" if "transformed" in outputs else "distances"
        if key not in outputs:
            raise TypeError(f"the step {name!r} of the pipeline gives no transformed values")
        x, _, (step_width,) = outputs[key]
        if step_width != DYNAMIC_WIDTH:
            width = step_width
    return {name: (tensor, dtype, tuple(width if n == DYNAMIC_WIDTH else n for n in tail))
            for name, (tensor, dtype, tail) in _export(b, last, x).items()}


_LINEAR_REGRESSORS = (
    LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor, HuberRegressor,
    QuantileRegressor, TheilSenRegressor, BayesianRidge, ARDRegression, RidgeCV, LassoCV,
    ElasticNetCV, OrthogonalMatchingPursuit, Lars, LassoLars, LinearSVR, MultiTaskLasso,
    MultiTaskElasticNet)

def _first_tree_width(estimator):
    first = estimator.estimators_[0]
    return (first[0] if isinstance(first, list) else first).n_features_in_


# (classes, graph function, input width: the fitted attribute whose last axis is the width,
# or a function of the estimator)
_FAMILIES = [
    (_LINEAR_REGRESSORS, _regressor, "coef_"),
    ((PoissonRegressor, GammaRegressor, TweedieRegressor), _glm, "coef_"),
    ((LogisticRegression, LogisticRegressionCV), _logistic, "coef_"),
    ((Perceptron, SGDClassifier), _hard_labels, "coef_"),
    ((RidgeClassifier,), _centred_hard_labels, "coef_"),
    ((StandardScaler,), _centre_and_scale("mean_"), "scale_"),
    ((RobustScaler,), _centre_and_scale("center_"), "scale_"),
    ((MinMaxScaler,), _min_max, "scale_"),
    ((MaxAbsScaler,), _max_abs, "scale_"),
    ((Normalizer,), _normalizer, None),
    ((PCA,), _pca, "components_"),
    ((TruncatedSVD,), _truncated_svd, "components_"),
    ((GaussianNB,), _gaussian_nb, "theta_"),
    ((KMeans,), _kmeans, "cluster_centers_"),
    ((DecisionTreeClassifier,), _tree_classifier, attrgetter("n_features_in_")),
    ((DecisionTreeRegressor,), _tree_regressor, attrgetter("n_features_in_")),
    ((RandomForestClassifier, ExtraTreesClassifier), _forest_classifier, _first_tree_width),
    ((RandomForestRegressor, ExtraTreesRegressor), _forest_regressor, _first_tree_width),
    ((GradientBoostingRegressor,), _boosted_regressor, _first_tree_width),
    ((GradientBoostingClassifier,), _boosted_classifier, _first_tree_width),
    ((Pipeline,), _pipeline, None),
]
EXPORTERS = {cls: export for classes, export, _ in _FAMILIES for cls in classes}
_WIDTH_FROM = {cls: attribute for classes, _, attribute in _FAMILIES for cls in classes}


def _width(estimator):
    """The number of input columns; ``"n_features"`` for a ``Normalizer``, which takes any."""
    if isinstance(estimator, Pipeline):
        widths = (_width(step) for _, step in estimator.steps if step not in SKIPPED)
        return next((w for w in widths if w != DYNAMIC_WIDTH), DYNAMIC_WIDTH)
    attribute = _WIDTH_FROM[type(estimator)]
    if attribute is None:
        return DYNAMIC_WIDTH
    if callable(attribute):
        return attribute(estimator)
    return np.shape(getattr(estimator, attribute))[-1]


def _export(b, estimator, x):
    cls = type(estimator)
    if cls not in EXPORTERS:
        raise TypeError(f"cannot export an object of class {cls.__name__} to ONNX")
    if cls is not Normalizer and not is_fitted(estimator):
        raise ValueError("the estimator is not fitted")
    return EXPORTERS[cls](b, estimator, x)


def estimator_graph(estimator):
    """The ``Graph`` of a fitted estimator of one of the classes in this module."""
    b = GraphBuilder()
    results = _export(b, estimator, "X")
    outputs = []
    for name, (tensor, dtype, tail) in results.items():
        b.nodes.append(("Identity", [tensor], [name], {}))
        outputs.append((name, dtype, ("n_samples", *tail)))
    return b.graph([("X", FLOAT, ("n_samples", _width(estimator)))], outputs)
