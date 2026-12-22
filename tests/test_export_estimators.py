"""ONNX export of fitted estimators: onnxruntime must give what the Python estimator gives."""
import functools

import numpy as np
import onnx
import onnx_models as M
import pytest

from nupyml import nn
from nupyml.cluster import KMeans
from nupyml.decomposition import PCA, TruncatedSVD
from nupyml.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from nupyml.export import estimator_graph, to_onnx
from nupyml.export.estimators import EXPORTERS
from nupyml.linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor,
    Lars, Lasso, LassoCV, LassoLars, LinearRegression, LinearSVR, LogisticRegression,
    LogisticRegressionCV, MultiTaskElasticNet, MultiTaskLasso, OrthogonalMatchingPursuit,
    Perceptron, PoissonRegressor, QuantileRegressor, RANSACRegressor, Ridge, RidgeClassifier,
    RidgeCV, SGDClassifier, SGDRegressor, TheilSenRegressor, TweedieRegressor)
from nupyml.naive_bayes import GaussianNB, MultinomialNB
from nupyml.pipeline import Pipeline
from nupyml.preprocessing import (MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler,
                                  StandardScaler)
from nupyml.tree import DecisionTreeClassifier, DecisionTreeRegressor

N_TRAIN, N_TEST, N_FEATURES = 60, 7, 5
TOLERANCE = {np.float32: dict(rtol=1e-4, atol=1e-5), np.float64: dict(rtol=1e-9, atol=1e-10)}
DTYPES = [np.float32, np.float64]


def _data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N_TRAIN + N_TEST, N_FEATURES)) * [1, 2, 0.5, 3, 1] + [0, 1, -1, 2, 0]
    weights = rng.standard_normal((N_FEATURES, 3))
    scores = X @ weights
    regression = scores[:, 0] + 0.5 + 0.1 * rng.standard_normal(len(X))
    multi = scores + 0.1 * rng.standard_normal(scores.shape)
    positive = np.exp(0.3 * scores[:, 0] / scores[:, 0].std()) + 0.1
    binary = np.where(scores[:, 0] > np.median(scores[:, 0]), 7, 2)
    three = np.array([2, 5, 9])[np.argmax(scores + 0.3 * rng.standard_normal(scores.shape), axis=1)]
    return X, dict(regression=regression, multi=multi, positive=positive, binary=binary,
                   three=three)


X_ALL, TARGETS = _data()
X_TRAIN, X_TEST = X_ALL[:N_TRAIN], X_ALL[N_TRAIN:]

# class -> (the target that it is fitted on, its parameters)
_REGRESSION = ("regression", {})
FITS = {
    LinearRegression: _REGRESSION,
    Ridge: ("regression", dict(alpha=0.5)),
    Lasso: ("regression", dict(alpha=0.05)),
    ElasticNet: ("regression", dict(alpha=0.05)),
    SGDRegressor: ("regression", dict(random_state=0, max_iter=50)),
    HuberRegressor: _REGRESSION,
    QuantileRegressor: ("regression", dict(alpha=0.01)),
    TheilSenRegressor: ("regression", dict(random_state=0)),
    BayesianRidge: _REGRESSION,
    ARDRegression: _REGRESSION,
    RidgeCV: _REGRESSION,
    LassoCV: ("regression", dict(n_alphas=4, cv=3)),
    ElasticNetCV: ("regression", dict(n_alphas=4, cv=3)),
    OrthogonalMatchingPursuit: ("regression", dict(n_nonzero_coefs=3)),
    Lars: _REGRESSION,
    LassoLars: _REGRESSION,
    LinearSVR: ("regression", dict(random_state=0)),
    MultiTaskLasso: ("multi", dict(alpha=0.05)),
    MultiTaskElasticNet: ("multi", dict(alpha=0.05)),
    PoissonRegressor: ("positive", {}),
    GammaRegressor: ("positive", {}),
    TweedieRegressor: ("positive", dict(power=1.5)),
    LogisticRegression: ("three", {}),
    LogisticRegressionCV: ("three", dict(Cs=3, cv=3)),
    Perceptron: ("binary", dict(random_state=0)),
    SGDClassifier: ("three", dict(random_state=0, max_iter=50)),
    RidgeClassifier: ("three", {}),
    StandardScaler: (None, {}),
    RobustScaler: (None, {}),
    MinMaxScaler: (None, dict(feature_range=(-1, 2))),
    MaxAbsScaler: (None, {}),
    Normalizer: (None, dict(norm="l1")),
    PCA: (None, dict(n_components=3)),
    TruncatedSVD: (None, dict(n_components=3)),
    GaussianNB: ("three", {}),
    KMeans: (None, dict(n_clusters=3, n_init=2, random_state=0)),
    DecisionTreeClassifier: ("three", dict(max_depth=5, random_state=0)),
    DecisionTreeRegressor: ("regression", dict(max_depth=5, random_state=0)),
    RandomForestClassifier: ("three", dict(n_estimators=6, max_depth=5, random_state=0)),
    RandomForestRegressor: ("regression", dict(n_estimators=6, max_depth=5, random_state=0)),
    ExtraTreesClassifier: ("three", dict(n_estimators=6, max_depth=5, random_state=0)),
    ExtraTreesRegressor: ("regression", dict(n_estimators=6, max_depth=5, random_state=0)),
    GradientBoostingRegressor: ("regression", dict(n_estimators=8, max_depth=3, random_state=0)),
    GradientBoostingClassifier: ("three", dict(n_estimators=5, learning_rate=0.5, max_depth=3,
                                              random_state=0)),
}


def _pipeline():
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=3, whiten=True)),
                     ("clf", LogisticRegression())]).fit(X_TRAIN, TARGETS["three"][:N_TRAIN])


@functools.cache
def fitted(cls):
    if cls is Pipeline:
        return _pipeline()
    target, params = FITS[cls]
    return cls(**params).fit(X_TRAIN, None if target is None else TARGETS[target][:N_TRAIN])


CASES = [*FITS, Pipeline]


def final_step(estimator):
    while isinstance(estimator, Pipeline):
        estimator = estimator.steps[-1][1]
    return estimator


def expected(estimator, X):
    """The Python outputs, by the names of the graph."""
    last = final_step(estimator)
    if isinstance(last, KMeans):
        return {"labels": estimator.predict(X), "distances": estimator.transform(X)}
    kind = getattr(last, "_estimator_type", None)
    if kind == "regressor":
        return {"predictions": estimator.predict(X)}
    if kind == "classifier":
        out = {"labels": estimator.predict(X)}
        if hasattr(last, "predict_proba"):
            out["probabilities"] = estimator.predict_proba(X)
        return out
    return {"transformed": estimator.transform(X)}


def margin(estimator, X):
    """The gap between the two best scores of each row, for the label of a classifier."""
    if isinstance(estimator, Pipeline):
        return margin(estimator.steps[-1][1], estimator._transform_through(X))
    if isinstance(estimator, GaussianNB):
        scores = estimator._joint_log_likelihood(X)
    elif isinstance(estimator, KMeans):
        scores = -estimator.transform(X)
    elif hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(X)
    else:
        scores = estimator.decision_function(X)
        if scores.ndim == 1:
            return np.abs(scores)
    best_two = np.sort(scores, axis=1)[:, -2:]
    return best_two[:, 1] - best_two[:, 0]


def outputs_of(proto, X):
    names = [o.name for o in proto.graph.output]
    return dict(zip(names, M.run(proto, [X])))


def assert_same(estimator, proto, X, dtype):
    """Labels equal, except for float32 rows where the two best scores differ by under 1e-5."""
    want, got = expected(estimator, X), outputs_of(proto, X)
    assert list(got) == list(want)
    for name, value in want.items():
        assert got[name].shape == value.shape, name
        if name == "labels":
            wrong = got[name] != value
            if dtype is np.float32:
                wrong &= margin(estimator, X) >= 1e-5
            assert not wrong.any(), (got[name], value)
            assert got[name].dtype == np.int64
        else:
            np.testing.assert_allclose(got[name], value, **TOLERANCE[dtype], err_msg=name)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cls", CASES, ids=lambda cls: cls.__name__)
def test_matches_python(cls, dtype):
    estimator = fitted(cls)
    proto = to_onnx(estimator, dtype=dtype)
    assert M.proto_float64(proto) == (dtype is np.float64)
    for X in (X_TEST[:1], X_TEST):
        assert_same(estimator, proto, X, dtype)


def test_every_exporter_has_a_case():
    assert len(CASES) == len(EXPORTERS)
    assert set(CASES) == set(EXPORTERS)


# ----------------------------------------------------------------------------
# a second source: scikit-learn
# ----------------------------------------------------------------------------

def _sklearn(cls):
    from sklearn import linear_model, preprocessing

    from sklearn import ensemble, tree

    return {LinearRegression: lambda: linear_model.LinearRegression(),
            DecisionTreeClassifier: lambda: tree.DecisionTreeClassifier(max_depth=5),
            GradientBoostingRegressor: lambda: ensemble.GradientBoostingRegressor(
                n_estimators=8, max_depth=3, random_state=0),
            LogisticRegression: lambda: linear_model.LogisticRegression(tol=1e-10, max_iter=1000),
            StandardScaler: lambda: preprocessing.StandardScaler()}[cls]()


SKLEARN_OUTPUT = {LinearRegression: "predictions", LogisticRegression: "probabilities",
                  StandardScaler: "transformed", DecisionTreeClassifier: "probabilities",
                  GradientBoostingRegressor: "predictions"}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cls", list(SKLEARN_OUTPUT), ids=lambda cls: cls.__name__)
def test_matches_scikit_learn(cls, dtype):
    pytest.importorskip("sklearn")
    target, _ = FITS[cls]
    y = None if target is None else TARGETS[target][:N_TRAIN]
    reference = _sklearn(cls).fit(X_TRAIN, y)
    ours = fitted(cls)
    name = SKLEARN_OUTPUT[cls]
    theirs = {"predictions": getattr(reference, "predict", None),
              "probabilities": getattr(reference, "predict_proba", None),
              "transformed": getattr(reference, "transform", None)}[name](X_TEST)
    if not np.allclose(expected(ours, X_TEST)[name], theirs, **TOLERANCE[dtype]):
        pytest.skip("the nupyml and scikit-learn fits differ by more than the test tolerance")
    got = outputs_of(to_onnx(ours, dtype=dtype), X_TEST)[name]
    np.testing.assert_allclose(got, theirs, **TOLERANCE[dtype])


# ----------------------------------------------------------------------------
# shapes and values that the table does not show
# ----------------------------------------------------------------------------

def test_multi_target_regression():
    for cls in (MultiTaskLasso, MultiTaskElasticNet):
        estimator = fitted(cls)
        got = outputs_of(to_onnx(estimator, dtype=np.float64), X_TEST)["predictions"]
        assert got.shape == (N_TEST, 3)
        np.testing.assert_allclose(got, estimator.predict(X_TEST), rtol=1e-9, atol=1e-10)
    graph = estimator_graph(fitted(MultiTaskLasso))
    assert graph.outputs == [("predictions", np.dtype(np.float64), ("n_samples", 3))]


def test_binary_and_three_class_classification():
    binary = LogisticRegression().fit(X_TRAIN, TARGETS["binary"][:N_TRAIN])
    assert list(binary.classes_) == [2, 7]
    got = outputs_of(to_onnx(binary, dtype=np.float64), X_TEST)
    assert got["probabilities"].shape == (N_TEST, 2)
    np.testing.assert_allclose(got["probabilities"], binary.predict_proba(X_TEST), rtol=1e-9)
    np.testing.assert_array_equal(got["labels"], binary.predict(X_TEST))
    three = fitted(LogisticRegression)
    got = outputs_of(to_onnx(three, dtype=np.float64), X_TEST)
    assert set(got["labels"]) <= {2, 5, 9} and len(set(got["labels"])) > 1
    np.testing.assert_array_equal(got["labels"], three.predict(X_TEST))
    np.testing.assert_allclose(got["probabilities"].sum(axis=1), 1.0, rtol=1e-12)


def test_pca_whiten_matches_python_and_unit_variance():
    pca = PCA(n_components=3, whiten=True).fit(X_TRAIN)
    got = outputs_of(to_onnx(pca, dtype=np.float64), X_TRAIN)["transformed"]
    np.testing.assert_allclose(got, pca.transform(X_TRAIN), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(got.var(axis=0, ddof=1), 1.0, rtol=1e-9)


def test_pipeline_scaler_pca_classifier():
    pipeline = fitted(Pipeline)
    got = outputs_of(to_onnx(pipeline, dtype=np.float64), X_TEST)
    np.testing.assert_array_equal(got["labels"], pipeline.predict(X_TEST))
    np.testing.assert_allclose(got["probabilities"], pipeline.predict_proba(X_TEST), rtol=1e-9)
    by_hand = pipeline.steps[-1][1].predict_proba(
        pipeline.steps[1][1].transform(pipeline.steps[0][1].transform(X_TEST)))
    np.testing.assert_allclose(got["probabilities"], by_hand, rtol=1e-9)


def test_pipeline_ends_in_a_transformer_or_kmeans():
    pipeline = Pipeline([("scale", StandardScaler()), ("km", KMeans(3, n_init=2, random_state=0))])
    pipeline.fit(X_TRAIN)
    got = outputs_of(to_onnx(pipeline, dtype=np.float64), X_TEST)
    np.testing.assert_array_equal(got["labels"], pipeline.predict(X_TEST))
    np.testing.assert_allclose(got["distances"], pipeline.transform(X_TEST), rtol=1e-9)
    tail = Pipeline([("km", KMeans(3, n_init=2, random_state=0)), ("pca", PCA(2))]).fit(X_TRAIN)
    got = outputs_of(to_onnx(tail, dtype=np.float64), X_TEST)
    np.testing.assert_allclose(got["transformed"], tail.transform(X_TEST), rtol=1e-9, atol=1e-10)


def test_normalizer_takes_any_width_and_zero_rows():
    for norm in ("l1", "l2", "max"):
        normalizer = Normalizer(norm=norm).fit(X_TRAIN)
        rows = np.vstack([X_TEST, np.zeros(N_FEATURES)])
        proto = to_onnx(normalizer, dtype=np.float64)
        np.testing.assert_allclose(outputs_of(proto, rows)["transformed"],
                                   normalizer.transform(rows), rtol=1e-9, atol=1e-10)
        narrow = outputs_of(proto, rows[:, :2])["transformed"]
        np.testing.assert_allclose(narrow, normalizer.transform(rows[:, :2]), rtol=1e-9)


# ----------------------------------------------------------------------------
# trees, forests and boosting: the walk over the tables
# ----------------------------------------------------------------------------

def _fit_trees(cls, X, y, **params):
    return cls(**{**FITS[cls][1], **params}).fit(X, y)


def _same_as_python(estimator, X, dtype=np.float64):
    assert_same(estimator, to_onnx(estimator, dtype=dtype), X, dtype)


X_MORE = np.random.default_rng(1).standard_normal((40, N_FEATURES)) * [1, 2, 0.5, 3, 1] + [0, 1, -1, 2, 0]
X_WITH_NAN = X_TRAIN.copy()
X_WITH_NAN[::4, 1] = np.nan
X_WITH_NAN[1::5, 3] = np.nan
ROWS_WITH_NAN = X_TEST.copy()
ROWS_WITH_NAN[[0, 2, 3], 1] = np.nan
ROWS_WITH_NAN[[1, 3], 3] = np.nan
NAN_CLASSES = [DecisionTreeClassifier, DecisionTreeRegressor, RandomForestClassifier,
               RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor]


@pytest.mark.parametrize("cls", NAN_CLASSES, ids=lambda cls: cls.__name__)
def test_nan_rows(cls):
    target = TARGETS[FITS[cls][0]][:N_TRAIN]
    # missing values in the fit data, and rows with missing values
    with_nan = _fit_trees(cls, X_WITH_NAN, target)
    _same_as_python(with_nan, ROWS_WITH_NAN)
    # a tree fitted with no missing value sends a missing value to its default side
    without = fitted(cls)
    assert not np.array_equal(without.predict(ROWS_WITH_NAN), without.predict(X_TEST))
    _same_as_python(without, ROWS_WITH_NAN)


def test_a_missing_value_goes_to_the_side_that_the_fit_chose():
    target = TARGETS["regression"][:N_TRAIN]
    tree = _fit_trees(DecisionTreeRegressor, X_WITH_NAN, target)
    sides = set()

    def collect(node):
        if not node.is_leaf:
            sides.add(node.missing_left)
            collect(node.left)
            collect(node.right)

    collect(tree.tree_)
    assert sides == {True, False}
    _same_as_python(tree, ROWS_WITH_NAN)


def test_depth_zero_and_one():
    constant = np.full(N_TRAIN, 2.5)
    for cls in (DecisionTreeRegressor, RandomForestRegressor, ExtraTreesRegressor,
                GradientBoostingRegressor):
        estimator = _fit_trees(cls, X_TRAIN, constant)
        got = outputs_of(to_onnx(estimator, dtype=np.float64), X_TEST)["predictions"]
        np.testing.assert_allclose(got, 2.5, rtol=1e-9)
    stump = _fit_trees(DecisionTreeRegressor, X_TRAIN, constant)
    assert stump.get_depth() == 0
    only_class = np.full(N_TRAIN, 4)
    tree = _fit_trees(DecisionTreeClassifier, X_TRAIN, only_class)
    got = outputs_of(to_onnx(tree, dtype=np.float64), X_TEST)
    assert list(got["labels"]) == [4] * N_TEST
    np.testing.assert_allclose(got["probabilities"], 1.0)
    for cls in (DecisionTreeClassifier, DecisionTreeRegressor, RandomForestClassifier,
                RandomForestRegressor, GradientBoostingRegressor, GradientBoostingClassifier):
        target = TARGETS[FITS[cls][0]][:N_TRAIN]
        stumps = _fit_trees(cls, X_TRAIN, target, max_depth=1)
        _same_as_python(stumps, X_TEST)


def test_trees_of_different_depths():
    target = TARGETS["regression"][:N_TRAIN]
    forest = _fit_trees(RandomForestRegressor, X_TRAIN, target, max_depth=None, n_estimators=5)
    depths = {tree.get_depth() for tree in forest.estimators_}
    assert len(depths) > 1
    _same_as_python(forest, X_TEST)
    classifier = _fit_trees(ExtraTreesClassifier, X_TRAIN, TARGETS["three"][:N_TRAIN],
                            max_depth=None, n_estimators=5)
    assert len({tree.get_depth() for tree in classifier.estimators_}) > 1
    _same_as_python(classifier, X_TEST)


@pytest.mark.xfail(strict=True, reason="issue #49")
def test_a_forest_with_a_tree_that_misses_a_class():
    labels = np.where(np.arange(N_TRAIN) < 2, 9, TARGETS["binary"][:N_TRAIN])
    forest = _fit_trees(RandomForestClassifier, X_TRAIN, labels, n_estimators=20)
    assert list(forest.classes_) == [2, 7, 9]
    _same_as_python(forest, X_MORE)


def test_a_value_equal_to_a_threshold_goes_left():
    tree = fitted(DecisionTreeRegressor)
    root = tree.tree_
    row = X_TEST[:1].copy()
    row[0, root.feature] = root.threshold
    just_above = row.copy()
    just_above[0, root.feature] = np.nextafter(root.threshold, np.inf)
    both = np.vstack([row, just_above])
    got = outputs_of(to_onnx(tree, dtype=np.float64), both)["predictions"]
    np.testing.assert_array_equal(got, tree.predict(both))
    assert got[0] != got[1]
    forest = fitted(RandomForestClassifier)
    first = forest.estimators_[0].tree_
    both[:, first.feature] = [first.threshold, np.nextafter(first.threshold, np.inf)]
    _same_as_python(forest, both)


BOOSTED_STEP = {GradientBoostingClassifier: dict(learning_rate=1.0)}


def test_class_labels_three_seven_nine():
    labels = np.array([3, 7, 9])[np.digitize(X_TRAIN[:, 0], [-0.5, 0.5])]
    for cls in (DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier,
                GradientBoostingClassifier):
        estimator = _fit_trees(cls, X_TRAIN, labels, **BOOSTED_STEP.get(cls, {}))
        assert list(estimator.classes_) == [3, 7, 9]
        got = outputs_of(to_onnx(estimator, dtype=np.float64), X_MORE)
        assert set(got["labels"]) <= {3, 7, 9} and len(set(got["labels"])) > 1
        _same_as_python(estimator, X_MORE)
        np.testing.assert_allclose(got["probabilities"].sum(axis=1), 1.0, rtol=1e-12)


def test_two_classes():
    labels = TARGETS["binary"][:N_TRAIN]
    for cls in (DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier):
        estimator = _fit_trees(cls, X_TRAIN, labels)
        got = outputs_of(to_onnx(estimator, dtype=np.float64), X_TEST)
        assert got["probabilities"].shape == (N_TEST, 2)
        _same_as_python(estimator, X_TEST)


def test_the_file_is_one_opset_and_walks_in_the_default_domain():
    proto = to_onnx(fitted(RandomForestClassifier), dtype=np.float64)
    assert [o.domain for o in proto.opset_import] == [""]
    assert {n.op_type for n in proto.graph.node} >= {"GatherElements", "Gather", "Where"}
    assert not any(n.op_type == "Loop" for n in proto.graph.node)


def test_an_exported_tree_has_no_value_that_is_not_finite():
    tree = _fit_trees(DecisionTreeRegressor, X_TRAIN, TARGETS["regression"][:N_TRAIN])
    tree.tree_.threshold = np.inf
    with pytest.raises(ValueError, match="not finite"):
        to_onnx(tree)
    boosted = _fit_trees(GradientBoostingRegressor, X_TRAIN, TARGETS["regression"][:N_TRAIN])
    boosted.init_ = np.nan
    with pytest.raises(ValueError, match="not finite"):
        to_onnx(boosted)


def test_extra_trees_is_its_own_class_row():
    class Shifted(ExtraTreesRegressor):
        def predict(self, X):
            return 1 + super().predict(X)

    shifted = Shifted(n_estimators=2, max_depth=2, random_state=0)
    with pytest.raises(TypeError, match="cannot export an object of class Shifted"):
        to_onnx(shifted.fit(X_TRAIN, TARGETS["regression"][:N_TRAIN]))


# ----------------------------------------------------------------------------
# ties go to the same label as in Python
# ----------------------------------------------------------------------------

def _by_hand(cls, coef, intercept, classes, **params):
    estimator = cls(**params)
    estimator.coef_, estimator.intercept_ = np.asarray(coef, float), np.asarray(intercept, float)
    estimator.classes_ = np.asarray(classes)
    return estimator


@pytest.mark.parametrize("dtype", DTYPES)
def test_ties_choose_the_first_class(dtype):
    rows = np.array([[0.0, 0.0], [1.0, -1.0], [2.0, 0.0]])
    binary = [(LogisticRegression, [[1.0, 1.0]], [0.0]), (Perceptron, [1.0, 1.0], 0.0),
              (SGDClassifier, [[1.0, 1.0]], [0.0]), (RidgeClassifier, [[1.0, 1.0]], [0.0])]
    for cls, coef, intercept in binary:
        estimator = _by_hand(cls, coef, intercept, [4, 9])
        if cls is RidgeClassifier:
            estimator._mean = np.zeros(2)
        got = outputs_of(to_onnx(estimator, dtype=dtype), rows)["labels"]
        np.testing.assert_array_equal(got, estimator.predict(rows), err_msg=cls.__name__)
        assert list(got[:2]) == [4, 4]
        assert got[2] == 9
    equal = [[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]
    for cls in (LogisticRegression, SGDClassifier, RidgeClassifier):
        estimator = _by_hand(cls, equal, [0.0, 0.0, 0.5], [3, 6, 8])
        if cls is RidgeClassifier:
            estimator._mean = np.zeros(2)
        got = outputs_of(to_onnx(estimator, dtype=dtype), rows)["labels"]
        np.testing.assert_array_equal(got, estimator.predict(rows), err_msg=cls.__name__)
        assert list(got) == [8, 8, 3]


@pytest.mark.parametrize("dtype", DTYPES)
def test_kmeans_and_naive_bayes_ties(dtype):
    kmeans = KMeans(n_clusters=2)
    kmeans.cluster_centers_ = np.array([[1.0, 0.0], [-1.0, 0.0]])
    rows = np.array([[0.0, 3.0], [2.0, 0.0], [-2.0, 0.0]])
    got = outputs_of(to_onnx(kmeans, dtype=dtype), rows)
    np.testing.assert_array_equal(got["labels"], kmeans.predict(rows))
    assert list(got["labels"]) == [0, 0, 1]
    bayes = GaussianNB()
    bayes.classes_ = np.array([1, 2])
    bayes.theta_ = np.array([[1.0, 0.0], [-1.0, 0.0]])
    bayes.var_ = np.ones((2, 2))
    bayes.class_prior_ = np.array([0.5, 0.5])
    got = outputs_of(to_onnx(bayes, dtype=dtype), rows[:1])
    np.testing.assert_array_equal(got["labels"], bayes.predict(rows[:1]))
    assert list(got["labels"]) == [1]
    np.testing.assert_allclose(got["probabilities"], [[0.5, 0.5]], **TOLERANCE[dtype])


# ----------------------------------------------------------------------------
# the file and the errors
# ----------------------------------------------------------------------------

def test_graph_contract():
    graph = estimator_graph(fitted(PCA))
    assert graph.inputs == [("X", np.dtype(np.float64), ("n_samples", N_FEATURES))]
    assert graph.outputs == [("transformed", np.dtype(np.float64), ("n_samples", 3))]
    graph = estimator_graph(fitted(GaussianNB))
    assert graph.outputs == [("labels", np.dtype(np.int64), ("n_samples",)),
                             ("probabilities", np.dtype(np.float64), ("n_samples", 3))]
    graph = estimator_graph(fitted(KMeans))
    assert [o[0] for o in graph.outputs] == ["labels", "distances"]
    assert not any(domain in str(graph.nodes) for domain in ("ai.onnx.ml", "TreeEnsemble"))


def test_writes_the_file(tmp_path):
    path = tmp_path / "scaler.onnx"
    proto = to_onnx(fitted(StandardScaler), path=path)
    loaded = onnx.load(str(path))
    assert loaded.SerializeToString() == proto.SerializeToString()
    assert [i.type.tensor_type.elem_type for i in loaded.graph.input] == [onnx.TensorProto.FLOAT]
    assert [o.domain for o in loaded.opset_import] == [""]


def test_class_without_an_exporter():
    naive_bayes = MultinomialNB().fit(np.abs(X_TRAIN), TARGETS["three"][:N_TRAIN])
    ransac = RANSACRegressor().fit(X_TRAIN, TARGETS["regression"][:N_TRAIN])
    for obj in (naive_bayes, ransac, object()):
        name = type(obj).__name__
        with pytest.raises(TypeError, match=f"cannot export an object of class {name}"):
            to_onnx(obj)


def test_subclass_is_not_exported():
    class Doubling(LinearRegression):
        def predict(self, X):
            return 2 * super().predict(X)

    with pytest.raises(TypeError, match="cannot export an object of class Doubling"):
        to_onnx(Doubling().fit(X_TRAIN, TARGETS["regression"][:N_TRAIN]))


def test_string_classes():
    labels = np.array(["a", "b", "c"])[np.argmax(X_TRAIN[:, :3], axis=1)]
    for cls in (LogisticRegression, GaussianNB, RidgeClassifier):
        with pytest.raises(ValueError, match="the classes are not integers; fit on integer labels"):
            to_onnx(cls().fit(X_TRAIN, labels))


def test_not_fitted():
    for cls in (LinearRegression, LogisticRegression, StandardScaler, PCA, GaussianNB, KMeans):
        with pytest.raises(ValueError, match="the estimator is not fitted"):
            to_onnx(cls())
    with pytest.raises(ValueError, match="the estimator is not fitted"):
        to_onnx(Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())]))
    unfitted_step = Pipeline([("scale", StandardScaler()), ("clf", fitted(LogisticRegression))])
    unfitted_step.fitted_ = True
    with pytest.raises(ValueError, match="the estimator is not fitted"):
        to_onnx(unfitted_step)


def test_values_that_are_not_finite():
    for value in (np.nan, np.inf):
        model = LinearRegression().fit(X_TRAIN, TARGETS["regression"][:N_TRAIN])
        model.coef_ = model.coef_.copy()
        model.coef_[1] = value
        with pytest.raises(ValueError, match="not finite"):
            to_onnx(model)
    bayes = GaussianNB().fit(X_TRAIN, TARGETS["three"][:N_TRAIN])
    bayes.class_prior_ = np.array([0.5, 0.5, 0.0])
    with pytest.raises(ValueError, match="not finite"):
        to_onnx(bayes)
    scaler = StandardScaler().fit(X_TRAIN)
    scaler.mean_ = scaler.mean_ * np.nan
    with pytest.raises(ValueError, match="not finite"):
        pipeline = Pipeline([("scale", scaler), ("pca", PCA(2).fit(X_TRAIN))])
        pipeline.fitted_ = True
        to_onnx(pipeline)


def test_whiten_needs_variance():
    pca = PCA(n_components=2, whiten=True).fit(X_TRAIN)
    pca.explained_variance_ = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="no variance"):
        to_onnx(pca)


def test_arguments_of_a_module_are_refused():
    estimator = fitted(LinearRegression)
    for name in ("example_inputs", "input_names", "output_names", "dynamic_axes"):
        with pytest.raises(TypeError, match=f"an estimator takes no {name}"):
            to_onnx(estimator, **{name: X_TEST})
    with pytest.raises(TypeError, match="unknown keyword arguments for an estimator: weights"):
        to_onnx(estimator, weights="int16")
    with pytest.raises(ValueError, match="opset"):
        to_onnx(estimator, opset=12)


# ----------------------------------------------------------------------------
# values and types that the float type of the file cannot hold
# ----------------------------------------------------------------------------

def test_a_value_outside_the_float_range():
    model = LinearRegression().fit(X_TRAIN, TARGETS["regression"][:N_TRAIN])
    model.coef_ = model.coef_.copy()
    model.coef_[1] = 1e39
    with pytest.raises(ValueError, match="outside the range of float32; export with dtype=np.float64"):
        to_onnx(model)
    got = outputs_of(to_onnx(model, dtype=np.float64), X_TEST)["predictions"]
    np.testing.assert_allclose(got, model.predict(X_TEST), rtol=1e-9)


def test_a_divisor_that_is_zero_in_the_float_type():
    scaler = StandardScaler().fit(X_TRAIN)
    scaler.scale_ = scaler.scale_.copy()
    scaler.scale_[0] = 1e-50
    with pytest.raises(ValueError, match="a divisor of the graph is 0 in float32; export with dtype=np.float64"):
        to_onnx(scaler)
    got = outputs_of(to_onnx(scaler, dtype=np.float64), X_TEST)["transformed"]
    np.testing.assert_allclose(got, scaler.transform(X_TEST), rtol=1e-9)


def test_only_a_divisor_that_becomes_zero_is_refused():
    model = LinearRegression().fit(X_TRAIN, TARGETS["regression"][:N_TRAIN])
    model.coef_ = model.coef_.copy()
    model.coef_[1] = 1e-46  # 0 in float32, and no divisor
    got = outputs_of(to_onnx(model), X_TEST)["predictions"]
    np.testing.assert_allclose(got, model.predict(X_TEST), **TOLERANCE[np.float32])
    scaler = StandardScaler().fit(X_TRAIN)
    scaler.scale_ = scaler.scale_.copy()
    scaler.scale_[0] = 0.0  # a divisor that is 0 before the cast
    got = outputs_of(to_onnx(scaler), X_TEST)["transformed"]
    with np.errstate(divide="ignore"):
        np.testing.assert_array_equal(got[:, 0], scaler.transform(X_TEST)[:, 0])
    assert np.isinf(got[:, 0]).all()


@pytest.mark.parametrize("dtype", [np.int32, np.float16])
def test_dtype_must_be_float32_or_float64(dtype):
    module = nn.Linear(3, 2, rng=0)
    for obj, args in ((fitted(LinearRegression), ()), (module, (np.ones((1, 3)),))):
        with pytest.raises(ValueError, match="dtype must be np.float32 or np.float64"):
            to_onnx(obj, *args, dtype=dtype)


def test_classes_above_the_int64_range():
    model = _by_hand(LogisticRegression, [[1.0, 1.0]], [0.0], [1, 2**63 + 5])
    model.classes_ = np.array([1, 2**63 + 5], dtype=np.uint64)
    with pytest.raises(ValueError, match="a class is above the range of int64"):
        to_onnx(model)
    model.classes_ = np.array([1, 2**63 - 1], dtype=np.uint64)
    got = outputs_of(to_onnx(model, dtype=np.float64), np.array([[1.0, 1.0], [-1.0, -1.0]]))
    assert list(got["labels"]) == [2**63 - 1, 1]


# ----------------------------------------------------------------------------
# the declared shapes of a pipeline with a Normalizer
# ----------------------------------------------------------------------------

def _declared(proto):
    def dims(infos):
        return {i.name: [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]
                for i in infos}
    return dims(proto.graph.input), dims(proto.graph.output)


def _check_pipeline(steps, inputs, outputs):
    pipeline = Pipeline(steps).fit(X_TRAIN)
    proto = to_onnx(pipeline, dtype=np.float64)
    assert _declared(proto) == ({"X": ["n_samples", inputs]},
                                {"transformed": ["n_samples", outputs]})
    got = outputs_of(proto, X_TEST)["transformed"]
    np.testing.assert_allclose(got, pipeline.transform(X_TEST), rtol=1e-9, atol=1e-10)


def test_declared_width_with_a_normalizer():
    _check_pipeline([("s", StandardScaler()), ("n", Normalizer())], N_FEATURES, N_FEATURES)
    _check_pipeline([("n", Normalizer()), ("p", PCA(3)), ("m", Normalizer())], N_FEATURES, 3)
    _check_pipeline([("p", PCA(3)), ("n", Normalizer()), ("m", Normalizer())], N_FEATURES, 3)
    inner = Pipeline([("a", Normalizer()), ("b", Normalizer())])
    _check_pipeline([("p", PCA(4)), ("i", inner)], N_FEATURES, 4)
    _check_pipeline([("a", Normalizer()), ("b", Normalizer())], "n_features", "n_features")


# ----------------------------------------------------------------------------
# the identity link of the generalised linear models
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_identity_link(dtype):
    model = TweedieRegressor().fit(X_TRAIN, TARGETS["regression"][:N_TRAIN])
    assert model._resolve_link() == "identity"
    got = outputs_of(to_onnx(model, dtype=dtype), X_TEST)["predictions"]
    np.testing.assert_allclose(got, model.predict(X_TEST), **TOLERANCE[dtype])


def test_dtype_by_name():
    model = fitted(LinearRegression)
    assert to_onnx(model, dtype="float64").SerializeToString() == \
        to_onnx(model, dtype=np.float64).SerializeToString()
