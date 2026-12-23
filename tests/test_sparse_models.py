"""CSR input for the neighbour, centroid, linear SVM and factor models.

The expected values come from scikit-learn, from ``cdist`` or a sort of all
distances, or from the dense fit when the dense fit has its own tests.
"""
import copy
import pickle
import tracemalloc
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from sklearn import decomposition as sk_decomposition
from sklearn import neighbors as sk_neighbors
from sklearn import svm as sk_svm
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import _nmf as sk_nmf

import nupyml
from nupyml.decomposition import NMF, LatentDirichletAllocation, _nndsvd
from nupyml.neighbors import (KNeighborsClassifier, KNeighborsRegressor,
                              NearestCentroid, NearestNeighbors)
from nupyml.svm import NuSVC, SVC, LinearSVC
from nupyml.utils import _sparse as sparse_helpers
from test_sparse_arrays import matrix_warnings_fail

FORMATS = [sp.csr_matrix, sp.csr_array, sp.csc_matrix, sp.coo_array]
METRICS = ["euclidean", "cosine"]


def text(n=300, d=120, classes=5, words=6, seed=0):
    """Rows of unit length with few words; each class prefers some words."""
    rng = np.random.RandomState(seed)
    y = np.arange(n) % classes
    X = np.zeros((n, d))
    for i in range(n):
        own = 10 * y[i] + rng.randint(10, size=words // 2)
        X[i, np.r_[own, rng.randint(d, size=words - words // 2)]] = rng.rand(words) + 0.5
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X, np.array([f"class {c}" for c in y])


def in_pieces(X):
    """``X`` as CSR with each value split into two entries, the columns in reverse order."""
    parts = sp.csr_array(X)
    row = np.repeat(np.arange(X.shape[0]), np.diff(parts.indptr))
    order = np.lexsort((-parts.indices, row))
    indices = parts.indices[order]
    out = sp.csr_array((np.repeat(parts.data[order], 2) * np.tile([0.25, 0.75], len(row)),
                        np.repeat(indices, 2), 2 * parts.indptr), shape=X.shape)
    assert not out.has_canonical_format and (abs(out - parts) > 1e-15).nnz == 0
    return out


def nearest(X, Q, metric, k):
    """Sort all distances; equal ones stay in the order of the rows."""
    D = cdist(Q, X, metric)
    idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(D, idx, axis=1), idx


# -- nearest neighbours --------------------------------------------------------

@pytest.mark.parametrize("to_sparse", FORMATS)
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("k", [1, 4])
def test_neighbours_of_a_sparse_matrix_equal_a_sort_of_all_distances(k, metric, to_sparse):
    X, _ = text()
    Q, _ = text(n=40, seed=1)
    X *= np.linspace(0.5, 3, len(X))[:, None]       # rows of different length
    Q *= np.linspace(2, 0.7, len(Q))[:, None]
    dist, idx = nearest(X, Q, metric, k)
    model = NearestNeighbors(n_neighbors=k, metric=metric).fit(to_sparse(X))
    for query in (to_sparse(Q), Q):
        got_dist, got_idx = model.kneighbors(query)
        assert got_dist.shape == got_idx.shape == (40, k)
        np.testing.assert_array_equal(got_idx, idx)
        np.testing.assert_allclose(got_dist, dist, atol=1e-12)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", METRICS)
def test_neighbour_models_equal_scikit_learn(metric, weights):
    X, y = text()
    Q, _ = text(n=80, seed=1)
    Q[:5] = X[:5]                           # an exact match takes all the weight
    arguments = {"n_neighbors": 7, "weights": weights, "metric": metric}
    target = X @ np.arange(X.shape[1])
    theirs = sk_neighbors.KNeighborsClassifier(algorithm="brute", **arguments).fit(X, y)
    their_reg = sk_neighbors.KNeighborsRegressor(algorithm="brute", **arguments).fit(X, target)
    for data, query in ((sp.csr_array(X), sp.csr_array(Q)), (X, Q), (X, sp.csr_array(Q))):
        ours = KNeighborsClassifier(**arguments).fit(data, y)
        np.testing.assert_allclose(ours.predict_proba(query), theirs.predict_proba(Q),
                                   atol=1e-6)
        np.testing.assert_array_equal(ours.predict(query), theirs.predict(Q))
        reg = KNeighborsRegressor(**arguments).fit(data, target)
        np.testing.assert_allclose(reg.predict(query), their_reg.predict(Q), rtol=1e-6)


@pytest.mark.parametrize("metric", METRICS)
def test_equal_rows_are_in_the_order_of_the_training_data(metric):
    X = np.eye(3)[[0, 1, 0, 1, 0, 0, 2]]
    model = NearestNeighbors(metric=metric).fit(sp.csr_array(X))
    dist, idx = model.kneighbors(sp.csr_array([[2.0, 0.0, 0.0]]), n_neighbors=6)
    np.testing.assert_array_equal(idx, [[0, 2, 4, 5, 1, 3]])
    near, far = (1.0, np.sqrt(5)) if metric == "euclidean" else (0.0, 1.0)
    np.testing.assert_allclose(dist, [[near] * 4 + [far] * 2], atol=1e-15)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_a_row_of_zeros_is_at_cosine_distance_one(to_input):
    X = np.array([[1.0, 0, 0], [0, 0, 0], [0, 2, 0], [0, 0, 0]])
    model = NearestNeighbors(n_neighbors=4, metric="cosine").fit(to_input(X))
    dist, idx = model.kneighbors(to_input(np.zeros((1, 3))))
    np.testing.assert_array_equal(dist, np.ones((1, 4)))
    np.testing.assert_array_equal(idx, [[0, 1, 2, 3]])
    dist, idx = model.kneighbors(to_input(np.array([[0, 3.0, 0]])))
    np.testing.assert_array_equal(dist, [[0, 1, 1, 1]])
    np.testing.assert_array_equal(idx, [[2, 0, 1, 3]])
    theirs = sk_neighbors.NearestNeighbors(metric="cosine").fit(X)
    np.testing.assert_array_equal(theirs.kneighbors(np.zeros((1, 3)), 4)[0], np.ones((1, 4)))


def test_a_cosine_distance_is_never_negative():
    X, _ = text()
    products = np.sum(X * X, axis=1)
    assert products.max() > 1               # rounding, for a row and itself
    dist, _ = NearestNeighbors(metric="cosine").fit(sp.csr_array(X)).kneighbors(sp.csr_array(X))
    assert dist.min() == 0


def test_a_row_of_zeros_in_the_euclidean_metric():
    X = np.array([[3.0, 4.0], [0, 0], [1, 0]])
    model = NearestNeighbors(n_neighbors=3).fit(sp.csr_array(X))
    dist, idx = model.kneighbors(sp.csr_array((1, 2)))
    np.testing.assert_array_equal(dist, [[0, 1, 5]])
    np.testing.assert_array_equal(idx, [[1, 2, 0]])


def test_distance_of_almost_equal_rows_is_not_rounding():
    X = np.array([[1000.0, 1.0, 0.0], [1000.0, 1.0 + 1e-6, 0.0], [0.0, 0.0, 5.0]])
    dist, idx = NearestNeighbors(n_neighbors=2).fit(sp.csr_array(X)).kneighbors(
        sp.csr_array(X[:1]))
    np.testing.assert_array_equal(idx, [[0, 1]])
    np.testing.assert_allclose(dist, [[0.0, 1e-6]], rtol=1e-9)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_neighbours_of_the_training_data_leave_out_the_point_itself(to_input, metric):
    X = np.array([[1.0, 0], [1, 0], [1, 0], [0, 1], [0, 1]])
    model = NearestNeighbors(n_neighbors=1, metric=metric).fit(to_input(X))
    dist, idx = model.kneighbors()
    assert idx.shape == (5, 1)
    assert (idx[:, 0] != np.arange(5)).all()
    np.testing.assert_allclose(dist, 0, atol=1e-15)
    np.testing.assert_array_equal(X[idx[:, 0]], X)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_radius_neighbours_equal_all_distances(to_input, metric):
    X, _ = text(n=60)
    Q, _ = text(n=10, seed=1)
    D = cdist(Q, X, metric)
    radius = float(np.quantile(D, 0.2))
    model = NearestNeighbors(radius=radius, metric=metric).fit(to_input(X))
    found = model.radius_neighbors(to_input(Q))
    assert len(found) == 10
    for row, got in zip(D, found):
        np.testing.assert_array_equal(np.sort(got), np.flatnonzero(row <= radius))
    itself = model.radius_neighbors()
    assert all(i in row for i, row in enumerate(itself))


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_more_neighbours_than_rows_raise(to_input):
    X = to_input(np.eye(3))
    y = [0, 1, 1]
    assert KNeighborsClassifier(n_neighbors=3).fit(X, y).predict(X).tolist() == [1, 1, 1]
    for model in (KNeighborsClassifier(n_neighbors=4), KNeighborsRegressor(n_neighbors=4)):
        with pytest.raises(ValueError, match="n_neighbors = 4, n_samples_fit = 3"):
            model.fit(X, y).predict(X)
    model = NearestNeighbors(n_neighbors=3).fit(X)
    with pytest.raises(ValueError, match="n_neighbors = 4"):
        model.kneighbors()


@pytest.mark.parametrize("cls", [KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors])
def test_an_unknown_metric_raises(cls):
    with pytest.raises(ValueError, match="Unknown metric: 'manhattan'"):
        cls(metric="manhattan").fit(np.eye(6), np.arange(6))


def test_the_block_size_changes_no_result(monkeypatch):
    X, y = text()
    Q = sp.csr_array(np.vstack([X[:30], np.zeros((2, X.shape[1]))]))
    models = [KNeighborsClassifier(), KNeighborsClassifier(metric="cosine"),
              NearestCentroid(metric="cityblock")]
    expected = [m.fit(sp.csr_array(X), y).predict(Q) for m in models]
    tree = KNeighborsClassifier().fit(X, y)
    monkeypatch.setattr(sparse_helpers, "BLOCK_ENTRIES", 700)
    for model, want in zip(models, expected):
        np.testing.assert_array_equal(model.predict(Q), want)
    np.testing.assert_array_equal(tree.predict(Q[:30]), tree.predict(X[:30]))


def test_the_input_matrix_does_not_change():
    X = sp.csr_matrix((np.array([1.0, 2.0, 3.0, 0.0]), np.array([2, 0, 2, 1]),
                       np.array([0, 3, 4])), shape=(2, 3))       # not in order, a duplicate
    before = X.data.copy(), X.indices.copy(), X.indptr.copy()
    y = [0, 1]
    for model in (KNeighborsClassifier(n_neighbors=1), NearestCentroid(),
                  LinearSVC(), NMF(random_state=0),
                  LatentDirichletAllocation(2, max_iter=2)):
        model.fit(X, y)
        for array, old in zip((X.data, X.indices, X.indptr), before):
            np.testing.assert_array_equal(array, old)
    dense = NearestCentroid(shrink_threshold=0.1).fit(X.toarray(), y).centroids_
    np.testing.assert_allclose(NearestCentroid(shrink_threshold=0.1).fit(X, y).centroids_, dense)


@pytest.mark.parametrize("model", [
    KNeighborsClassifier(), KNeighborsClassifier(metric="cosine"), NearestCentroid(),
    NearestCentroid(metric="cosine"), NearestCentroid(metric="cityblock"),
    LinearSVC(), LinearSVC(loss="squared_hinge"), NMF(3, max_iter=30, random_state=0),
    LatentDirichletAllocation(3, max_iter=2, random_state=0)], ids=repr)
def test_duplicate_entries_are_added(model):
    X, y = text(n=60)
    plain, split = (copy.deepcopy(model).fit(data, y) for data in (sp.csr_array(X), in_pieces(X)))
    Q = text(n=30, seed=1)[0]
    for got, a, b in zip(results(split, in_pieces(Q)), results(plain, sp.csr_array(Q)),
                         results(plain, in_pieces(Q)), strict=True):
        if got.dtype.kind == "f":
            np.testing.assert_allclose(got, a, atol=1e-9)
            np.testing.assert_allclose(b, a, atol=1e-9)
        else:
            np.testing.assert_array_equal(got, a)
            np.testing.assert_array_equal(b, a)


@pytest.mark.parametrize("model", [
    NearestCentroid(), NearestCentroid(metric="cosine"), NearestCentroid(metric="cityblock"),
    LinearSVC(), NMF(3, random_state=0),
    LatentDirichletAllocation(3, max_iter=2, random_state=0)], ids=repr)
@pytest.mark.parametrize("width", [119, 121])
def test_a_query_with_another_number_of_columns_raises(model, width):
    X, y = text(n=60)
    model = copy.deepcopy(model).fit(sp.csr_array(X), y)
    query = getattr(model, "predict" if hasattr(model, "predict") else "transform")
    with pytest.raises(ValueError, match=f"X has {width} features, .* with 120"):
        query(sp.csr_array(np.eye(3, width)))


@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("to_sparse", [sp.csr_matrix, sp.csr_array])
@pytest.mark.parametrize("model", [
    KNeighborsClassifier(), KNeighborsRegressor(metric="cosine"), NearestNeighbors(),
    NearestCentroid(), NearestCentroid(metric="cityblock", shrink_threshold=0.1),
    LinearSVC(), LinearSVC(loss="squared_hinge"), NMF(3, max_iter=30, random_state=0),
    NMF(3, max_iter=30, init="nndsvd", random_state=0),
    LatentDirichletAllocation(3, max_iter=2, random_state=0)], ids=repr)
def test_the_sparse_type_and_the_index_width_change_no_result(model, to_sparse, index, width):
    X, y = text(n=60)
    y = np.unique(y, return_inverse=True)[1]
    plain = sp.csr_array(X)
    expected = results(copy.deepcopy(model).fit(plain, y), plain)
    given = to_sparse(plain)
    given.indices, given.indptr = given.indices.astype(index), given.indptr.astype(index)
    with matrix_warnings_fail():
        fitted = copy.deepcopy(model).fit(given, y)
        got = results(fitted, given)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert given.indices.dtype == index
    assert not any(isinstance(v, sp.spmatrix) for k, v in vars(fitted).items() if k != "_X")


# -- nearest centroid ------------------------------------------------------------

@pytest.mark.parametrize("shrink", [None, 0.5])
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "cityblock"])
def test_nearest_centroid_equals_the_dense_distances(metric, shrink):
    X, y = text()
    Q, _ = text(n=90, seed=2)
    dense = NearestCentroid(metric=metric, shrink_threshold=shrink).fit(X, y)
    sparse = NearestCentroid(metric=metric, shrink_threshold=shrink).fit(sp.csr_array(X), y)
    np.testing.assert_allclose(sparse.centroids_, dense.centroids_, atol=1e-14)
    if shrink is None:
        means = [X[y == c].mean(axis=0) for c in np.unique(y)]
        np.testing.assert_allclose(sparse.centroids_, means, atol=1e-14)
    expected = np.unique(y)[np.argmin(cdist(Q, dense.centroids_, metric), axis=1)]
    for model in (dense, sparse):
        for query in (Q, sp.csr_array(Q)):
            np.testing.assert_array_equal(model.predict(query), expected)


def test_the_length_of_a_centroid_does_not_change_the_cosine():
    X, y = np.array([[1.0, 0], [0, 1], [1, 0.2]]), ["wide", "wide", "narrow"]
    # cosines of 0.970 and 0.942, but the product with "narrow" is larger
    query = np.array([[1.0, 0.6]])
    for to_input in (np.asarray, sp.csr_array):
        model = NearestCentroid(metric="cosine").fit(to_input(X), y)
        assert model.predict(to_input(query)).tolist() == ["wide"]


def test_nearest_centroid_equals_scikit_learn():
    X, y = text()
    theirs = sk_neighbors.NearestCentroid().fit(X, y)
    ours = NearestCentroid().fit(sp.csr_matrix(X), y)
    np.testing.assert_allclose(ours.centroids_, theirs.centroids_, atol=1e-14)
    np.testing.assert_array_equal(ours.predict(sp.csr_matrix(X)), theirs.predict(X))


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_a_centroid_of_zeros_does_not_take_each_row(to_input):
    X = to_input(np.array([[0.0, 0], [1, 0], [0, 1]]))
    model = NearestCentroid(metric="cosine").fit(X, ["none", "x", "y"])
    assert model.predict(X).tolist() == ["none", "x", "y"]


def test_nearest_centroid_names_the_metrics_of_a_sparse_matrix():
    X = sp.csr_array(np.eye(3))
    with pytest.raises(ValueError, match="'chebyshev' needs a dense X"):
        NearestCentroid(metric="chebyshev").fit(X, [0, 1, 1])
    model = NearestCentroid(metric="chebyshev").fit(np.eye(3), [0, 1, 1])
    with pytest.raises(ValueError, match="'chebyshev' needs a dense X"):
        model.predict(X)


# -- linear support vector classifier ----------------------------------------------

def objective(model, X, signs, squared):
    """The primal objective of each one-vs-rest problem."""
    loss = np.maximum(0, 1 - signs * (X @ model.coef_.T + model.intercept_))
    loss = loss ** 2 if squared else loss
    size = (model.coef_ ** 2).sum(axis=1) + np.ravel(model.intercept_) ** 2
    return 0.5 * size + model.C * loss.sum(axis=0)


@pytest.fixture(params=["few columns", "many columns"])
def width(request, monkeypatch):
    """Send each CSR matrix to the Newton steps, or to coordinate descent."""
    monkeypatch.setattr(nupyml.svm, "FEW_COLUMNS", 10**9 if request.param == "few columns" else 0)
    return request.param


@pytest.fixture
def descent(monkeypatch):
    monkeypatch.setattr(nupyml.svm, "FEW_COLUMNS", 0)


@pytest.mark.parametrize("C", [0.1, 1.0, 20.0])
@pytest.mark.parametrize("classes", [2, 5])
@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
def test_linear_svc_equals_scikit_learn(loss, classes, C, width):
    X, y = text(classes=classes)
    labels = np.unique(y)
    signs = np.where(y[:, None] == (labels[1:] if classes == 2 else labels), 1, -1)
    theirs = sk_svm.LinearSVC(loss=loss, C=C, tol=1e-9, max_iter=10**6).fit(X, y)
    best = objective(theirs, X, signs, loss == "squared_hinge")
    for data in (X, sp.csr_array(X), sp.csr_matrix(X)):
        ours = LinearSVC(loss=loss, C=C).fit(data, y)
        assert ours.coef_.shape == theirs.coef_.shape
        got = objective(ours, X, signs, loss == "squared_hinge")
        assert (got <= best * (1 + 1e-5)).all()
        np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=0.02)
        np.testing.assert_array_equal(ours.predict(data), theirs.predict(X))
        np.testing.assert_allclose(ours.decision_function(sp.csr_array(X)),
                                   ours.decision_function(X), atol=1e-12)


def test_linear_svc_solves_with_equal_and_empty_rows(width):
    X, y = text(n=60)
    X, y = np.vstack([X, X, np.zeros((5, X.shape[1]))]), np.r_[y, y, y[:5]]
    theirs = sk_svm.LinearSVC(loss="hinge", tol=1e-9, max_iter=10**6).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ours = LinearSVC().fit(sp.csr_array(X), y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-3)
    np.testing.assert_allclose(ours.intercept_, theirs.intercept_, atol=1e-3)


def test_linear_svc_warns_when_it_stops_early_on_a_sparse_matrix(width):
    X, y = text()
    with pytest.warns(UserWarning, match="LinearSVC, class class 0: the solver stopped"):
        model = LinearSVC(max_iter=2).fit(sp.csr_array(X), y)
    assert model.n_iter_ == 2


def test_the_free_variables_are_solved_exactly(descent):
    """Coordinate descent alone needs hundreds of passes for this problem."""
    X, y = text(n=400, classes=2, words=12)
    signs = np.where(y[:, None] == "class 1", 1, -1)
    ours = LinearSVC(C=20).fit(sp.csr_array(X), y)
    assert ours.n_iter_ < 60
    # the dense fit uses another method, and is checked against scikit-learn
    best = objective(LinearSVC(C=20, tol=1e-7).fit(X, y), X, signs, False)
    np.testing.assert_allclose(objective(ours, X, signs, False), best, rtol=1e-6)


@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
@pytest.mark.parametrize("load", [load_breast_cancer, load_wine], ids=["cancer", "wine"])
def test_linear_svc_on_raw_features_with_few_columns(load, loss):
    """The columns differ in size by 10,000 times, too much for coordinate descent."""
    X, y = load(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ours = LinearSVC(loss=loss).fit(sp.csr_array(X), y)
    assert (ours.predict(sp.csr_array(X)) == y).mean() > 0.95
    signs = np.where(y[:, None] == (1 if len(ours.classes_) == 2 else ours.classes_), 1, -1)
    theirs = sk_svm.LinearSVC(loss=loss, tol=1e-6, max_iter=10**5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # theirs can stop at max_iter
        theirs.fit(X, y)
    squared = loss == "squared_hinge"
    assert (objective(ours, X, signs, squared)
            <= objective(theirs, X, signs, squared) * (1 + 1e-5)).all()


def test_the_width_selects_the_solver(monkeypatch):
    used = []
    solver = nupyml.svm._sparse_linear_svm
    monkeypatch.setattr(nupyml.svm, "_sparse_linear_svm",
                        lambda X, *args: used.append(X.shape[1]) or solver(X, *args))
    few = nupyml.svm.FEW_COLUMNS
    X, y = text(n=60)
    for d in (few, few + 1):
        LinearSVC().fit(sp.csr_array(np.hstack([X, np.zeros((60, d - 120))])), y)
    assert used == [few + 1]


@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
def test_linear_svc_with_no_steps_is_the_zero_model(loss, width):
    X, y = text(n=60)
    with pytest.warns(UserWarning, match="stopped after 0 steps"):
        model = LinearSVC(max_iter=0, loss=loss).fit(sp.csr_array(X), y)
    np.testing.assert_array_equal(model.coef_, np.zeros((5, 120)))
    np.testing.assert_array_equal(model.intercept_, np.zeros(5))


def test_linear_svc_refuses_an_unknown_loss():
    with pytest.raises(ValueError, match="loss must be"):
        LinearSVC(loss="log").fit(np.eye(2), [0, 1])


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
def test_linear_svc_gives_the_one_class(loss, to_input):
    X, _ = text(n=20)
    model = LinearSVC(loss=loss).fit(to_input(X), ["only"] * 20)
    assert model.predict(to_input(-9 * X)).tolist() == ["only"] * 20
    assert model.predict(to_input(X)).tolist() == ["only"] * 20


@pytest.mark.parametrize("cls", [SVC, NuSVC])
def test_kernel_svms_give_the_one_class(cls):
    X, _ = text(n=20)
    assert cls().fit(X, ["only"] * 20).predict(X).tolist() == ["only"] * 20


# -- non-negative matrix factorisation -----------------------------------------------

@pytest.mark.parametrize("init", ["random", "nndsvd"])
def test_nmf_of_a_sparse_matrix_equals_the_dense_fit(init):
    X, _ = text()
    dense, sparse = (NMF(4, max_iter=60, init=init, random_state=0) for _ in range(2))
    W, W_sparse = dense.fit_transform(X), sparse.fit_transform(sp.csr_matrix(X))
    np.testing.assert_allclose(W_sparse, W, atol=1e-8)
    np.testing.assert_allclose(sparse.components_, dense.components_, atol=1e-8)
    assert sparse.n_iter_ == dense.n_iter_
    error = np.linalg.norm(X - W_sparse @ sparse.components_)
    np.testing.assert_allclose(sparse.reconstruction_err_, error, rtol=1e-10)
    np.testing.assert_allclose(sparse.transform(sp.csr_array(X)), dense.transform(X), atol=1e-8)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
@pytest.mark.parametrize("k", [1, 4, 30])
def test_nndsvd_start_equals_scikit_learn(k, to_input, monkeypatch):
    def exact_svd(X, k, random_state):
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        return U[:, :k], S[:k], Vt[:k]

    monkeypatch.setattr(sk_nmf, "_randomized_svd", exact_svd)   # theirs is approximate
    X, _ = text(n=30)
    W, H = _nndsvd(to_input(X), k, np.random.RandomState(0))
    W_sk, H_sk = sk_nmf._initialize_nmf(X, k, init="nndsvd", random_state=0)
    np.testing.assert_allclose(W, W_sk, atol=2e-6)      # they cut at 1e-6
    np.testing.assert_allclose(H, H_sk, atol=2e-6)


def test_nndsvd_does_not_depend_on_the_seed_and_checks_its_input():
    X, _ = text(n=30)
    a, b = (NMF(3, init="nndsvd", random_state=s).fit(sp.csr_array(X)) for s in (0, 1))
    np.testing.assert_allclose(a.components_, b.components_, atol=1e-9)
    with pytest.raises(ValueError, match="n_components <= .* = 30, got 31"):
        NMF(31, init="nndsvd").fit(X)
    with pytest.raises(ValueError, match="init must be"):
        NMF(init="svd").fit(X)
    with pytest.raises(ValueError, match="non-negative"):
        NMF().fit(sp.csr_array(-X))


def test_nndsvd_of_a_matrix_of_lower_rank_is_finite():
    X = np.outer(np.arange(1.0, 6), np.arange(1.0, 5))
    model = NMF(3, init="nndsvd").fit(X)
    assert np.isfinite(model.components_).all()
    assert model.reconstruction_err_ < 1e-6 * np.linalg.norm(X)


def test_nndsvd_skips_a_pair_with_no_shared_sign(monkeypatch):
    X = np.diag([2.0, 0.0])         # the pairs of a zero singular value have any sign
    monkeypatch.setattr(np.linalg, "svd", lambda X, full_matrices: (
        np.eye(2), np.array([2.0, 0.0]), np.diag([1.0, -1.0])))
    W, H = _nndsvd(X, 2, None)
    np.testing.assert_allclose(W @ H, X, atol=1e-15)
    np.testing.assert_array_equal(W[:, 1], 0)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
@pytest.mark.parametrize("init", ["random", "nndsvd"])
def test_nmf_of_a_matrix_of_zeros(init, to_input):
    model = NMF(3, init=init, random_state=0).fit(to_input(np.zeros((8, 6))))
    assert model.reconstruction_err_ == 0
    np.testing.assert_array_equal(model.components_, np.zeros((3, 6)))
    stored = sp.csr_array(np.eye(8, 6))
    stored.data[:] = 0
    assert NMF(3, init=init, random_state=0).fit(stored).reconstruction_err_ == 0


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_array])
def test_nmf_transform_of_no_rows(to_input):
    X, _ = text(n=30)
    model = NMF(3, random_state=0).fit(to_input(X))
    assert model.transform(to_input(X[:0])).shape == (0, 3)


def test_nmf_adds_duplicate_entries_before_it_checks_the_sign():
    split = sp.csr_array((np.array([3.0, -1, 1]), np.array([0, 0, 1]), np.array([0, 2, 3])))
    plain = sp.csr_array(np.diag([2.0, 1]))
    fits = [NMF(1, random_state=0).fit(X) for X in (split, plain)]
    np.testing.assert_allclose(fits[0].components_, fits[1].components_)


def test_nmf_gives_an_empty_row_no_weight():
    X, _ = text(n=30)
    model = NMF(3, random_state=0).fit(sp.csr_array(X))
    np.testing.assert_array_equal(model.transform(sp.csr_array((2, X.shape[1]))), np.zeros((2, 3)))


# -- topics ---------------------------------------------------------------------------

def counts(n=80, d=50, seed=0):
    rng = np.random.RandomState(seed)
    X = np.zeros((n, d))
    for i in range(n):
        np.add.at(X[i], rng.randint(25, size=rng.randint(4, 30)) + 25 * (i % 2), 1)
    return X


def test_topics_of_a_sparse_matrix_equal_the_dense_fit():
    X = counts()
    X[7] = 0
    dense, sparse = (LatentDirichletAllocation(3, max_iter=8, random_state=0) for _ in range(2))
    dense.fit(X)
    sparse.fit(sp.csr_matrix(X))
    np.testing.assert_allclose(sparse.components_, dense.components_, rtol=1e-8)
    np.testing.assert_allclose(sparse.transform(sp.csr_array(X)), dense.transform(X), atol=1e-10)


def test_topic_weights_equal_scikit_learn_for_given_topics():
    X = counts()
    ours = LatentDirichletAllocation(3, max_iter=5, mean_change_tol=1e-9,
                                     max_doc_update_iter=2000, random_state=0)
    ours.fit(sp.csr_array(X))
    theirs = sk_decomposition.LatentDirichletAllocation(
        3, mean_change_tol=1e-9, max_doc_update_iter=2000, max_iter=1).fit(X)
    theirs.components_ = ours.components_
    theirs.exp_dirichlet_component_ = np.exp(ours._dirichlet_expectation(ours.components_))
    X = np.vstack([X, np.zeros(X.shape[1])])
    np.testing.assert_allclose(ours.transform(sp.csr_array(X)), theirs.transform(X), atol=1e-6)
    np.testing.assert_allclose(ours.transform(X), theirs.transform(X), atol=1e-6)


# -- width, memory and saved models ------------------------------------------------------

def wide(n=5000, d=200_000, words=10, seed=0):
    """8 GB as a dense array of float64."""
    rng = np.random.RandomState(seed)
    y = rng.randint(4, size=n)
    columns = np.where(rng.rand(n, words) < 0.5, 50 * y[:, None] + rng.randint(50, size=(n, words)),
                       rng.randint(200, d, size=(n, words)))
    X = sp.csr_matrix((np.ones(n * words), columns.ravel(), np.arange(0, n * words + 1, words)),
                      shape=(n, d))
    X.sum_duplicates()
    return X, y


@pytest.mark.parametrize("model", [
    KNeighborsClassifier(), KNeighborsClassifier(metric="cosine"),
    NearestCentroid(), NearestCentroid(metric="cosine"), NearestCentroid(metric="cityblock"),
    LinearSVC(), LinearSVC(loss="squared_hinge"),
    NMF(3, max_iter=20, random_state=0), NMF(3, max_iter=20, init="nndsvd"),
    LatentDirichletAllocation(3, max_iter=2, random_state=0)], ids=repr)
def test_memory_grows_with_the_stored_values(model):
    X, y = wide()
    tracemalloc.start()
    try:
        model = copy.deepcopy(model).fit(X, y)
        if hasattr(model, "predict"):
            assert (model.predict(X[:500]) == y[:500]).mean() > 0.8
        else:
            assert np.isfinite(model.transform(X[:500])).all()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 250e6


NEW_STATE = [           # what a model of an older version does not have
    (KNeighborsClassifier(), {"metric"}), (KNeighborsRegressor(), {"metric"}),
    (NearestNeighbors(), {"metric"}), (NearestCentroid(), {"_sizes"}),
    (LinearSVC(), {"loss"}), (NMF(3, random_state=0), {"init"}),
    (LatentDirichletAllocation(3, max_iter=2, random_state=0), {"_word_weights"}),
]


def results(model, X):
    return [np.asarray(getattr(model, name)(X)) for name in
            ("predict", "predict_proba", "decision_function", "transform", "kneighbors")
            if hasattr(model, name)]


@pytest.mark.parametrize("model,new", NEW_STATE, ids=lambda v: type(v).__name__)
def test_a_model_of_an_older_version_works(model, new, tmp_path):
    X, y = text(n=60)
    y = np.unique(y, return_inverse=True)[1]
    model = copy.deepcopy(model).fit(X, y)
    expected = results(model, X)
    assert len(expected) > 0
    old = copy.deepcopy(model)
    for name in new:
        del vars(old)[name]
    nupyml.save(old, tmp_path / "old.npz")
    for loaded in (pickle.loads(pickle.dumps(old)), nupyml.load(tmp_path / "old.npz")):
        for got, want in zip(results(loaded, X), expected, strict=True):
            np.testing.assert_array_equal(got, want)
        for got, want in zip(results(loaded, sp.csr_array(X)), expected, strict=True):
            np.testing.assert_allclose(got, want, atol=1e-7)
        assert repr(loaded) == repr(model)
        assert loaded.get_params() == model.get_params()
        nupyml.base.clone(loaded).fit(X, y)


@pytest.mark.parametrize("model", [m for m, _ in NEW_STATE] + [
    KNeighborsClassifier(metric="cosine")], ids=lambda m: type(m).__name__)
def test_a_model_of_a_sparse_matrix_can_be_saved(model, tmp_path):
    X, y = text(n=60)
    X, y = sp.csr_matrix(X), np.unique(y, return_inverse=True)[1]
    model = copy.deepcopy(model).fit(X, y)
    nupyml.save(model, tmp_path / "model.npz")
    for loaded in (pickle.loads(pickle.dumps(model)), nupyml.load(tmp_path / "model.npz")):
        for got, want in zip(results(loaded, X), results(model, X), strict=True):
            np.testing.assert_array_equal(got, want)
