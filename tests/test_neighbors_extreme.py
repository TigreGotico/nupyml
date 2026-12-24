"""Neighbour searches on values whose squares overflow or become 0.

A factor that is a power of two changes no digit, so each model on scaled data
must give what scikit-learn gives on the data before the factor.
"""
import sys
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import neighbors as sk

from nupyml import neighbors as nb

rng = np.random.RandomState(0)
y = np.arange(40) % 3
X = rng.randn(40, 3) + y[:, None]
Q = np.vstack([rng.randn(9, 3), X[:2]])         # two queries equal a training row
t = rng.randn(40)

# about 1e155, 1e200, 1e300 and 1e-200
SCALES = [2.0 ** 515, 2.0 ** 665, 2.0 ** 996, 2.0 ** -665]
INPUTS = [np.asarray, sp.csr_array]


@pytest.fixture(params=SCALES, ids=["1e155", "1e200", "1e300", "1e-200"])
def scale(request):
    return request.param


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_and_regressor(scale, weights):
    ours = nb.KNeighborsClassifier(3, weights=weights).fit(X * scale, y)
    theirs = sk.KNeighborsClassifier(3, weights=weights).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(Q * scale), theirs.predict_proba(Q))
    ours = nb.KNeighborsRegressor(3, weights=weights).fit(X * scale, t)
    theirs = sk.KNeighborsRegressor(3, weights=weights).fit(X, t)
    np.testing.assert_allclose(ours.predict(Q * scale), theirs.predict(Q))


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("to_input", INPUTS)
def test_nearest_neighbors(scale, metric, to_input):
    ours = nb.NearestNeighbors(3, metric=metric).fit(to_input(X * scale))
    theirs = sk.NearestNeighbors(n_neighbors=3, metric=metric).fit(X)
    unit = scale if metric == "euclidean" else 1.0
    for query, reference in ((to_input(Q * scale), Q), (None, None)):
        dist, idx = ours.kneighbors(query)
        want, rows = theirs.kneighbors(reference)
        np.testing.assert_array_equal(idx, rows)
        np.testing.assert_allclose(dist / unit, want, atol=1e-7)


@pytest.mark.parametrize("to_input", INPUTS)
def test_radius_neighbors(scale, to_input):
    ours = nb.NearestNeighbors().fit(to_input(X * scale))
    found = ours.radius_neighbors(to_input(Q * scale), radius=1.5 * scale)
    want = sk.NearestNeighbors().fit(X).radius_neighbors(Q, radius=1.5)[1]
    assert [sorted(i) for i in found] == [sorted(i) for i in want]


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("to_input", INPUTS)
def test_nearest_centroid(scale, metric, to_input):
    ours = nb.NearestCentroid(metric=metric).fit(to_input(X * scale), y)
    centroids = np.array([X[y == c].mean(axis=0) for c in range(3)])
    nearest = sk.NearestNeighbors(n_neighbors=1, metric=metric).fit(centroids)
    np.testing.assert_array_equal(ours.predict(to_input(Q * scale)),
                                  nearest.kneighbors(Q)[1][:, 0])


@pytest.mark.parametrize("to_input", INPUTS)
def test_shrunken_centroids_of_large_values(to_input):
    """The floor of 1e-8 on the spread does not count next to values of 1e200."""
    ours = nb.NearestCentroid(shrink_threshold=0.5).fit(to_input(X * 2.0 ** 665), y)
    unit = nb.NearestCentroid(shrink_threshold=0.5).fit(X, y)
    np.testing.assert_allclose(ours.centroids_ / 2.0 ** 665, unit.centroids_, rtol=1e-6)


def test_radius_classifier(scale):
    ours = nb.RadiusNeighborsClassifier(radius=3.0 * scale).fit(X * scale, y)
    theirs = sk.RadiusNeighborsClassifier(radius=3.0, outlier_label=0).fit(X, y)
    np.testing.assert_array_equal(ours.predict(Q * scale), theirs.predict(Q))


def test_kd_tree(scale):
    dist, idx = nb.KDTree(leaf_size=4).fit(X * scale).query(Q * scale, k=3)
    want, rows = sk.KDTree(X).query(Q, k=3)
    np.testing.assert_array_equal(idx, rows)
    np.testing.assert_allclose(dist / scale, want)


@pytest.mark.parametrize("to_input", INPUTS)
def test_one_large_row_among_small_rows(to_input):
    """One scale factor for all rows would make the small rows equal."""
    train = to_input(np.array([[0.0], [1.0], [2.0], [2.9e200]]))
    dist, idx = nb.NearestNeighbors(3).fit(train).kneighbors(to_input(np.array([[1.1], [3e200]])))
    np.testing.assert_array_equal(idx, [[1, 2, 0], [3, 0, 1]])
    np.testing.assert_allclose(dist, [[0.1, 0.9, 1.1], [1e199, 3e200, 3e200]])
    near = nb.NearestNeighbors().fit(train).radius_neighbors(to_input(np.array([[1.1]])), radius=1.0)
    assert sorted(near[0]) == [1, 2]


def test_small_rows_that_differ_next_to_equal_rows():
    train = np.array([[3e-200], [1e-200], [1e-200], [2e-200]])
    dist, idx = nb.NearestNeighbors(3).fit(train).kneighbors([[1e-200]])
    np.testing.assert_array_equal(idx, [[1, 2, 3]])
    np.testing.assert_allclose(dist, [[0.0, 0.0, 1e-200]], rtol=1e-12)


def test_classes_that_differ_by_a_large_value():
    model = nb.KNeighborsClassifier(n_neighbors=1).fit([[0.0], [2.9e200]], [0, 1])
    assert model.predict([[3e200]]) == [1]


def test_sparse_rows_whose_squares_overflow_next_to_rows_that_do_not():
    """The square of 1.35e154 is infinite and the square of 1.3e154 is not."""
    train, query = sp.csr_array([[0.0], [1.35e154]]), sp.csr_array([[1.3e154]])
    dist, idx = nb.NearestNeighbors(1).fit(train).kneighbors(query)
    assert idx == [[1]]
    np.testing.assert_allclose(dist, [[5e152]])


def test_shrinkage_of_usual_columns_beside_a_column_of_large_values():
    large = rng.randn(40, 1) * 1e200
    want = nb.NearestCentroid(shrink_threshold=0.5).fit(X, y).centroids_
    for to_input in INPUTS:
        table = to_input(np.hstack([X, large]))
        got = nb.NearestCentroid(shrink_threshold=0.5).fit(table, y).centroids_
        np.testing.assert_allclose(got[:, :3], want)


@pytest.mark.parametrize("to_input", INPUTS)
def test_nearest_centroid_of_a_small_row_does_not_depend_on_the_other_rows(to_input):
    model = nb.NearestCentroid().fit([[1e-200], [2e-200], [5.0]], [0, 1, 2])
    assert model.predict(to_input(np.array([[1.9e-200], [1.0]])))[0] == 1


def test_nearest_centroid_of_small_values_beside_a_usual_column():
    model = nb.NearestCentroid().fit([[5.0, 1e-200], [5.0, 2e-200]], [0, 1])
    assert model.predict([[5.0, 1.9e-200]]) == [1]


@pytest.mark.parametrize("to_input", INPUTS)
def test_equal_distances_stay_equal(to_input):
    """Rows of whole numbers at the same distance keep the order of the training data."""
    grid = np.array(np.meshgrid(*[np.arange(-7.0, 8.0)] * 3)).reshape(3, -1).T
    order = np.argsort((grid ** 2).sum(axis=1), kind="stable")[:1419]       # radius 7
    model = nb.NearestNeighbors(1419).fit(to_input(grid * 2.0 ** 665))
    np.testing.assert_array_equal(model.kneighbors(to_input(np.zeros((1, 3))))[1][0], order)


@pytest.mark.parametrize("to_input", INPUTS)
def test_cosine_order_of_equal_rows_does_not_depend_on_a_power_of_two(to_input):
    grid = np.array(np.meshgrid(*[np.arange(-7.0, 8.0)] * 3)).reshape(3, -1).T
    grid = grid[(grid != 0).any(axis=1)]
    orders = [nb.NearestNeighbors(300, metric="cosine").fit(to_input(grid * factor))
              .kneighbors(to_input(grid[:50] * factor))[1] for factor in (1.0, 2.0 ** 665)]
    np.testing.assert_array_equal(*orders)


@pytest.mark.parametrize("to_input", INPUTS)
def test_a_large_query_does_not_change_the_radius_search_of_the_other_rows(to_input):
    """Many distances are the radius but for rounding, so another formula shows."""
    grid = np.array(np.meshgrid(*[np.arange(8)] * 3)).reshape(3, -1).T * 0.1
    model = nb.NearestNeighbors(radius=0.3).fit(to_input(grid))
    alone = model.radius_neighbors(to_input(grid[::3]))
    together = model.radius_neighbors(to_input(np.vstack([grid[::3], np.full((1, 3), 1e200)])))
    assert [list(i) for i in together] == [list(i) for i in alone] + [[]]


@pytest.mark.parametrize("value", [1e200, 1e-200])
def test_an_extreme_query_keeps_the_sparse_cosine_search_of_the_other_rows(value, monkeypatch):
    """Equal directions: the choice of the class depends on the rounding of the formula."""
    grid = np.array(np.meshgrid(*[np.arange(8)] * 3)).reshape(3, -1).T * 0.1
    model = nb.NearestCentroid(metric="cosine").fit(sp.csr_array(grid), np.arange(512) % 7)
    alone = model.predict(sp.csr_array(grid[::3]))
    table = sp.csr_array(np.vstack([grid[::3], [[value, 0.0, 0.0]]]))
    monkeypatch.setattr(sp.csr_array, "toarray", None)      # no dense copy of the queries
    np.testing.assert_array_equal(model.predict(table)[:-1], alone)


@pytest.mark.parametrize("to_input", INPUTS)
def test_a_usual_query_finds_the_nearest_of_large_centroids(to_input):
    model = nb.NearestCentroid().fit(to_input(np.array([[3e200], [1e200]])), [0, 1])
    assert model.predict(to_input(np.array([[1.0]]))) == [1]


def _no_scaled_distances(monkeypatch):
    for name, module in list(sys.modules.items()):
        if name.startswith("nupyml.neighbors") and "distances" in vars(module):
            monkeypatch.setattr(module, "distances", None)


@pytest.mark.parametrize("to_input", INPUTS)
def test_radius_of_zero_on_usual_values_takes_the_usual_search(to_input, monkeypatch):
    _no_scaled_distances(monkeypatch)
    table = to_input(np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]))
    found = nb.NearestNeighbors(radius=0.0).fit(table).radius_neighbors(table)
    assert [sorted(i) for i in found] == [[0, 2], [1], [0, 2]]


def test_radius_classifier_of_zero_on_usual_values_takes_the_usual_search(monkeypatch):
    _no_scaled_distances(monkeypatch)
    model = nb.RadiusNeighborsClassifier(radius=0.0).fit([[1.0], [3.0]], [0, 1])
    assert list(model.predict([[3.0], [1.0]])) == [1, 0]


@pytest.mark.parametrize("to_input", INPUTS)
def test_radius_of_zero_on_small_values_finds_equal_rows_only(to_input):
    table = to_input(np.array([[1e-200], [2e-200], [1e-200]]))
    model = nb.NearestNeighbors(radius=0.0).fit(table)
    assert [sorted(i) for i in model.radius_neighbors(table[:2])] == [[0, 2], [1]]


def test_radius_classifier_of_zero_on_small_values():
    model = nb.RadiusNeighborsClassifier(radius=0.0).fit([[1e-200], [2e-200], [2e-200]],
                                                        [0, 1, 1])
    assert list(model.predict([[1e-200]])) == [0]


@pytest.mark.parametrize("to_input", INPUTS)
def test_radius_search_where_each_query_is_large(to_input):
    model = nb.NearestNeighbors(radius=1.0).fit(to_input(np.array([[0.0], [1.0]])))
    assert [list(i) for i in model.radius_neighbors(to_input(np.array([[1e200]])))] == [[]]


def _peak(run):
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_large_sparse_query_does_not_copy_itself_for_each_training_row():
    model = nb.NearestNeighbors(1).fit(sp.eye_array(20000, 1000, format="csr"))
    query = sp.csr_array(np.full((1, 1000), 1e200))
    assert _peak(lambda: model.kneighbors(query)) < 150e6      # one copy for each row: 480 MB
    assert _peak(lambda: model.radius_neighbors(query, radius=1e160)) < 150e6


def test_a_tiny_radius_cuts_the_rows_of_each_query():
    values = np.arange(6.0)[:, None] * 1e-200
    found = nb.NearestNeighbors(radius=1e-200).fit(values).radius_neighbors()
    assert [sorted(i) for i in found] == [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5]]


@pytest.mark.parametrize("to_input", INPUTS)
def test_a_row_of_zeros_finds_the_nearest_of_small_centroids(to_input):
    model = nb.NearestCentroid().fit(to_input(np.array([[2e-200], [1e-200]])), [0, 1])
    assert model.predict(to_input(np.array([[0.0]]))) == [1]


@pytest.mark.parametrize("factor", [2.0 ** -1023, 2.0 ** -1030, 2.0 ** -1070])
def test_distance_weights_of_the_smallest_floats(factor):
    train, query = np.array([[4.0], [-4.0], [8.0]]), [[0.0]]
    model = nb.KNeighborsClassifier(3, weights="distance").fit(train * factor, [0, 1, 1])
    np.testing.assert_allclose(model.predict_proba(query), [[0.4, 0.6]])


@pytest.mark.parametrize("to_input", INPUTS)
def test_the_radius_argument_can_be_zero(to_input):
    model = nb.NearestNeighbors(radius=1.0).fit(to_input(np.array([[0.0], [0.5]])))
    found = model.radius_neighbors(to_input(np.array([[0.0]])), radius=0.0)
    assert [list(i) for i in found] == [[0]]
