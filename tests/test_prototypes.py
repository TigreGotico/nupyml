"""LVQ, GLVQ and instance selection: hand traces, brute force, reference runs."""
import numpy as np
import pytest
import scipy.optimize
from scipy.spatial.distance import cdist

from nupyml.datasets import load_wine
from nupyml.imbalance import CondensedNearestNeighbour, EditedNearestNeighbours
from nupyml.neighbors import GLVQClassifier, LVQClassifier
from nupyml.utils.estimator_checks import check_estimator


def _wine():
    X, y = load_wine(return_X_y=True)
    return (X - X.mean(0)) / X.std(0), y


def test_lvq1_hand_trace():
    X, y = np.array([[0.0], [2.0], [8.0], [10.0]]), ["a", "a", "b", "b"]
    model = LVQClassifier(learning_rate=0.4, max_iter=1, shuffle=False).fit(X, y)
    # prototypes start at 1 and 9; steps 0.4, 0.3, 0.2, 0.1
    np.testing.assert_allclose(model.prototypes_.ravel(), [1.02, 8.92])
    assert model.predict([[4.9], [5.1]]).tolist() == ["a", "b"]


def test_lvq1_pushes_the_wrong_prototype_away():
    X, y = np.array([[4.0], [-2.0], [8.0], [10.0]]), [0, 0, 1, 1]
    model = LVQClassifier(learning_rate=0.4, max_iter=1, shuffle=False).fit(X[[2, 0, 1, 3]],
                                                                           [1, 0, 0, 1])
    # start 1 and 9. x=8: 9 -> 8.6. x=4: 1 -> 1.9. x=-2: 1.9 -> 1.12. x=10: 8.6 -> 8.74
    np.testing.assert_allclose(model.prototypes_.ravel(), [1.12, 8.74])
    far = LVQClassifier(learning_rate=0.5, max_iter=1, shuffle=False).fit(
        [[8.0], [-6.0], [8.0], [10.0]], [0, 0, 1, 1])
    # x=8 has label 0 and is nearest to the prototype 9 of class 1: 9 -> 9.5
    np.testing.assert_allclose(far.prototypes_[1], 9.5 + (8 - 9.5) * 0.25 + (10 - 9.125) * 0.125)


def test_lvq21_window_hand_trace():
    X = np.array([[4.8], [-2.8], [5.2], [12.8]])
    model = LVQClassifier("lvq2.1", learning_rate=0.4, max_iter=1, window=0.5,
                          init_iter=0, shuffle=False).fit(X, [0, 0, 1, 1])
    # the first three samples are in the window and move both, the last is not
    np.testing.assert_allclose(model.prototypes_.ravel(), [0.0688, 12.8192])
    narrow = LVQClassifier("lvq2.1", window=0.0, max_iter=1, init_iter=0,
                           shuffle=False).fit(X, [0, 0, 1, 1])
    np.testing.assert_allclose(narrow.prototypes_.ravel(), [1.0, 9.0])


def test_lvq3_moves_two_prototypes_of_the_right_class():
    X, y = np.array([[0.0], [2.0], [8.0], [10.0]]), [0, 0, 1, 1]
    model = LVQClassifier("lvq3", prototypes_per_class=2, learning_rate=0.4, max_iter=1,
                          init_iter=0, shuffle=False, random_state=0).fit(X, y)
    np.testing.assert_allclose(np.sort(model.prototypes_.ravel()),
                               [0.06, 1.9224, 8.02, 9.9604])
    plain = LVQClassifier("lvq2.1", prototypes_per_class=2, max_iter=1, init_iter=0,
                          random_state=0).fit(X, y)
    assert sorted(plain.prototypes_.ravel()) == [0, 2, 8, 10]


@pytest.mark.parametrize("variant", ["lvq1", "lvq2.1", "lvq3"])
def test_lvq_on_wine(variant):
    X, y = _wine()
    model = LVQClassifier(variant, prototypes_per_class=2, random_state=0).fit(X, y)
    assert model.score(X, y) > 0.95
    with pytest.raises(ValueError, match="variant"):
        LVQClassifier("lvq4").fit(X, y)


def _cost(theta, X, y, labels, beta):
    W = theta.reshape(len(labels), -1)
    total = 0.0
    for x, c in zip(X, y):
        d = ((W - x) ** 2).sum(1)
        d1, d2 = d[labels == c].min(), d[labels != c].min()
        total += 1 / (1 + np.exp(-beta * (d1 - d2) / (d1 + d2)))
    return total / len(X)


def test_glvq_ends_at_a_minimum_of_the_cost_of_the_paper():
    # two classes: with one wrong prototype the cost is smooth everywhere
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], 30)
    X = np.array([[0, 0], [2, 1]])[y] + rng.normal(size=(60, 2))
    model = GLVQClassifier(max_iter=1000).fit(X, y)
    theta = model.prototypes_.ravel()
    labels = model.prototype_labels_
    np.testing.assert_allclose(model.cost_, _cost(theta, X, y, labels, 2.0))
    np.testing.assert_allclose(scipy.optimize.approx_fprime(theta, _cost, 1e-7, X, y,
                                                            labels, 2.0), 0, atol=2e-4)
    means = np.array([X[y == c].mean(0) for c in range(2)])
    assert model.cost_ < _cost(means.ravel(), X, y, labels, 2.0) - 1e-3


def test_glvq_on_wine_and_reference():
    X, y = _wine()
    model = GLVQClassifier().fit(X, y)
    # sklvq 0.3.0 (sigmoid, beta 2, one prototype a class) gets 175 of 178
    assert (model.predict(X) == y).sum() >= 174
    with pytest.raises(ValueError, match="two classes"):
        GLVQClassifier().fit(X, np.zeros(len(y)))


def test_enn_matches_imbalanced_learn():
    X, y = _wine()
    model = EditedNearestNeighbours()
    kept, _ = model.fit_resample(X, y)
    # imbalanced-learn 0.14.2, sampling_strategy="all", kind_sel="mode"
    removed = [61, 65, 71, 73, 83, 96, 118, 121]
    assert sorted(set(range(178)) - set(model.sample_indices_)) == removed
    assert len(kept) == 170


def test_enn_by_brute_force_with_duplicates():
    X = np.array([[0.0]] * 5 + [[1.0], [5.0], [6.0], [7.0]])
    y = np.array(["a", "b", "b", "b", "b", "a", "a", "a", "a"])
    model = EditedNearestNeighbours(n_neighbors=3)
    model.fit_resample(X, y)
    assert 0 not in model.sample_indices_        # its neighbours are all "b"
    assert set(model.sample_indices_) >= {1, 2, 3, 4, 6, 7, 8}
    assert 5 not in model.sample_indices_
    with pytest.raises(ValueError):
        EditedNearestNeighbours(n_neighbors=9).fit_resample(X, y)


def test_cnn_store_labels_every_sample_right():
    X, y = _wine()
    names = np.array(["w", "u", "v"])[y]
    model = CondensedNearestNeighbour()
    store, labels = model.fit_resample(X, names)
    assert len(store) < 60
    assert np.array_equal(labels[cdist(X, store).argmin(1)], names)
    np.testing.assert_array_equal(store, X[model.sample_indices_])


def test_cnn_hand_case_and_edges():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    model = CondensedNearestNeighbour()
    model.fit_resample(X, [-1, -1, -1, 1, 1])
    assert model.sample_indices_.tolist() == [0, 3]
    model.fit_resample(X, [1] * 5)
    assert model.sample_indices_.tolist() == [0]
    model.fit_resample([[3.0]], [0])
    assert model.sample_indices_.tolist() == [0]


@pytest.mark.parametrize("cls", [LVQClassifier, GLVQClassifier])
def test_check_estimator(cls):
    check_estimator(cls())


def test_enn_sample_is_not_its_own_neighbour_among_duplicates():
    # rows 0 to 2 are equal; a tree may return another of them first
    X = np.array([[0.0], [0.0], [0.0], [9.0], [9.1], [9.2]])
    y = [0, 1, 1, 0, 0, 0]
    model = EditedNearestNeighbours(n_neighbors=1)
    model.fit_resample(X, y)
    found = cdist(X, X)
    np.fill_diagonal(found, np.inf)
    assert 0 not in model.sample_indices_
    assert set(model.sample_indices_) >= {3, 4, 5}


@pytest.mark.parametrize("variant", ["lvq2.1", "lvq3"])
def test_lvq1_passes_run_before_the_window_variants(variant):
    X, y = _wine()
    start = LVQClassifier(max_iter=10, shuffle=False).fit(X, y)
    none = LVQClassifier(variant, max_iter=0, init_iter=10, shuffle=False).fit(X, y)
    np.testing.assert_array_equal(none.prototypes_, start.prototypes_)


@pytest.mark.parametrize("model", [CondensedNearestNeighbour(), EditedNearestNeighbours()],
                         ids=lambda m: type(m).__name__)
def test_fit_stores_the_rows_that_fit_resample_keeps(model):
    X, y = load_wine(return_X_y=True)
    expected = type(model)()
    expected.fit_resample(X, y)
    assert model.fit(X, y) is model
    np.testing.assert_array_equal(model.sample_indices_, expected.sample_indices_)
