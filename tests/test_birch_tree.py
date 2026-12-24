"""The clustering feature tree of Birch."""
import numpy as np
import pytest
import sklearn.cluster as skc

from nupyml.cluster import Birch


def rows_of(node):
    """The nodes of the tree, with their depth."""
    yield node, 0
    for child in node["child"] or []:
        for below, depth in rows_of(child):
            yield below, depth + 1


def sorted_rows(a):
    return a[np.lexsort(a.T[::-1])]


def test_a_tree_computed_by_hand():
    # 0 and 1 make one entry (radius 0.5), as do 10 and 11. The entry at 20 is the
    # third of a node of 2, so the root splits: the farthest pair is 0.5 and 20.
    model = Birch(threshold=0.6, branching_factor=2, n_clusters=None)
    model.fit([[0.0], [10.0], [1.0], [11.0], [20.0]])
    root = model.root_
    assert root["size"] == 2
    np.testing.assert_array_equal(root["n"][:2], [2, 3])
    np.testing.assert_allclose(root["mean"][:2, 0], [0.5, 41 / 3])
    # 10, 11 and 20 about 41 / 3: (121 + 64 + 361) / 9
    np.testing.assert_allclose(root["ss"][:2], [0.5, 546 / 9])
    np.testing.assert_allclose(model.subcluster_centers_[:, 0], [0.5, 10.5, 20])
    np.testing.assert_array_equal(model.subcluster_counts_, [2, 2, 1])
    np.testing.assert_array_equal(model.labels_, [0, 1, 0, 1, 2])


def test_the_radius_of_the_merged_entry_decides():
    # 0 and 2 have radius 1. With 3 the radius is sqrt(14 / 9) = 1.247, although
    # 3 is 2 from the mean of the entry.
    X = [[0.0], [2.0], [3.0]]
    assert len(Birch(threshold=1.25, n_clusters=None).fit(X).subcluster_centers_) == 1
    assert len(Birch(threshold=1.24, n_clusters=None).fit(X).subcluster_centers_) == 2


@pytest.mark.parametrize("threshold, branching_factor", [
    (0.5, 50), (0.5, 3), (0.2, 5), (1.0, 2), (1e-9, 4)])
def test_sub_clusters_are_those_of_scikit_learn(threshold, branching_factor):
    X = np.random.default_rng(0).normal(size=(600, 3)) * 2
    ours = Birch(threshold, branching_factor, n_clusters=None).fit(X)
    theirs = skc.Birch(threshold=threshold, branching_factor=branching_factor,
                       n_clusters=None).fit(X)
    np.testing.assert_allclose(sorted_rows(ours.subcluster_centers_),
                               sorted_rows(theirs.subcluster_centers_), atol=1e-8)


def test_each_node_keeps_the_bounds_and_sums_its_rows():
    X = np.random.default_rng(1).normal(size=(500, 2))
    model = Birch(threshold=0.1, branching_factor=4, n_clusters=None).fit(X)
    nodes = list(rows_of(model.root_))
    assert all(1 <= node["size"] <= 4 for node, _ in nodes)
    assert len({depth for node, depth in nodes if node["child"] is None}) == 1
    root = model.root_
    n, mean = root["n"][:root["size"]], root["mean"][:root["size"]]
    assert n.sum() == 500
    np.testing.assert_allclose(n @ mean / 500, X.mean(axis=0))
    between = n @ ((mean - X.mean(axis=0)) ** 2).sum(axis=1)
    np.testing.assert_allclose(root["ss"][:root["size"]].sum() + between,
                               ((X - X.mean(axis=0)) ** 2).sum())


def test_rows_far_from_0_give_the_same_tree():
    X = np.random.default_rng(2).normal(size=(400, 3))
    near = Birch(threshold=0.7, branching_factor=5).fit(X)
    far = Birch(threshold=0.7, branching_factor=5).fit(X + 1e8)
    np.testing.assert_array_equal(far.labels_, near.labels_)
    np.testing.assert_allclose(far.subcluster_centers_ - 1e8, near.subcluster_centers_,
                               atol=1e-6)


def test_partial_fit_goes_on_with_the_tree():
    X = np.random.default_rng(3).normal(size=(300, 2))
    whole = Birch(threshold=0.3, branching_factor=4).fit(X)
    parts = Birch(threshold=0.3, branching_factor=4)
    for part in np.split(X, [1, 90, 200]):
        parts.partial_fit(part)
    np.testing.assert_array_equal(parts.subcluster_centers_, whole.subcluster_centers_)
    np.testing.assert_array_equal(parts.subcluster_counts_, whole.subcluster_counts_)
    np.testing.assert_array_equal(parts.labels_, whole.labels_[200:])
    with pytest.raises(ValueError, match="3 features"):
        parts.partial_fit(np.zeros((2, 3)))


def test_fit_starts_a_new_tree():
    X = np.random.default_rng(5).normal(size=(80, 2))
    model = Birch(threshold=0.3).fit(X).fit(X[:30])
    assert model.subcluster_counts_.sum() == 30


def test_equal_rows_are_one_entry_at_threshold_0():
    model = Birch(threshold=0, branching_factor=2, n_clusters=None)
    model.fit([[1.1], [2.2], [1.1], [3.3], [2.2], [1.1]])
    np.testing.assert_array_equal(np.sort(model.subcluster_counts_), [1, 2, 3])


def test_a_very_large_threshold_makes_one_entry():
    X = np.random.default_rng(6).normal(size=(20, 2))
    assert len(Birch(threshold=1e200).fit(X).subcluster_centers_) == 1


def test_no_rows_is_a_ValueError():
    with pytest.raises(ValueError, match="no rows"):
        Birch().fit(np.zeros((0, 2)))


def test_partial_fit_without_rows_groups_again():
    X = np.random.default_rng(7).normal(size=(200, 2))
    model = Birch(n_clusters=None).fit(X)
    labels, n = model.labels_, len(model.subcluster_centers_)
    theirs = skc.Birch(n_clusters=None).fit(X)
    model.set_params(n_clusters=2).partial_fit()
    theirs.set_params(n_clusters=skc.AgglomerativeClustering(2)).partial_fit()
    assert len(np.unique(model.subcluster_labels_)) == len(np.unique(theirs.subcluster_labels_)) == 2
    assert len(model.subcluster_centers_) == n
    np.testing.assert_array_equal(model.labels_, labels)


@pytest.mark.parametrize("branching_factor", [10 ** 12, np.inf])
def test_a_node_takes_only_the_room_that_it_uses(branching_factor):
    model = Birch(threshold=0.1, branching_factor=branching_factor).fit(np.eye(50))
    assert model.root_["size"] == 50 and len(model.root_["mean"]) < 100


def test_one_hot_rows_need_little_memory():
    model = Birch(n_clusters=None).fit(np.eye(600))
    room = sum(node["mean"].nbytes for node, _ in rows_of(model.root_))
    assert room < 100e6


def test_a_model_without_its_tree_predicts_and_asks_for_fit():
    X = np.random.default_rng(4).normal(size=(50, 2))
    model = Birch().fit(X)
    labels = model.labels_
    del model.root_, model.n_features_in_
    np.testing.assert_array_equal(model.predict(X), labels)
    with pytest.raises(ValueError, match="call fit"):
        model.partial_fit(X)


@pytest.mark.parametrize("params", [{"threshold": -1}, {"threshold": np.nan},
                                    {"branching_factor": 1}])
def test_a_wrong_parameter_is_a_ValueError(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        Birch(**params).fit(np.zeros((4, 2)))
