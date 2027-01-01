"""The xi and DBSCAN cuts of OPTICS."""
import warnings

import numpy as np
import pytest
from sklearn import cluster as skc

from nupyml.cluster import OPTICS


def table(seed):
    """Three groups of different density in the plane, and some rows around them."""
    rng = np.random.default_rng(seed)
    groups = [rng.normal(centre, scale, size=(n, 2)) for centre, scale, n in
              (((0, 0), 0.3, 40), ((6, 0), 1.0, 50), ((3, 7), 0.6, 30))]
    X = np.vstack(groups + [rng.uniform(-4, 11, size=(15, 2))])
    return X[rng.permutation(len(X))]


@pytest.mark.parametrize("params", [
    {}, {"xi": 0.1}, {"xi": 0.01}, {"min_cluster_size": 20},
    {"min_cluster_size": 0.2}, {"predecessor_correction": False}])
@pytest.mark.parametrize("min_samples", [2, 5, 10])
def test_the_xi_cut_is_that_of_scikit_learn_on_the_same_plot(min_samples, params):
    for seed in range(10):
        X = table(seed)
        ours = OPTICS(min_samples=min_samples, **params).fit(X)
        labels, clusters = skc.cluster_optics_xi(
            reachability=ours.reachability_, predecessor=ours.predecessor_,
            ordering=ours.ordering_, min_samples=min_samples, **params)
        np.testing.assert_array_equal(ours.labels_, labels)
        np.testing.assert_array_equal(ours.cluster_hierarchy_, clusters.reshape(-1, 2))


def same_fit(X, **params):
    ours, theirs = OPTICS(**params).fit(X), skc.OPTICS(**params).fit(X)
    np.testing.assert_array_equal(ours.ordering_, theirs.ordering_)
    np.testing.assert_allclose(ours.core_distances_, theirs.core_distances_, atol=1e-12)
    np.testing.assert_allclose(ours.reachability_, theirs.reachability_, atol=1e-12)
    np.testing.assert_array_equal(ours.predecessor_, theirs.predecessor_)
    np.testing.assert_array_equal(ours.labels_, theirs.labels_)
    np.testing.assert_array_equal(ours.cluster_hierarchy_, theirs.cluster_hierarchy_)


@pytest.mark.parametrize("max_eps", [np.inf, 1.5])
@pytest.mark.parametrize("min_samples", [2, 5, 10])
def test_a_whole_fit_is_that_of_scikit_learn(min_samples, max_eps):
    for seed in range(10):
        same_fit(table(seed), min_samples=min_samples, max_eps=max_eps)


def test_ties_of_equal_rows_go_to_the_lowest_row():
    for seed in range(10):
        X = table(seed)
        same_fit(np.repeat(X[::3], 3, axis=0))
        same_fit(np.vstack([X, X[:10]]))


def test_the_dbscan_cut_is_that_of_scikit_learn_on_the_same_plot():
    for seed in range(10):
        ours = OPTICS(cluster_method="dbscan", eps=0.8).fit(table(seed))
        labels = skc.cluster_optics_dbscan(
            reachability=ours.reachability_, core_distances=ours.core_distances_,
            ordering=ours.ordering_, eps=0.8)
        np.testing.assert_array_equal(ours.labels_, labels)
        assert not hasattr(ours, "cluster_hierarchy_")


def test_dbscan_without_eps_cuts_at_the_90th_percentile():
    X = table(0)
    ours = OPTICS(cluster_method="dbscan").fit(X)
    eps = np.percentile(ours.reachability_[np.isfinite(ours.reachability_)], 90)
    same = OPTICS(cluster_method="dbscan", eps=eps).fit(X)
    np.testing.assert_array_equal(ours.labels_, same.labels_)


def test_rows_that_are_equal_and_too_few_rows_give_labels():
    X = np.repeat([[0.0, 0.0], [5.0, 5.0]], 10, axis=0)
    theirs = skc.OPTICS(min_samples=5).fit(X)
    np.testing.assert_array_equal(OPTICS(min_samples=5).fit(X).labels_, theirs.labels_)
    np.testing.assert_array_equal(OPTICS().fit(X[:3]).labels_, [-1, -1, -1])


@pytest.mark.parametrize("params", [
    {"cluster_method": "tree"}, {"xi": 1.5}, {"xi": np.nan}, {"min_cluster_size": 1},
    {"eps": 2.0, "max_eps": 1.0}])
def test_a_wrong_parameter_is_a_ValueError(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        OPTICS(**params).fit(table(0))


@pytest.mark.parametrize("params, named", [
    ({"eps": 1.0}, 'cluster_method="dbscan"'),
    ({"cluster_method": "dbscan", "xi": 0.1}, "xi: no effect"),
    ({"cluster_method": "dbscan", "min_cluster_size": 5}, "min_cluster_size: no effect"),
    ({"cluster_method": "dbscan", "predecessor_correction": False},
     "predecessor_correction: no effect")])
def test_a_parameter_of_the_other_cut_warns(params, named):
    with pytest.warns(UserWarning, match=named):
        OPTICS(**params).fit(table(0))


@pytest.mark.parametrize("params", [{}, {"cluster_method": "dbscan", "eps": 1.0}])
def test_the_parameters_of_the_cut_in_use_do_not_warn(params):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        OPTICS(**params).fit(table(0))
