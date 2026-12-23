"""KMedoids against the kmedoids package, a full search and the definition of SWAP.

The constants come from the Rust package ``kmedoids`` 0.5.5 of the authors of FastPAM:
``pam(D, k, init="build")`` and ``alternating(D, start)``, on ``randn(60, 3)``.

``alternating`` is not compared where a cluster has two equally central points, as with
seed 1 and 5 medoids. There the package keeps the current medoid, and KMedoids takes the
point with the lower index, so the two searches take different paths.
"""
import itertools

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from nupyml.cluster import KMedoids


def points(seed, n=60, d=3):
    return np.random.RandomState(seed).randn(n, d)


@pytest.mark.parametrize("seed, k, metric, medoids, loss", [
    (0, 3, "euclidean", [4, 17, 58], 73.37984584244639),
    (1, 5, "cityblock", [4, 6, 10, 46, 55], 79.07185667598418),
    (2, 4, "chebyshev", [4, 38, 44, 48], 54.646652583767185),
    (3, 1, "euclidean", [51], 96.10082698857894),
    (4, 6, "cosine", [7, 10, 19, 34, 37, 54], 8.250098657745328),
])
def test_pam_equals_the_kmedoids_package(seed, k, metric, medoids, loss):
    model = KMedoids(k, metric=metric).fit(points(seed))
    assert sorted(model.medoid_indices_) == medoids
    assert model.inertia_ == pytest.approx(loss, rel=1e-12)


@pytest.mark.parametrize("seed, k, medoids", [
    (0, 3, [2, 39, 44]), (2, 4, [7, 13, 20, 26]), (3, 4, [9, 49, 52, 53]),
    (4, 3, [23, 25, 39])])
def test_alternate_equals_the_kmedoids_package(seed, k, medoids):
    model = KMedoids(k, method="alternate", random_state=seed).fit(points(seed))
    assert sorted(model.medoid_indices_) == medoids


def test_alternate_ends_when_each_medoid_is_central():
    for seed in range(10):
        X = points(seed)
        model = KMedoids(5, method="alternate", random_state=seed).fit(X)
        D = cdist(X, X)
        for c, medoid in enumerate(model.medoid_indices_):
            within = D[np.ix_(model.labels_ == c, model.labels_ == c)].sum(axis=1)
            assert D[medoid, model.labels_ == c].sum() == pytest.approx(within.min())


def test_build_by_hand():
    # no swap is allowed: BUILD takes 2 (total distance 12), then 10 (it saves 8)
    X = np.array([[0.0], [1], [2], [3], [10]])
    model = KMedoids(2, max_iter=0).fit(X)
    assert model.medoid_indices_.tolist() == [2, 4]
    assert model.inertia_ == 2 + 1 + 0 + 1 + 0


def test_no_single_swap_lowers_the_cost():
    for seed in range(20):
        X = points(seed, 40, 2)
        D = cdist(X, X)
        medoids = list(KMedoids(4).fit(X).medoid_indices_)
        cost = D[:, medoids].min(axis=1).sum()
        for i, h in itertools.product(range(4), range(40)):
            swapped = medoids[:i] + [h] + medoids[i + 1:]
            assert D[:, swapped].min(axis=1).sum() >= cost - 1e-9


def test_cost_is_near_the_best_of_every_choice():
    exact = 0
    for seed in range(20):
        X = points(seed, 12, 2)
        D = cdist(X, X)
        best = min(D[:, list(c)].min(axis=1).sum() for c in itertools.combinations(range(12), 3))
        cost = KMedoids(3).fit(X).inertia_
        assert best - 1e-9 <= cost <= 1.1 * best
        exact += cost < best + 1e-9
    assert exact >= 15


def test_repeated_points_give_different_medoids():
    X = np.repeat([[0.0], [1.0]], 5, axis=0)
    assert len(set(KMedoids(4).fit(X).medoid_indices_)) == 4


@pytest.mark.parametrize("params", [{"n_clusters": 11}, {"n_clusters": 2, "method": "clara"}])
def test_wrong_parameters_raise(params):
    with pytest.raises(ValueError, match="n_clusters|method"):
        KMedoids(**params).fit(points(0, 10))


def test_a_model_saved_before_the_method_parameter():
    old = KMedoids(3, method="alternate", random_state=0).fit(points(0))
    labels = old.labels_.copy()
    del old.__dict__["method"]
    assert old.get_params()["method"] == "alternate"
    assert (old.fit(points(0)).labels_ == labels).all()
