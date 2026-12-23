"""HDBSCAN against scikit-learn and against the definition of the condensed tree.

Many pairs share one mutual-reachability distance (the core distance of a common
point), so ties are normal. scikit-learn splits a tie in the order of its sort, and a
point at the tie can go either way. ``_by_definition`` removes all links of one
distance at the same time. It uses connected components only and no tree.
"""
import warnings

import numpy as np
import pytest
import sklearn.cluster as skc
import sklearn.datasets as skd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from nupyml.cluster import HDBSCAN


def _by_definition(X, min_cluster_size, min_samples):
    """``(labels, strengths)`` with the clusters numbered by their first row."""
    D = cdist(X, X)
    core = np.sort(D, axis=1)[:, min_samples - 1]
    reach = np.maximum(D, np.maximum.outer(core, core))

    def parts(rows, keep):
        _, code = connected_components(keep(reach[np.ix_(rows, rows)]), directed=False)
        return [rows[code == c] for c in range(code.max() + 1)]

    def grow(rows, birth):
        """Points that leave the cluster, and the clusters that it splits into."""
        leave = {}
        while True:
            levels = np.unique(reach[np.ix_(rows, rows)])
            lo, hi = 0, len(levels) - 1             # the first level that joins all rows
            while lo < hi:
                mid = (lo + hi) // 2
                if len(parts(rows, lambda R: R <= levels[mid])) == 1:
                    hi = mid
                else:
                    lo = mid + 1
            d = levels[lo]
            lam = 1 / d if d > 0 else np.inf
            pieces = parts(rows, lambda R: R < d) if d > 0 else [rows[:1]] * len(rows)
            large = [p for p in pieces if len(p) >= min_cluster_size]
            stays = large[0] if len(large) == 1 else rows[:0]
            leave.update((i, lam) for i in np.setdiff1d(rows, stays))
            if len(large) != 1:
                return leave, [(p, lam) for p in large]
            rows = stays

    def best(rows, birth, root=False):
        """The largest total stability in ``rows``, and its clusters."""
        leave, children = grow(rows, birth)
        below = [best(p, lam) for p, lam in children]
        total = sum(b[0] for b in below)
        own = sum(lam - birth for lam in leave.values())
        if root or (total > own and not np.isclose(total, own, rtol=1e-12)):
            return total, [c for b in below for c in b[1]]
        return own, [leave]

    labels, strength = np.full(len(X), -1), np.zeros(len(X))
    clusters = best(np.arange(len(X)), 0.0, root=True)[1]
    for k, leave in enumerate(sorted(clusters, key=min)):
        end = max(leave.values())
        for i, lam in leave.items():
            labels[i], strength[i] = k, 1.0 if lam == end else lam / end
    return labels, strength


def _sklearn(X, m, k=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = skc.HDBSCAN(min_cluster_size=m, min_samples=k, copy=True)
        return model.fit(X)


def _unequal_density(seed):
    rng = np.random.RandomState(seed)
    return np.vstack([rng.normal([0, 0], 0.1, (60, 2)), rng.normal([1.5, 0], 0.1, (60, 2)),
                      rng.normal([12, 0], 1.5, (80, 2))])


@pytest.mark.parametrize("seed", range(5))
def test_unequal_densities_give_three_clusters(seed):
    y = np.repeat([0, 1, 2], [60, 60, 80])
    h = HDBSCAN(min_cluster_size=15).fit(_unequal_density(seed))
    member = h.labels_ >= 0
    assert member.sum() >= 170
    np.testing.assert_array_equal(h.labels_[member], y[member])


DATA = {
    "blobs": lambda s: skd.make_blobs(200, centers=4, random_state=s)[0],
    "blobs in 6 dimensions": lambda s: skd.make_blobs(200, 6, centers=3, random_state=s)[0],
    "moons": lambda s: skd.make_moons(200, noise=0.06, random_state=s)[0],
    "circles": lambda s: skd.make_circles(200, noise=0.04, factor=0.4, random_state=s)[0],
    "one group": lambda s: np.random.RandomState(s).normal(size=(150, 2)),
    "uniform": lambda s: np.random.RandomState(s).uniform(size=(150, 2)),
    "unequal density": _unequal_density,
}


@pytest.mark.parametrize("name", DATA)
@pytest.mark.parametrize("m", [5, 10, 15])
def test_equals_scikit_learn_without_ties(name, m):
    """With ``min_samples=1`` each core distance is 0, and random points have no ties."""
    for seed in range(8):
        X = DATA[name](seed)
        ours, theirs = HDBSCAN(m, 1).fit(X), _sklearn(X, m, 1)
        np.testing.assert_array_equal(ours.labels_ < 0, theirs.labels_ < 0)
        assert adjusted_rand_score(ours.labels_, theirs.labels_) == 1.0
        np.testing.assert_allclose(ours.probabilities_, theirs.probabilities_, rtol=1e-9)


@pytest.mark.parametrize("name", ["blobs", "blobs in 6 dimensions", "moons", "circles",
                                  "unequal density"])
@pytest.mark.parametrize("m, k", [(10, None), (15, 4)])
def test_finds_the_groups_of_scikit_learn_with_ties(name, m, k):
    for seed in range(4):
        X = DATA[name](seed)
        ours, theirs = HDBSCAN(m, k).fit(X).labels_, _sklearn(X, m, k).labels_
        both = (ours >= 0) & (theirs >= 0)
        # a point at a tie can be noise in one of the two
        assert ((ours >= 0) != (theirs >= 0)).mean() <= 0.03
        assert adjusted_rand_score(ours[both], theirs[both]) == 1.0


def _small(kind, rng):
    if kind == "distinct":
        return np.vstack([rng.normal(c, s, (15, 2)) for c, s in ((0, .2), (2, .3), (7, 1.5))])
    if kind == "lattice":                      # almost all distances are tied
        return rng.randint(0, 9, (45, 2)).astype(float)
    base = rng.normal(size=(12, 2)) * 3        # copies of the same points
    return base[rng.randint(0, 12, 45)]


@pytest.mark.parametrize("kind", ["distinct", "lattice", "duplicates"])
def test_matches_the_definition(kind):
    rng = np.random.RandomState(0)
    for _ in range(15):
        X = _small(kind, rng)
        for m, k in ((2, 1), (3, 3), (5, 5), (6, 2)):
            labels, strength = _by_definition(X, m, k)
            h = HDBSCAN(m, k).fit(X)
            np.testing.assert_array_equal(h.labels_, labels)
            np.testing.assert_allclose(h.probabilities_, strength, rtol=1e-9)


def test_the_order_of_the_rows_changes_no_group():
    rng = np.random.RandomState(1)
    X = rng.randint(0, 9, (80, 2)).astype(float)
    base = HDBSCAN(4).fit(X)
    assert base.labels_.max() >= 1
    for _ in range(5):
        p = rng.permutation(80)
        h = HDBSCAN(4).fit(X[p])
        np.testing.assert_array_equal(h.labels_ == -1, base.labels_[p] == -1)
        assert adjusted_rand_score(h.labels_, base.labels_[p]) == 1.0


def test_equal_points_are_clusters_with_full_strength():
    X = np.repeat([[0.0, 0.0], [3.0, 0.0], [50.0, 0.0]], [6, 7, 1], axis=0)
    h = HDBSCAN(5).fit(X)
    np.testing.assert_array_equal(h.labels_, [0] * 6 + [1] * 7 + [-1])
    np.testing.assert_array_equal(h.probabilities_, [1.0] * 13 + [0.0])


def test_a_cluster_as_stable_as_its_parts_stays():
    # Gaps of 0.5, 1 and 2 are lambdas of 2, 1 and 0.5. The first 8 points live from 0.5
    # to 1, a stability of 8 * 0.5 = 4. Their two pairs live to 2: (2 + 2) * 1 = 4.
    X = np.array([0, 0.5, 1.5, 2, 3, 4, 5, 6, 8, 8.5])[:, None]
    h = HDBSCAN(2, 1).fit(X)
    np.testing.assert_array_equal(h.labels_, [0] * 8 + [1] * 2)
    np.testing.assert_array_equal(h.probabilities_, np.ones(10))


@pytest.mark.parametrize("X", [np.zeros((20, 2)), np.arange(20.0)[:, None],
                               np.array([[0.0], [1.0]])])
def test_no_real_split_is_all_noise(X):
    h = HDBSCAN(5).fit(X)
    np.testing.assert_array_equal(h.labels_, np.full(len(X), -1))
    np.testing.assert_array_equal(h.probabilities_, np.zeros(len(X)))


@pytest.mark.parametrize("rows, m, message", [(1, 5, "at least 2 samples"),
                                              (9, 1, "min_cluster_size")])
def test_refuses_too_little(rows, m, message):
    with pytest.raises(ValueError, match=message):
        HDBSCAN(m).fit(np.zeros((rows, 2)))


def test_an_exact_tie_of_stability_keeps_the_parent():
    """A cluster here has stability 5/3, and its parts have 5/3 in total."""
    X = np.random.RandomState(0).randint(0, 200, (80, 1)).astype(float)
    assert HDBSCAN(min_cluster_size=5, min_samples=1).fit(X).labels_.max() + 1 == 8
