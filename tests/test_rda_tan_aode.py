"""RDA, TAN and AODE against Gaussians of scipy and brute-force joint tables."""
import itertools

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from nupyml.discriminant import RegularizedDiscriminantAnalysis
from nupyml.naive_bayes import AODE, TreeAugmentedNB
from nupyml.utils.estimator_checks import check_estimator


def _gaussians(seed=0):
    rng = np.random.RandomState(seed)
    y = np.repeat(["u", "v", "w"], [30, 20, 10])
    X = rng.normal(size=(60, 3)) @ np.array([[2, 1, 0], [0, 1, 1], [0, 0, 1]])
    X[30:50] += 2
    X[50:] *= 0.5
    return X, y


@pytest.mark.parametrize("pooling, shrinkage", [(0, 0), (1, 0), (0.3, 0.4), (0.7, 1)])
def test_rda_is_bayes_rule_with_the_mixed_covariance(pooling, shrinkage):
    X, y = _gaussians()
    groups = [X[y == c] for c in "uvw"]
    scatter = [len(g) * np.cov(g.T, bias=True) for g in groups]
    density = []
    for g, s in zip(groups, scatter):
        cov = (((1 - pooling) * s + pooling * sum(scatter))
               / ((1 - pooling) * len(g) + pooling * len(X)))
        cov = (1 - shrinkage) * cov + shrinkage * np.trace(cov) / 3 * np.eye(3)
        density.append(len(g) / len(X) * multivariate_normal(g.mean(0), cov).pdf(X))
    density = np.array(density).T
    model = RegularizedDiscriminantAnalysis(pooling, shrinkage).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X),
                               density / density.sum(1, keepdims=True))
    assert list(model.predict(X)) == list(np.array(list("uvw"))[density.argmax(1)])


def test_rda_singular_class_needs_regularisation():
    X = np.array([[0.0, 0], [1, 1], [2, 2], [0, 1], [1, 0], [3, 1]])
    y = [-1, -1, -1, 1, 1, 1]
    with pytest.raises(ValueError, match="singular"):
        RegularizedDiscriminantAnalysis(pooling=0.0).fit(X, y)
    RegularizedDiscriminantAnalysis(pooling=0.0, shrinkage=0.1).fit(X, y)
    with pytest.raises(ValueError):
        RegularizedDiscriminantAnalysis(pooling=2).fit(X, y)


def _table(seed=0, n=300):
    """Feature 1 copies feature 0 and feature 3 copies 2, both with noise."""
    rng = np.random.RandomState(seed)
    y = rng.randint(2, size=n)
    a = (y + rng.randint(2, size=n)) % 3
    c = rng.randint(2, size=n)
    X = np.column_stack([a, np.where(rng.uniform(size=n) < 0.9, a, rng.randint(3, size=n)),
                         c, np.where(rng.uniform(size=n) < 0.85, c, 1 - c)])
    return X.astype(float), y


def _information(X, y, i, j):
    total = 0.0
    for c, u, v in itertools.product(np.unique(y), np.unique(X[:, i]), np.unique(X[:, j])):
        pc = np.mean(y == c)
        p = np.mean((y == c) & (X[:, i] == u) & (X[:, j] == v))
        pi = np.mean((y == c) & (X[:, i] == u))
        pj = np.mean((y == c) & (X[:, j] == v))
        total += p * np.log(p * pc / (pi * pj)) if p else 0.0
    return total


def test_tan_tree_has_the_largest_information_of_all_trees():
    X, y = _table()
    weight = {e: _information(X, y, *e) for e in itertools.combinations(range(4), 2)}
    trees = []
    for edges in itertools.combinations(weight, 3):
        reached = {0}
        for _ in range(3):
            reached |= {b for e in edges for a, b in (e, e[::-1]) if a in reached}
        if len(reached) == 4:
            trees.append(edges)
    assert len(trees) == 16
    best = max(trees, key=lambda t: sum(weight[e] for e in t))
    parents = TreeAugmentedNB().fit(X, y).parents_
    assert parents[0] == -1
    assert sorted(tuple(sorted((j, int(p)))) for j, p in enumerate(parents[1:], 1)) == sorted(best)


def test_tan_joint_by_counting():
    X, y = _table()
    model = TreeAugmentedNB(smoothing=5.0).fit(X, y)
    queries = np.array(list(itertools.product(range(3), range(3), range(2), range(2))), float)
    want = np.empty((len(queries), 2))
    for r, q in enumerate(queries):
        for c in (0, 1):
            p = np.mean(y == c)
            for j, parent in enumerate(model.parents_):
                given = y == c
                if parent >= 0:
                    given = given & (X[:, parent] == q[parent])
                share = np.mean(X[:, j] == q[j])
                p *= (np.sum(given & (X[:, j] == q[j])) + 5 * share) / (given.sum() + 5)
            want[r, c] = p
    np.testing.assert_allclose(model.predict_proba(queries),
                               want / want.sum(1, keepdims=True))


def _aode_by_counting(X, y, q, m, alpha=1.0):
    n, d = X.shape
    classes = np.unique(y)
    size = [len(np.unique(X[:, j])) for j in range(d)]
    seen = [q[j] in X[:, j] for j in range(d)]
    out = []
    for c in classes:
        parents = []
        for i in range(d):
            if not seen[i] or np.sum(X[:, i] == q[i]) < m:
                continue
            both = (y == c) & (X[:, i] == q[i])
            p = (both.sum() + alpha) / (n + alpha * len(classes) * size[i])
            for j in range(d):
                if j != i and seen[j]:
                    p *= (np.sum(both & (X[:, j] == q[j])) + alpha) / (both.sum() + alpha * size[j])
            parents.append(p)
        if parents:
            out.append(np.mean(parents))
        else:
            p = (np.sum(y == c) + alpha) / (n + alpha * len(classes))
            for j in range(d):
                if seen[j]:
                    p *= ((np.sum((y == c) & (X[:, j] == q[j])) + alpha)
                          / (np.sum(y == c) + alpha * size[j]))
            out.append(p)
    return np.array(out) / np.sum(out)


@pytest.mark.parametrize("m", [1, 110, 10_000])
def test_aode_by_counting(m):
    X, y = _table(1)
    queries = np.array([[0, 0, 0, 0], [2, 1, 1, 0], [1, 1, 9, 1], [9, 9, 9, 9]], float)
    model = AODE(min_parent_count=m).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(queries),
                               [_aode_by_counting(X, y, q, m) for q in queries])


@pytest.mark.parametrize("cls", [TreeAugmentedNB, AODE])
def test_unseen_values_labels_and_one_feature(cls):
    X, y = _table(2)
    names = np.where(y == 1, "yes", "no")
    model = cls().fit(X, names)
    assert (model.predict(X) == names).mean() > 0.6
    proba = model.predict_proba([[7.0, 7, 7, 7], [0, 7, 0, 1]])
    np.testing.assert_allclose(proba.sum(1), 1)
    one = cls().fit(X[:, :1], np.where(y == 1, 1, -1))
    assert set(one.predict(X[:, :1])) <= {-1, 1}
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :2])


@pytest.mark.parametrize("cls", [RegularizedDiscriminantAnalysis, TreeAugmentedNB, AODE])
def test_check_estimator(cls):
    check_estimator(cls())
