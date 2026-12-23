"""RegularizedGreedyForest against the authors' software and a full search.

The constants come from ``rgf_python`` 3.12.0, which runs the RGF 1.2 program of the
authors: ``RGFRegressor(algorithm="RGF", loss="LS", reg_depth=1, normalize=True,
min_samples_leaf=1, n_iter=3000)`` on the data of ``problem``. A forest that has room
for one more leaf only is not compared: here the best change that fits is made, and
the program can stop early or go over the limit.
"""
import numpy as np
import pytest

import nupyml
from nupyml.ensemble import RegularizedGreedyForest
from nupyml.tree import DecisionTreeRegressor


def problem():
    r = np.random.RandomState(0)
    X = np.round(r.rand(80, 3), 3)
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 8 * (X[:, 2] - .5) ** 2 + r.randn(80) * .3
    return X, np.round(y, 3), np.round(r.rand(5, 3), 3)


@pytest.mark.parametrize("max_leaves, l2, opt_interval, expected", [
    (2, .1, 1, [7.217208, 7.217208, 7.217208, 7.217208, 7.217208]),
    (5, .1, 1, [8.980512, 4.913022, 8.980512, 4.913022, 4.913022]),
    (10, .1, 1, [10.084424, 3.311228, 8.997565, 3.311228, 4.398087]),
    (13, .1, 1, [10.009784, 3.105724, 8.184072, 3.105724, 4.931435]),
    (15, .2, 2, [9.359204, 2.863132, 7.954139, 3.687834, 6.204688]),
    (12, .02, 3, [9.275406, 2.427217, 8.043152, 5.524903, 5.36584]),
    (30, .05, 5, [9.74211, 1.661651, 7.65771, 3.811204, 4.462866]),
    (30, .05, 4, [9.092081, 1.260938, 7.450558, 4.341984, 4.362813]),
    (40, .05, 10, [9.81603, 1.579031, 7.180572, 3.500871, 5.189218]),
    (20, .05, 100, [9.355009, 2.173249, 8.287381, 4.289248, 4.224565]),
])
def test_predictions_equal_the_authors_program(max_leaves, l2, opt_interval, expected):
    X, y, new = problem()
    model = RegularizedGreedyForest(max_leaves=max_leaves, l2=l2, opt_interval=opt_interval,
                                    max_tree_depth=None).fit(X, y)
    assert model.predict(new) == pytest.approx(expected, abs=2e-5)


def leaf_weights(groups, y, l2, fixed=0.0, old=None):
    """Least-squares weights of the leaves ``groups``, with the penalty as extra rows."""
    n = len(y)
    Z = np.array([[float(i in g) for g in groups] for i in range(n)])
    old = np.zeros(len(groups)) if old is None else old
    root = np.sqrt(l2 * n)
    A = np.vstack([Z, root * np.eye(len(groups))])
    change = np.linalg.lstsq(A, np.concatenate([y - fixed, -root * old]), rcond=None)[0]
    return old + change, Z @ change


def objective(forest, y, l2):
    h = sum(np.array([w * (i in g) for i in range(len(y))])
            for tree in forest for g, w in tree)
    return np.mean((y - h) ** 2) / 2 + l2 * sum(w ** 2 for tree in forest for _, w in tree) / 2


def slow_forest(X, y, l2, max_leaves):
    """RGF with sets of samples: try every change, keep the lowest objective."""
    forest = []
    while sum(map(len, forest)) < max_leaves:
        room = max_leaves - sum(map(len, forest))
        options = [(forest[:-1], forest[-1][:i] + forest[-1][i + 1:], leaf)
                   for i, leaf in enumerate(forest[-1])] if forest else []
        if room >= 2:
            options.append((forest, [], (frozenset(range(len(y))), 0.0)))
        best = None
        for before, rest, (group, weight) in options:
            h = sum(np.array([w * (i in g) for i in range(len(y))])
                    for tree in before + [rest + [(group, weight)]] for g, w in tree)
            for j in range(X.shape[1]):
                for t in sorted({X[i, j] for i in group})[:-1]:
                    left = frozenset(i for i in group if X[i, j] <= t)
                    halves = [left, group - left]
                    weights, _ = leaf_weights(halves, y, l2, h, np.full(2, weight))
                    new = before + [rest + list(zip(halves, weights))]
                    q = objective(new, y, l2)
                    if best is None or q < best[0]:
                        best = q, new
        forest = best[1]
        groups = [g for tree in forest for g, _ in tree]
        weights = iter(leaf_weights(groups, y, l2)[0])
        forest = [[(g, next(weights)) for g, _ in tree] for tree in forest]
    return forest


@pytest.mark.parametrize("seed", range(4))
def test_each_change_is_the_best_of_all(seed):
    r = np.random.RandomState(seed)
    X, y = np.round(r.randn(12, 2), 1), r.randn(12)         # some values are equal
    y -= y.mean()
    model = RegularizedGreedyForest(max_leaves=7, l2=0.05, opt_interval=1,
                                    max_tree_depth=None).fit(X, y)
    forest = slow_forest(X, y, 0.05, 7)
    assert [t.feature.count(-1) for t in model.trees_] == [len(tree) for tree in forest]
    expected = sum(np.array([w * (i in g) for i in range(12)]) for tree in forest for g, w in tree)
    assert model.predict(X) == pytest.approx(expected, abs=1e-9)


def test_all_leaf_weights_are_optimal_at_the_end():
    X, y, _ = problem()
    model = RegularizedGreedyForest(max_leaves=25, l2=0.05).fit(X, y)
    residual = y - model.predict(X)
    for tree in model.trees_:
        output = tree.predict(X)
        for value in set(output):
            gradient = residual[output == value].sum() - 0.05 * len(y) * value
            assert gradient == pytest.approx(0, abs=1e-8)


def test_the_weights_are_fitted_after_an_early_stop():
    """One possible split: the steps shrink to nothing before the forest is full."""
    X, y = np.repeat([[0.], [1.]], 5, axis=0), np.repeat([-3., 3.], 5)
    model = RegularizedGreedyForest(max_leaves=10000, max_tree_depth=1, opt_interval=10000,
                                    l2=0.5).fit(X, y)
    k = len(model.trees_)
    assert 1 < k < 5000
    # the k equal leaves share one ridge weight w: 5 (3 - k w) = 0.5 * 10 * w
    assert [t.value[2] for t in model.trees_] == pytest.approx([15 / (5 * k + 5)] * k)


def test_a_split_between_two_neighbouring_numbers():
    low = np.nextafter(1, 2)
    X = [[low], [np.nextafter(low, 2)]]
    model = RegularizedGreedyForest(max_leaves=2, l2=0).fit(X, [0, 1])
    assert model.predict(X) == pytest.approx([0, 1])


@pytest.mark.parametrize("change, params, message", [
    (lambda y: y[:-1], {}, "inconsistent"),
    (lambda y: np.where(y == y[0], np.nan, y), {}, "NaN"),
    (lambda y: y, dict(opt_interval=0), "opt_interval")])
def test_bad_input_raises(change, params, message):
    X, y, _ = problem()
    with pytest.raises(ValueError, match=message):
        RegularizedGreedyForest(**params).fit(X, change(y))


def test_limits():
    X, y, _ = problem()
    model = RegularizedGreedyForest(max_leaves=30, max_tree_depth=2).fit(X, y)
    assert sum(t.feature.count(-1) for t in model.trees_) == 30
    assert max(max(t.depth) for t in model.trees_) == 2
    constant = RegularizedGreedyForest(max_tree_depth=0).fit(X, y)
    assert constant.predict(X) == pytest.approx(y.mean())
    assert RegularizedGreedyForest(max_leaves=1).fit(X, y).predict(X) == pytest.approx(y.mean())
    assert RegularizedGreedyForest().fit(X, np.full(80, 3.0)).predict(X) == pytest.approx(3.0)
    without_penalty = RegularizedGreedyForest(max_leaves=400, l2=0, max_tree_depth=None)
    assert without_penalty.fit(X, y).predict(X) == pytest.approx(y, abs=1e-6)


def test_boosting_adds_whole_trees():
    X, y, _ = problem()
    model = RegularizedGreedyForest(max_leaves=64, method="boosting", random_state=0).fit(X, y)
    rng, expected = np.random.RandomState(0), np.full(80, y.mean())
    for tree in model.trees_:
        step = DecisionTreeRegressor(max_depth=tree.max_depth, random_state=rng)
        expected += 0.5 / 1.1 * step.fit(X, y - expected).predict(X)
    assert model.predict(X) == pytest.approx(expected)


def test_an_unknown_method_raises():
    with pytest.raises(ValueError, match="boosting"):
        RegularizedGreedyForest(method="gbdt").fit(*problem()[:2])


def test_save_and_a_model_saved_before_the_parameters(tmp_path):
    X, y, new = problem()
    model = RegularizedGreedyForest().fit(X, y)
    nupyml.save(model, tmp_path / "forest.npz")
    assert (nupyml.load(tmp_path / "forest.npz").predict(new) == model.predict(new)).all()
    old = RegularizedGreedyForest(method="boosting", random_state=0).fit(X, y)
    predictions = old.predict(new)
    del old.__dict__["method"], old.__dict__["opt_interval"]
    assert old.get_params()["method"] == "boosting"
    assert (old.fit(X, y).predict(new) == predictions).all()
