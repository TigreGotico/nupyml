import numpy as np
import pytest
from scipy import stats

from nupyml.tree import DecisionTreeClassifier, DecisionTreeRegressor
from nupyml.ensemble import (
    RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier,
    ExtraTreesRegressor, BaggingClassifier, BaggingRegressor,
    AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    VotingClassifier,
)
from nupyml.linear_model import LogisticRegression
from nupyml.datasets import make_moons, make_blobs, make_classification, make_regression
from nupyml.model_selection import train_test_split

import sklearn.datasets as skd
import sklearn.ensemble as skensemble
import sklearn.tree as sktree


def _moons_split(n=400, noise=0.25, seed=0):
    X, y = make_moons(n, noise=noise, random_state=seed)
    return train_test_split(X, y, test_size=0.3, random_state=seed)


def test_tree_classifier_overfits_train():
    X, y = make_moons(200, noise=0.2, random_state=0)
    clf = DecisionTreeClassifier().fit(X, y)
    assert clf.score(X, y) == 1.0
    assert clf.get_depth() >= 2 and clf.get_n_leaves() >= 4


def test_tree_classifier_matches_sklearn_generalization():
    Xtr, Xte, ytr, yte = _moons_split()
    ours = DecisionTreeClassifier(max_depth=5).fit(Xtr, ytr).score(Xte, yte)
    ref = sktree.DecisionTreeClassifier(max_depth=5, random_state=0).fit(
        Xtr, ytr).score(Xte, yte)
    assert ours >= ref - 0.05


def test_tree_entropy_criterion():
    Xtr, Xte, ytr, yte = _moons_split()
    clf = DecisionTreeClassifier(criterion="entropy", max_depth=6).fit(Xtr, ytr)
    assert clf.score(Xte, yte) > 0.85


def test_tree_min_samples_leaf():
    X, y = make_moons(200, noise=0.3, random_state=1)
    clf = DecisionTreeClassifier(min_samples_leaf=20).fit(X, y)
    # every leaf must hold >= 20 samples
    def check(node):
        if node.is_leaf:
            assert node.n_samples >= 20
        else:
            check(node.left)
            check(node.right)
    check(clf.tree_)


def test_tree_regressor():
    X, y = make_regression(n_samples=300, n_features=4, n_informative=2,
                           noise=1.0, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    ours = DecisionTreeRegressor(max_depth=6).fit(Xtr, ytr).score(Xte, yte)
    ref = sktree.DecisionTreeRegressor(max_depth=6, random_state=0).fit(
        Xtr, ytr).score(Xte, yte)
    assert ours >= ref - 0.1


def test_tree_predict_proba():
    X, y = make_blobs(n_samples=150, centers=3, random_state=0)
    proba = DecisionTreeClassifier(max_depth=3).fit(X, y).predict_proba(X)
    assert proba.shape == (150, 3)
    assert np.allclose(proba.sum(axis=1), 1)


def test_random_forest_beats_single_tree():
    Xtr, Xte, ytr, yte = _moons_split(600, noise=0.35, seed=2)
    tree = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr).score(Xte, yte)
    forest = RandomForestClassifier(n_estimators=50, random_state=0).fit(
        Xtr, ytr).score(Xte, yte)
    assert forest >= tree


def test_random_forest_regressor():
    X, y = make_regression(n_samples=300, n_features=5, n_informative=3,
                           noise=2.0, random_state=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1)
    reg = RandomForestRegressor(n_estimators=30, random_state=0).fit(Xtr, ytr)
    assert reg.score(Xte, yte) > 0.7


def test_extra_trees():
    Xtr, Xte, ytr, yte = _moons_split()
    assert ExtraTreesClassifier(n_estimators=30, random_state=0).fit(
        Xtr, ytr).score(Xte, yte) > 0.85
    X, y = make_regression(n_samples=200, n_features=4, noise=1.0, random_state=0)
    assert ExtraTreesRegressor(n_estimators=30, random_state=0).fit(
        X, y).score(X, y) > 0.8


def test_bagging():
    Xtr, Xte, ytr, yte = _moons_split()
    assert BaggingClassifier(n_estimators=20, random_state=0).fit(
        Xtr, ytr).score(Xte, yte) > 0.85
    X, y = make_regression(n_samples=200, n_features=4, noise=1.0, random_state=0)
    assert BaggingRegressor(n_estimators=20, random_state=0).fit(
        X, y).score(X, y) > 0.8


def test_adaboost():
    Xtr, Xte, ytr, yte = _moons_split(500, noise=0.2, seed=3)
    clf = AdaBoostClassifier(n_estimators=100, random_state=0).fit(Xtr, ytr)
    acc = clf.score(Xte, yte)
    stump = DecisionTreeClassifier(max_depth=1).fit(Xtr, ytr).score(Xte, yte)
    assert acc > stump
    assert acc > 0.85


def test_gradient_boosting_classifier_binary():
    Xtr, Xte, ytr, yte = _moons_split(500, noise=0.25, seed=4)
    clf = GradientBoostingClassifier(n_estimators=50, random_state=0).fit(Xtr, ytr)
    assert clf.score(Xte, yte) > 0.9
    assert np.allclose(clf.predict_proba(Xte).sum(axis=1), 1)


def test_gradient_boosting_classifier_multiclass():
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=2.0, random_state=5)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    clf = GradientBoostingClassifier(n_estimators=30, random_state=0).fit(Xtr, ytr)
    import sklearn.ensemble as ske
    ref = ske.GradientBoostingClassifier(n_estimators=30, random_state=0).fit(Xtr, ytr)
    assert clf.score(Xte, yte) >= ref.score(Xte, yte) - 0.05


def test_gradient_boosting_regressor():
    X, y = make_regression(n_samples=400, n_features=5, n_informative=3,
                           noise=1.0, random_state=2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=2)
    reg = GradientBoostingRegressor(n_estimators=100, random_state=0).fit(Xtr, ytr)
    assert reg.score(Xte, yte) > 0.85


def test_hist_gradient_boosting_regressor():
    X, y = make_regression(n_samples=500, n_features=6, n_informative=4,
                           noise=1.0, random_state=3)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=3)
    reg = HistGradientBoostingRegressor(max_iter=100).fit(Xtr, ytr)
    assert reg.score(Xte, yte) > 0.85


def test_hist_gradient_boosting_classifier_binary():
    Xtr, Xte, ytr, yte = _moons_split(600, noise=0.25, seed=6)
    clf = HistGradientBoostingClassifier(max_iter=60).fit(Xtr, ytr)
    assert clf.score(Xte, yte) > 0.9


def test_hist_gradient_boosting_classifier_multiclass():
    X, y = make_blobs(n_samples=400, centers=4, cluster_std=2.0, random_state=7)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=7)
    clf = HistGradientBoostingClassifier(max_iter=40).fit(Xtr, ytr)
    import sklearn.ensemble as ske
    ref = ske.HistGradientBoostingClassifier(max_iter=40).fit(Xtr, ytr)
    assert clf.score(Xte, yte) >= ref.score(Xte, yte) - 0.05


def test_voting_classifier():
    Xtr, Xte, ytr, yte = _moons_split()
    clf = VotingClassifier([
        ("lr", LogisticRegression()),
        ("dt", DecisionTreeClassifier(max_depth=5)),
        ("rf", RandomForestClassifier(n_estimators=20, random_state=0)),
    ], voting="soft").fit(Xtr, ytr)
    assert clf.score(Xte, yte) > 0.85
    hard = VotingClassifier([
        ("lr", LogisticRegression()),
        ("dt", DecisionTreeClassifier(max_depth=5)),
    ], voting="hard").fit(Xtr, ytr)
    assert hard.score(Xte, yte) > 0.8


def test_string_labels_through_ensembles():
    X, y = make_blobs(n_samples=150, centers=2, random_state=0)
    labels = np.array(["neg", "pos"])[y]
    for est in [DecisionTreeClassifier(max_depth=3),
                RandomForestClassifier(n_estimators=10, random_state=0),
                GradientBoostingClassifier(n_estimators=10, random_state=0),
                HistGradientBoostingClassifier(max_iter=10)]:
        est.fit(X, labels)
        assert set(est.predict(X)) <= {"neg", "pos"}


# ----------------------------------------------------------------------------
# extremely randomised trees (Geurts, Ernst and Wehenkel 2006)
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [ExtraTreesClassifier, ExtraTreesRegressor])
def test_extra_trees_differ(cls):
    X, y = skd.make_classification(n_samples=150, n_features=4, random_state=0)
    for seed in range(5):
        forest = cls(n_estimators=5, random_state=seed).fit(X, y)
        roots = {tree.tree_.threshold for tree in forest.estimators_}
        assert len(roots) == 5


def _relative_cuts(node, X, out):
    """Where each cut lies in the range that the node's rows give: 0 to 1."""
    if node.is_leaf:
        return
    column = X[:, node.feature]
    out.append((node.threshold - column.min()) / (column.max() - column.min()))
    left = column <= node.threshold
    _relative_cuts(node.left, X[left], out)
    _relative_cuts(node.right, X[~left], out)


@pytest.mark.parametrize("cls", [ExtraTreesClassifier, ExtraTreesRegressor])
def test_extra_trees_cuts_are_uniform_in_the_node_range(cls):
    rng = np.random.default_rng(0)
    # skewed values: midpoints of adjacent values are far from uniform
    X = rng.exponential(size=(40, 1))
    y = rng.integers(0, 2, size=40)
    forest = cls(n_estimators=400, max_depth=3, random_state=0).fit(X, y)
    roots = [tree.tree_.threshold for tree in forest.estimators_]
    low, width = X.min(), X.max() - X.min()
    assert stats.kstest(roots, stats.uniform(low, width).cdf).pvalue > 0.01
    below = []
    for tree in forest.estimators_:
        for child, rows in ((tree.tree_.left, X[:, 0] <= tree.tree_.threshold),
                            (tree.tree_.right, X[:, 0] > tree.tree_.threshold)):
            _relative_cuts(child, X[rows], below)
    assert len(below) > 1000
    assert stats.kstest(below, "uniform").pvalue > 0.01


@pytest.mark.xfail(strict=True, reason="a midpoint outside the bounds of the node")
def test_extra_trees_constraint_follows_the_drawn_features():
    """The constraint of a feature must stay with it when only some are drawn."""
    r = np.random.default_rng(0)
    X = r.uniform(size=(150, 4))
    # feature 0 rises with y, the constraint asks feature 3 to fall
    y = 5 * X[:, 0] - 5 * X[:, 3]
    forest = ExtraTreesRegressor(n_estimators=10, max_features=2,
                                 monotonic_cst=[0, 0, 0, -1],
                                 random_state=0).fit(X, y)
    rows = np.repeat(X[:10], 30, axis=0)
    rows[:, 3] = np.tile(np.linspace(0, 1, 30), 10)
    assert np.all(np.diff(forest.predict(rows).reshape(10, 30), axis=1) <= 1e-12)
    # and feature 0 stays free to rise
    rows = np.repeat(X[:10], 2, axis=0)
    rows[:, 0] = np.tile([0.05, 0.95], 10)
    assert np.all(np.diff(forest.predict(rows).reshape(10, 2), axis=1) > 2)


@pytest.mark.parametrize("cls", [ExtraTreesClassifier, ExtraTreesRegressor])
def test_extra_trees_send_missing_values_to_the_better_side(cls):
    """Only missing rows have label 1, so a stump does best when they join the
    side with fewer observed rows."""
    observed = np.random.default_rng(0).uniform(size=40)
    x = np.r_[observed, np.full(20, np.nan)]
    y = np.r_[np.zeros(40), np.ones(20)].astype(int)
    forest = cls(n_estimators=100, max_depth=1, random_state=0).fit(x[:, None], y)
    sides = set()
    for tree in forest.estimators_:
        left = int((observed <= tree.tree_.threshold).sum())
        if left == 20:
            continue
        sides.add(left < 20)
        assert tree.tree_.missing_left == (left < 20)
        got = (tree.predict_proba([[np.nan]])[0, 1] if cls is ExtraTreesClassifier
               else tree.predict([[np.nan]])[0])
        assert got == pytest.approx(20 / (20 + min(left, 40 - left)))
    assert sides == {True, False}


def test_extra_trees_skip_constant_features():
    X = np.zeros((30, 10))
    X[:, 7] = np.arange(30)
    y = (X[:, 7] > 11).astype(int)
    for seed in range(20):
        forest = ExtraTreesClassifier(n_estimators=5, max_features=1,
                                      random_state=seed).fit(X, y)
        assert {tree.tree_.feature for tree in forest.estimators_} == {7}
        assert forest.score(X, y) == 1.0


@pytest.mark.parametrize("data", [
    skd.make_moons(300, noise=0.3, random_state=0),
    skd.make_classification(n_samples=300, n_features=10, n_informative=5,
                            n_classes=3, random_state=1),
    skd.make_friedman1(n_samples=300, noise=1.0, random_state=2),
    skd.make_regression(n_samples=300, n_features=8, n_informative=5,
                        noise=5.0, random_state=3),
], ids=["moons", "three_classes", "friedman1", "linear"])
def test_extra_trees_score_as_sklearn(data):
    X, y = data
    classes = y.dtype.kind == "i"
    name = "ExtraTreesClassifier" if classes else "ExtraTreesRegressor"
    ours_cls = ExtraTreesClassifier if classes else ExtraTreesRegressor
    scores = {ours_cls: [], getattr(skensemble, name): []}
    for seed in range(5):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed)
        for cls, got in scores.items():
            got.append(cls(n_estimators=20, random_state=seed)
                       .fit(Xtr, ytr).score(Xte, yte))
    ours, ref = (np.mean(got) for got in scores.values())
    assert abs(ours - ref) < 0.04


# ----------------------------------------------------------------------------
# a tree whose bootstrap sample misses a class
# ----------------------------------------------------------------------------

def _rare_classes(labels):
    X = np.random.default_rng(0).standard_normal((12, 2))
    return X, np.array(labels)[[0] * (13 - len(labels)) + list(range(1, len(labels)))]


def _vote(tree, X, classes):
    """The tree's leaves are pure on distinct rows, so its probabilities are its labels."""
    return (tree.predict(X)[:, None] == classes).astype(float)


@pytest.mark.parametrize("labels", [[0, 1], ["no", "yes"], [3, 5, 8]])
def test_forest_probabilities_when_a_tree_misses_a_class(labels):
    X, y = _rare_classes(labels)
    short = 0
    for seed in range(50):
        forest = RandomForestClassifier(n_estimators=5, oob_score=True,
                                        random_state=seed).fit(X, y)
        classes = forest.classes_
        expected = np.mean([_vote(t, X, classes) for t in forest.estimators_], axis=0)
        np.testing.assert_allclose(forest.predict_proba(X), expected)
        votes = np.zeros((len(X), len(classes)))
        for tree, oob in zip(forest.estimators_, forest._oob_idx):
            short += len(np.unique(tree.predict(X))) < len(classes)
            votes[oob] += _vote(tree, X[oob], classes)
        seen = votes.sum(axis=1) > 0
        assert forest.oob_score_ == np.mean(classes[votes[seen].argmax(axis=1)] == y[seen])
    assert short > 0


@pytest.mark.parametrize("cls", [RandomForestClassifier, RandomForestRegressor,
                                 ExtraTreesClassifier, ExtraTreesRegressor])
@pytest.mark.parametrize("n_estimators", [0, -1])
def test_forest_needs_a_tree(cls, n_estimators):
    with pytest.raises(ValueError, match="n_estimators"):
        cls(n_estimators=n_estimators).fit([[0.0], [1.0]], [0, 1])


# ----------------------------------------------------------------------------
# bootstrap, out-of-bag score and warm start
# ----------------------------------------------------------------------------

_FORESTS = [RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier,
            ExtraTreesRegressor]


@pytest.mark.parametrize("cls", _FORESTS)
def test_forest_bootstrap_default_is_the_one_of_sklearn(cls):
    ref = getattr(skensemble, cls.__name__)()
    assert cls().get_params()["bootstrap"] is ref.bootstrap
    assert list(cls().get_params()) == list(
        RandomForestClassifier().get_params())


@pytest.mark.parametrize("cls", [ExtraTreesClassifier, ExtraTreesRegressor])
def test_extra_trees_honour_bootstrap(cls):
    X = np.random.default_rng(0).standard_normal((60, 3))
    # a root holds the class counts, or the mean, of the rows that the tree saw
    if cls is ExtraTreesClassifier:
        y = np.arange(60) % 3
        whole = np.bincount(y)
    else:
        y = X @ [1.0, 2.0, 3.0]
        whole = y.mean()
    for bootstrap in (False, True):
        forest = cls(n_estimators=10, bootstrap=bootstrap, random_state=0).fit(X, y)
        same = [np.allclose(t.tree_.value, whole, rtol=0, atol=1e-9)
                for t in forest.estimators_]
        assert not any(same) if bootstrap else all(same)


@pytest.mark.parametrize("cls", [ExtraTreesClassifier, ExtraTreesRegressor])
def test_extra_trees_out_of_bag_score_as_sklearn(cls):
    X, y = skd.make_friedman1(n_samples=200, noise=1.0, random_state=0)
    if cls is ExtraTreesClassifier:
        y = (y > np.median(y)).astype(int)
    scores = [np.mean([c(n_estimators=40, bootstrap=True, oob_score=True,
                         random_state=seed).fit(X, y).oob_score_
                       for seed in range(3)])
              for c in (cls, getattr(skensemble, cls.__name__))]
    assert abs(scores[0] - scores[1]) < 0.05


@pytest.mark.parametrize("cls", _FORESTS)
def test_out_of_bag_score_needs_bootstrap(cls):
    X, y = np.arange(20.0).reshape(-1, 1), np.arange(20) % 2
    with pytest.raises(ValueError, match="bootstrap"):
        cls(n_estimators=3, bootstrap=False, oob_score=True).fit(X, y)


@pytest.mark.parametrize("cls", _FORESTS)
def test_warm_start_cannot_lower_n_estimators(cls):
    X, y = np.arange(20.0).reshape(-1, 1), np.arange(20) % 2
    forest = cls(n_estimators=8, warm_start=True, random_state=0).fit(X, y)
    trees = list(forest.estimators_)
    assert forest.fit(X, y).estimators_ == trees
    with pytest.raises(ValueError, match="n_estimators"):
        forest.set_params(n_estimators=3).fit(X, y)
    assert forest.estimators_ == trees


@pytest.mark.xfail(strict=True, reason="warm start with fewer classes")
@pytest.mark.parametrize("cls", [RandomForestClassifier, ExtraTreesClassifier])
def test_warm_start_needs_the_classes_of_the_fitted_trees(cls):
    X = np.arange(30.0).reshape(-1, 1)
    y = np.arange(30) % 3
    forest = cls(n_estimators=3, warm_start=True, random_state=0).fit(X, y)
    proba = forest.predict_proba(X)
    forest.set_params(n_estimators=5)
    for labels in (y % 2, y + 1):
        with pytest.raises(ValueError, match="classes"):
            forest.fit(X, labels)
    np.testing.assert_array_equal(forest.classes_, [0, 1, 2])
    np.testing.assert_array_equal(forest.predict_proba(X), proba)
