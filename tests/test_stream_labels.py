"""Labels of any kind in the online learners and PU learning, and new Hoeffding leaves."""
import numpy as np
import pytest

from nupyml.datasets import make_classification
from nupyml.semi_supervised import PUClassifier
from nupyml.streaming import FTRLProximal, HoeffdingTree, OnlineGradientDescent

BINARY = [FTRLProximal, OnlineGradientDescent, HoeffdingTree]
LABELS = [np.array([-1, 1]), np.array([1, 2]), np.array(["no", "yes"]),
          np.array([False, True]), np.array([2.0, 7.0])]


@pytest.fixture(scope="module")
def data():
    return make_classification(n_samples=600, n_features=6, random_state=0)


@pytest.mark.parametrize("cls", BINARY)
@pytest.mark.parametrize("labels", LABELS, ids=str)
def test_fit_accepts_any_two_labels(cls, labels, data):
    X, y = data
    model = cls().fit(X, labels[y])
    np.testing.assert_array_equal(model.classes_, labels)
    assert (model.predict(X) == labels[y]).mean() > 0.8
    # the names of the classes change nothing else
    np.testing.assert_array_equal(model.predict(X), labels[cls().fit(X, y).predict(X)])


@pytest.mark.parametrize("cls", BINARY)
def test_partial_fit_takes_the_classes_once(cls, data):
    X, y = data
    names = np.array(["no", "yes"])
    model = cls()
    for i, (x, label) in enumerate(zip(X, names[y])):
        model.partial_fit(x, label, classes=["yes", "no"] if i < 2 else None)
    np.testing.assert_array_equal(model.predict(X), cls().fit(X, names[y]).predict(X))
    with pytest.raises(ValueError, match="'maybe' is not one of the classes"):
        model.partial_fit(X[0], "maybe")
    with pytest.raises(ValueError, match="differs"):
        model.partial_fit(X[0], "no", classes=["no", "maybe"])


@pytest.mark.parametrize("cls", BINARY)
def test_a_label_outside_0_and_1_needs_classes(cls):
    with pytest.raises(ValueError, match="give all classes to the first"):
        cls().partial_fit([1.0, 2.0], -1)


@pytest.mark.parametrize("cls", [FTRLProximal, OnlineGradientDescent])
@pytest.mark.parametrize("y", [[0, 1, 2, 1], [5, 5, 5, 5]])
def test_a_binary_learner_refuses_other_targets(cls, y):
    with pytest.raises(ValueError, match="expected two classes"):
        cls().fit(np.eye(4), y)


@pytest.mark.parametrize("cls", BINARY)
@pytest.mark.parametrize("y", [[0.1, 0.4, 0.6, 0.9], [0.2, 0.8, 0.8, 0.2], [0, 1, 0.5, 1]])
def test_a_fraction_is_not_a_class(cls, y):
    with pytest.raises(ValueError, match="must be classes, got fractions"):
        cls().fit(np.eye(4), y)
    with pytest.raises(ValueError, match="must be classes, got fractions"):
        cls().partial_fit([1.0, 2.0], y[2], classes=y)


@pytest.mark.parametrize("cls", BINARY)
def test_fit_starts_again(cls, data):
    X, y = data
    twice = cls().fit(X, 1 - y).fit(X, np.array(["a", "b"])[y])
    np.testing.assert_array_equal(
        twice.predict(X), cls().fit(X, np.array(["a", "b"])[y]).predict(X))


def test_hoeffding_tree_finds_more_classes_than_n_classes():
    rng = np.random.RandomState(0)
    X = rng.uniform(0, 3, (3000, 2))
    y = np.array(["low", "mid", "top"])[X[:, 0].astype(int)]
    tree = HoeffdingTree(delta=1e-3).fit(X, y)
    assert (tree.predict(X) == y).mean() > 0.9
    numbers = HoeffdingTree(n_classes=3, delta=1e-3).fit(X, X[:, 0].astype(int))
    assert _split_nodes(tree.root_) == _split_nodes(numbers.root_)


def test_hoeffding_tree_keeps_n_classes_and_the_given_ranges():
    ranges = np.array([[0.0, 1.0]])
    tree = HoeffdingTree(n_classes=4, feature_ranges=ranges).fit([[0.0], [9.0]], [1, 2])
    np.testing.assert_array_equal(tree.classes_, [0, 1, 2, 3])
    tree.partial_fit([1.0], 3, classes=[1, 2, 3])
    np.testing.assert_array_equal(ranges, [[0.0, 1.0]])


def _split_nodes(node):
    """The tree, with the number of examples that each node saw before its split."""
    if node.is_leaf():
        return node.n_seen
    return node.n_seen, node.feature, node.threshold, _split_nodes(node.left), _split_nodes(node.right)


def test_a_new_leaf_predicts_the_majority_of_its_side():
    rng = np.random.RandomState(0)
    X = rng.uniform(0, 1, (4000, 2))
    # class 1 on the left, so that "class 0" is the wrong answer there
    y = np.where(X[:, 0] < 0.5, 1, np.where(X[:, 1] < 0.5, 2, 0))
    y = np.where(rng.rand(4000) < 0.2, rng.randint(0, 3, 4000), y)
    tree = HoeffdingTree(n_classes=3, feature_ranges=[[0, 1], [0, 1]])
    n = 0
    while tree.partial_fit(X[n], y[n]).n_nodes() == 1:
        n += 1
    n += 1
    root = tree.root_
    left = X[:n, root.feature] <= root.threshold
    for side, leaf in ((left, root.left), (~left, root.right)):
        counts = np.bincount(y[:n][side], minlength=3)
        np.testing.assert_array_equal(leaf.class_counts, counts)
        np.testing.assert_array_equal(tree.predict(X[:n][side]), counts.argmax())

    # the counts of the split only predict: each side grows like a tree that starts there
    for x, label in zip(X[n:], y[n:]):
        tree.partial_fit(x, label)
    later = X[n:][:, root.feature] <= root.threshold
    for side, child in ((later, root.left), (~later, root.right)):
        alone = HoeffdingTree(n_classes=3, feature_ranges=[[0, 1], [0, 1]])
        for x, label in zip(X[n:][side], y[n:][side]):
            alone.partial_fit(x, label)
        assert _split_nodes(child) == _split_nodes(alone.root_)
    assert tree.n_nodes() > 3


@pytest.fixture(scope="module")
def pu_data():
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(-2, 1, (200, 2)), rng.normal(2, 1, (200, 2))])
    y = np.repeat([0, 1], 200)
    return X, y, y * (rng.rand(400) < 0.4)        # 40% of the positives have a label


@pytest.mark.parametrize("pos, other", [(1, -1), (1, 2), (1, 0), ("fraud", "unknown"),
                                        ("yes", "no"), (True, False)])
def test_pu_learning_accepts_any_two_labels(pos, other, pu_data):
    X, y, s = pu_data
    model = PUClassifier(random_state=0, pos_label=pos).fit(X, np.where(s, pos, other))
    pred = model.predict(X)
    np.testing.assert_array_equal(np.unique(pred), sorted([pos, other]))
    assert ((pred == pos) == y).mean() > 0.95
    column = model.classes_.tolist().index(pos)
    np.testing.assert_allclose(model.predict_proba(X)[:, column],
                               PUClassifier(random_state=0).fit(X, s).predict_proba(X)[:, 1])


@pytest.mark.parametrize("s", [["a", "b", "a", "b"], ["a", "a", "a", "a"],
                               [0, 1, 2, 1], [2, 3, 2, 3]])
def test_pu_learning_refuses_labels_with_no_clear_positive(s):
    with pytest.raises(ValueError, match="pos_label=1 and one other"):
        PUClassifier().fit(np.eye(4), s)


@pytest.mark.parametrize("pos, other, classes", [
    (1, 0, [0, 1]), (0, 1, [0, 1]), (True, False, [False, True]), (1.0, 0.0, [0.0, 1.0]),
    (1, -1, [-1, 1]), (1, 2, [1, 2]), ("yes", "no", ["no", "yes"]), ("a", "bbb", ["a", "bbb"])])
def test_pu_learning_with_one_label(pos, other, classes):
    """Positives only: each row is positive. No positive: the other label, and NaN."""
    X = np.random.RandomState(0).normal(size=(12, 2))
    model = PUClassifier(pos_label=pos).fit(X, np.full(12, pos))
    assert model.predict(X).tolist() == [pos] * 12
    known = [0, 1] if pos in (0, 1) else [pos]                  # the other name is not known
    assert model.classes_.tolist() == known
    np.testing.assert_array_equal(model.predict_proba(X), [[c == pos for c in known]] * 12)

    with pytest.warns(RuntimeWarning, match="empty slice"):
        model = PUClassifier(pos_label=pos).fit(X, np.full(12, other))
    assert model.predict(X).tolist() == [other] * 12
    assert model.classes_.tolist() == classes
    assert model.classes_.dtype.kind == np.array([other]).dtype.kind
    assert np.isnan(model.predict_proba(X)).all() and model.predict_proba(X).shape == (12, 2)


def test_a_pu_model_saved_before_pos_label_still_works(pu_data):
    X, _, s = pu_data
    model = PUClassifier(random_state=0).fit(X, s)
    expected = model.predict(X)
    del vars(model)["pos_label"]
    np.testing.assert_array_equal(model.predict(X), expected)
    assert model.get_params()["pos_label"] == 1


@pytest.mark.parametrize("cls", BINARY)
def test_a_refused_first_label_leaves_no_model(cls):
    model = cls()
    with pytest.raises(ValueError, match="give all classes to the first"):
        model.partial_fit([1.0, 2.0], "spam")
    model.partial_fit([1.0, 2.0], "spam", classes=["ham", "spam"])
    assert model.classes_.tolist() == ["ham", "spam"]
