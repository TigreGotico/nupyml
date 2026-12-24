"""HyperdimensionalClassifier against counts made by hand on its random vectors."""
import numpy as np
import pytest

from nupyml.base import clone
from nupyml.neighbors import HyperdimensionalClassifier
from nupyml.persistence import load, save
from nupyml.utils.estimator_checks import check_estimator

# 3 classes, 3 features; the third feature is constant.
X = np.array([[0.0, 10.0, 7.0], [1.0, 30.0, 7.0], [4.0, 20.0, 7.0],
              [3.0, 50.0, 7.0], [2.0, 40.0, 7.0], [4.0, 10.0, 7.0]])
y = np.array(["b", "a", "c", "a", "c", "b"])
QUERIES = np.array([[0.4, 12.0, 7.0], [3.6, 49.0, 9.0], [-5.0, 99.0, 0.0]])
# 5 levels on [0, 4], [10, 50] and the constant 7, worked out by hand.
X_LEVELS = [[0, 0, 0], [1, 2, 0], [4, 1, 0], [3, 4, 0], [2, 3, 0], [4, 0, 0]]
QUERY_LEVELS = [[0, 0, 0], [4, 4, 0], [0, 4, 0]]


def _model(**params):
    params = {"n_components": 64, "n_levels": 5, "random_state": 0, **params}
    return HyperdimensionalClassifier(**params)


def _record(model, levels):
    """Sum of name times level vector, one component at a time."""
    names = model.feature_vectors_.tolist()
    table = model.level_vectors_.tolist()
    return [sum(names[j][k] * table[level][k] for j, level in enumerate(levels))
            for k in range(model.n_components)]


def _cosine(a, b):
    dot = sum(p * q for p, q in zip(a, b))
    return dot / (sum(p * p for p in a) * sum(q * q for q in b)) ** 0.5


def _brute_force(model):
    classes = {}
    for levels, label in zip(X_LEVELS, y):
        total = classes.setdefault(label, [0] * model.n_components)
        classes[label] = [t + v for t, v in zip(total, _record(model, levels))]
    sums = [classes[label] for label in ("a", "b", "c")]
    sims = [[_cosine(_record(model, q), c) for c in sums] for q in QUERY_LEVELS]
    return sums, np.array(sims)


def test_matches_counts_made_component_by_component():
    model = _model().fit(X, y)
    sums, sims = _brute_force(model)
    np.testing.assert_array_equal(model.encode(QUERIES),
                                  [_record(model, q) for q in QUERY_LEVELS])
    np.testing.assert_array_equal(model.class_vectors_, sums)
    np.testing.assert_allclose(model.decision_function(QUERIES), sims, rtol=1e-12)
    np.testing.assert_array_equal(model.predict(QUERIES),
                                  np.array(["a", "b", "c"])[sims.argmax(axis=1)])


@pytest.mark.parametrize("n_components, n_levels", [(64, 5), (1001, 7), (10, 21)])
def test_level_vectors_move_apart_in_equal_steps(n_components, n_levels):
    model = _model(n_components=n_components, n_levels=n_levels).fit(X, y)
    levels = model.level_vectors_
    assert set(np.unique(levels)) <= {-1, 1}
    assert set(np.unique(model.feature_vectors_)) <= {-1, 1}
    half = n_components // 2
    flips = [round(i * half / (n_levels - 1)) for i in range(n_levels)]
    for i in range(n_levels):
        for j in range(n_levels):
            assert np.sum(levels[i] != levels[j]) == abs(flips[i] - flips[j])
    assert np.sum(levels[0] != levels[-1]) == half


def test_similarity_is_linear_in_the_level():
    # One feature: a row at level t agrees with level 0 on 1 - t/8 of the dot
    # product and with level 8 on t/8, because the ends are orthogonal.
    model = _model(n_components=64, n_levels=9).fit([[0.0], [8.0]], [0, 1])
    t = np.arange(9.0)
    np.testing.assert_allclose(model.decision_function(t[:, None]),
                               t / 8 - (1 - t / 8), rtol=1e-12)
    np.testing.assert_array_equal(model.predict([[3.0], [5.0]]), [0, 1])


def test_value_goes_to_the_nearest_level():
    model = _model().fit([[0.0], [4.0]], [0, 1])
    levels = model.level_vectors_ * model.feature_vectors_[0]
    np.testing.assert_array_equal(
        model.encode([[1.49], [1.5], [2.51], [-1.0], [9.0]]),
        levels[[1, 2, 3, 0, 4]])


def test_each_feature_has_its_own_name_vector():
    # Rows (0, 4) and (4, 0) differ only in which feature has which value. The
    # end levels are orthogonal and so are two random names, so each row has a
    # cosine near 1 with its own class and near 0 with the other class.
    model = _model(n_components=10000).fit([[0.0, 4.0], [4.0, 0.0]], [0, 1])
    names = model.feature_vectors_.astype(int)
    assert abs(names[0] @ names[1]) / 10000 < 0.05
    np.testing.assert_allclose(model.decision_function([[0.0, 4.0], [4.0, 0.0]]),
                               [-1.0, 1.0], atol=0.05)
    np.testing.assert_array_equal(model.predict([[0.0, 4.0], [4.0, 0.0]]), [0, 1])


def test_second_fit_starts_again():
    model = _model().fit(X[:, :2], y)
    model.fit(X, y)
    np.testing.assert_array_equal(model.class_vectors_,
                                  _model().fit(X, y).class_vectors_)


def test_a_range_above_the_largest_float_is_refused():
    with pytest.raises(ValueError, match="largest float"):
        _model().fit([[-1.7e308], [1.7e308]], [0, 1])


def test_batches_do_not_change_the_result():
    rng = np.random.RandomState(1)
    data, labels = rng.rand(600, 4), rng.randint(0, 3, 600)
    model = _model().fit(data, labels)
    encoded = model.encode(data)
    np.testing.assert_array_equal(
        model.class_vectors_, [encoded[labels == c].sum(axis=0) for c in range(3)])
    np.testing.assert_allclose(
        model.decision_function(data),
        np.vstack([model.decision_function(row[None]) for row in data]),
        rtol=1e-12)


def test_separated_blobs():
    rng = np.random.RandomState(0)
    centres = np.array([[0, 0, 0, 0], [5, 5, 0, 0], [0, 5, 5, 5]])
    labels = np.repeat([0, 1, 2], 60)
    data = centres[labels] + rng.normal(size=(180, 4)) * 0.5
    model = _model(n_components=2000, n_levels=21).fit(data[::2], labels[::2])
    assert model.score(data[1::2], labels[1::2]) > 0.95


def test_one_row_one_class_and_ties():
    one = _model().fit([[1.0, 2.0]], ["only"])
    assert list(one.predict([[5.0, -5.0]])) == ["only"]
    # Constant columns give two equal class vectors: the first class wins.
    tied = _model().fit([[1.0], [1.0]], [3, 4])
    assert list(tied.predict([[1.0]])) == [3]
    assert tied.decision_function([[1.0]])[0] == 0.0


def test_seed_decides_the_vectors():
    first, again = _model().fit(X, y), clone(_model()).fit(X, y)
    other = _model(random_state=1).fit(X, y)
    np.testing.assert_array_equal(first.class_vectors_, again.class_vectors_)
    np.testing.assert_array_equal(first.feature_vectors_, again.feature_vectors_)
    assert not np.array_equal(first.feature_vectors_, other.feature_vectors_)


def test_save_and_load(tmp_path):
    model = _model().fit(X, y)
    save(model, tmp_path / "model.nupyml")
    restored = load(tmp_path / "model.nupyml")
    np.testing.assert_array_equal(restored.decision_function(QUERIES),
                                  model.decision_function(QUERIES))


def test_bad_input():
    with pytest.raises(ValueError):
        _model(n_levels=1).fit(X, y)
    with pytest.raises(ValueError):
        _model(n_components=1).fit(X, y)
    with pytest.raises(ValueError):
        _model().fit(np.empty((0, 3)), [])
    with pytest.raises(ValueError):
        _model().fit(X, y[:-1])
    for method in ("predict", "decision_function", "encode"):
        with pytest.raises(RuntimeError, match="not fitted"):
            getattr(_model(), method)(X)
    model = _model().fit(X, y)
    for bad in (X[:, :2], X[0], [[np.nan, 1.0, 7.0]]):
        with pytest.raises(ValueError):
            model.predict(bad)
    assert model.predict(np.empty((0, 3))).shape == (0,)


def test_estimator_contract():
    check_estimator(HyperdimensionalClassifier(n_components=512))
