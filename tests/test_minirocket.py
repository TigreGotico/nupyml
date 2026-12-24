"""MiniRocket, against a direct loop over its definition, hand-computed
dilations, values stored from aeon and scikit-learn's ridge classifier."""
import numpy as np
import pytest
from sklearn.linear_model import RidgeClassifier as SkRidge, RidgeClassifierCV
from sklearn.preprocessing import StandardScaler as SkScaler

import nupyml
from nupyml.tsclass import MiniRocket, MiniRocketClassifier

PHI = (1 + 5 ** 0.5) / 2
TRIPLES = [(a, b, c) for a in range(9) for b in range(a + 1, 9)
           for c in range(b + 1, 9)]


def _integers(n_series, length, seed=0):
    """Integer series, so that each convolution is exact and ties are real."""
    return np.random.RandomState(seed).randint(-20, 21, (n_series, length)).astype(float)


def _convolution(x, triple, dilation):
    """Dilated, zero-padded convolution, one term at a time."""
    out = np.zeros(len(x))
    for t in range(len(x)):
        for j in range(9):
            at = t + (j - 4) * dilation
            if 0 <= at < len(x):
                out[t] += (2.0 if j in triple else -1.0) * x[at]
    return out


def _quantile(values, level):
    """Linear interpolation between the two nearest order statistics."""
    ordered = np.sort(values)
    position = level * (len(ordered) - 1)
    low = int(np.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _brute_force(train, X, dilations, counts):
    biases, columns, start = [], [], 0
    for i, (d, count) in enumerate(zip(dilations, counts)):
        for k, triple in enumerate(TRIPLES):
            trimmed = (i + k) % 2 == 1
            fitted = _convolution(train, triple, d)
            outputs = [_convolution(x, triple, d) for x in X]
            if trimmed:
                outputs = [o[4 * d:len(o) - 4 * d] for o in outputs]
            for _ in range(count):
                start += 1
                bias = _quantile(fitted, start * PHI % 1)
                biases.append(bias)
                columns.append([np.mean(o > bias) for o in outputs])
    return np.array(biases), np.array(columns).T


# length 33 gives a largest exponent of log2(32 / 8) = 2
@pytest.mark.parametrize("n_features,max_dilations,dilations,counts", [
    (84 * 4, 32, [1, 2, 4], [2, 1, 1]),   # exponents 0, 2/3, 4/3, 2
    (84 * 2, 32, [1, 4], [1, 1]),         # exponents 0, 2
    (84 * 5, 2, [1, 4], [3, 2]),          # 2.5 each, rounded down, one left over
    (84 * 3 + 80, 1, [1], [3]),           # rounded down to a multiple of 84
    (84 * 7, 4, [1, 2, 4], [4, 2, 1]),    # 1.75 each: 3, 1, 1, then one more for the first two
])
def test_dilations_and_bias_counts(n_features, max_dilations, dilations, counts):
    model = MiniRocket(n_features, max_dilations).fit(_integers(3, 33))
    assert model.dilations_.tolist() == dilations
    assert model.n_biases_per_dilation_.tolist() == counts
    assert model.n_features_out_ == 84 * sum(counts) == len(model.biases_)


@pytest.mark.parametrize("length,n_features", [(9, 84), (20, 252), (33, 336)])
def test_features_match_the_definition(length, n_features):
    train = _integers(1, length)
    X = np.vstack([train, _integers(3, length, seed=1)])
    model = MiniRocket(n_features).fit(train)
    biases, features = _brute_force(train[0], X, model.dilations_,
                                    model.n_biases_per_dilation_)
    np.testing.assert_allclose(model.biases_, biases, rtol=0, atol=1e-9)
    np.testing.assert_allclose(model.transform(X), features, rtol=0, atol=1e-12)


def test_values_stored_from_aeon():
    """aeon 1.7.0, ``MiniRocket(n_kernels=168)`` fitted on one series. With one
    training series no choice is random, so biases and features must agree. aeon
    works in float32."""
    i = np.arange(23)
    train = ((i * i + 3 * i) % 11 - 5).astype(float)
    test = ((7 * i) % 13 - 6).astype(float)
    model = MiniRocket(168, random_state=0).fit(train[None])
    columns = [0, 1, 40, 83, 84, 100, 125, 167]
    np.testing.assert_allclose(
        model.biases_[columns],
        [6.0, -9.613, -2.0, 15.6341, -1.2764, -5.7285, 12.1413, 6.2536],
        rtol=0, atol=1e-4)
    np.testing.assert_allclose(
        model.transform(np.stack([train, test]))[:, columns],
        [[0.347826, 0.733333, 0.608696, 0.066667, 0.571429, 0.571429, 0.130435, 0.173913],
         [0.217391, 0.666667, 0.565217, 0.266667, 0.428571, 0.285714, 0.086957, 0.478261]],
        rtol=0, atol=1e-6)


def test_each_set_of_biases_comes_from_one_training_series():
    X = _integers(4, 20)
    model = MiniRocket(84, random_state=3).fit(X)
    d = model.dilations_[0]
    level = np.arange(1, 85) * PHI % 1
    source = []
    for k, triple in enumerate(TRIPLES):
        matches = [n for n, x in enumerate(X) if np.isclose(
            _quantile(_convolution(x, triple, d), level[k]), model.biases_[k])]
        assert matches
        source.append(matches[0])
    assert len(set(source)) == len(X)


def test_the_seed_fixes_the_biases():
    X = _integers(10, 30)
    first = MiniRocket(168, random_state=1).fit(X).biases_
    assert np.array_equal(first, MiniRocket(168, random_state=1).fit(X).biases_)
    assert not np.array_equal(first, MiniRocket(168, random_state=2).fit(X).biases_)


def test_batches_do_not_change_the_features():
    X = _integers(150, 25)
    model = MiniRocket(84, random_state=0).fit(X)
    rows = np.vstack([model.transform(x[None]) for x in X])
    np.testing.assert_array_equal(model.transform(X), rows)


def test_a_constant_series_and_an_empty_table():
    model = MiniRocket(168, random_state=0).fit(np.zeros((2, 12)))
    assert np.all(model.biases_ == 0)
    assert np.all(model.transform(np.zeros((3, 12))) == 0)    # PPV is strict
    assert model.transform(np.zeros((0, 12))).shape == (0, 168)


@pytest.mark.parametrize("params,X,match", [
    ({}, np.zeros((3, 8)), "at least 9 points"),
    ({}, np.zeros((0, 12)), "at least one series"),
    ({"n_features": 83}, np.zeros((3, 12)), "n_features"),
    ({"max_dilations_per_kernel": 0}, np.zeros((3, 12)), "max_dilations"),
    ({}, np.full((3, 12), np.nan), "NaN"),
    ({}, np.zeros(12), "2D"),
])
def test_bad_input_to_fit(params, X, match):
    with pytest.raises(ValueError, match=match):
        MiniRocket(**params).fit(X)


def test_bad_input_to_transform():
    model = MiniRocket(84).fit(_integers(3, 12))
    with pytest.raises(ValueError, match="fit saw 12"):
        model.transform(np.zeros((2, 13)))
    with pytest.raises(ValueError, match="NaN"):
        model.transform(np.full((2, 12), np.nan))


@pytest.mark.parametrize("n_classes,n_series", [(2, 30), (3, 45), (2, 200)])
def test_classifier_is_ridge_on_standardised_features(n_classes, n_series):
    """Fewer series than features, and more, give scikit-learn's ridge model."""
    X = _integers(n_series + 20, 24)
    y = np.arange(n_series) % n_classes
    clf = MiniRocketClassifier(n_features=84, alpha=2.0, random_state=0)
    clf.fit(X[:n_series], y)
    F = MiniRocket(84, random_state=0).fit(X[:n_series]).transform(X)
    mean, std = F[:n_series].mean(axis=0), F[:n_series].std(axis=0)
    F = (F - mean) / np.where(std == 0, 1.0, std)
    reference = SkRidge(alpha=2.0).fit(F[:n_series], y)
    np.testing.assert_allclose(clf.decision_function(X),
                               reference.decision_function(F), atol=1e-8)
    np.testing.assert_array_equal(clf.predict(X), reference.predict(F))


@pytest.mark.parametrize("n_classes,n_series,noise", [
    (2, 30, 1.0), (3, 45, 3.0), (2, 200, 3.0)])
def test_default_penalty_is_the_leave_one_out_choice(n_classes, n_series, noise):
    """scikit-learn's RidgeClassifierCV on the grid of the authors, who scale
    each feature to norm 1 where this class scales it to variance 1."""
    rng = np.random.RandomState(0)
    y = np.arange(n_series + 20) % n_classes
    t = np.linspace(0, 1, 24)
    X = np.sin(2 * np.pi * (y[:, None] + 2) * t) + noise * rng.randn(len(y), 24)
    clf = MiniRocketClassifier(n_features=84, random_state=0).fit(X[:n_series], y[:n_series])
    F = clf.transformer_.transform(X)
    F = SkScaler().fit(F[:n_series]).transform(F)
    reference = RidgeClassifierCV(alphas=n_series * np.logspace(-3, 3, 10))
    reference.fit(F[:n_series], y[:n_series])
    assert clf.alpha_ == pytest.approx(reference.alpha_)
    np.testing.assert_allclose(clf.decision_function(X),
                               reference.decision_function(F), atol=1e-8)


def test_wrong_labels_do_not_break_the_default_model():
    """A fifth of the training labels is wrong. A penalty of 1 follows them."""
    rng = np.random.RandomState(0)
    y = np.arange(600) % 2
    t = np.linspace(0, 1, 64)
    X = np.sin(2 * np.pi * (np.where(y, 6, 5)[:, None] * t + rng.rand(600, 1)))
    X += rng.randn(600, 64)
    noisy = np.where(rng.rand(300) < 0.2, 1 - y[:300], y[:300])

    def accuracy(alpha):
        clf = MiniRocketClassifier(n_features=1680, alpha=alpha, random_state=0)
        return (clf.fit(X[:300], noisy).predict(X[300:]) == y[300:]).mean()
    assert accuracy(None) > 0.95
    assert accuracy(1.0) < 0.9


def test_classifier_gives_its_parameters_to_the_transform():
    X = _integers(6, 33)
    clf = MiniRocketClassifier(n_features=84 * 4, max_dilations_per_kernel=1,
                               random_state=5).fit(X, [0, 1] * 3)
    alone = MiniRocket(84 * 4, 1, random_state=5).fit(X)
    np.testing.assert_array_equal(clf.transformer_.biases_, alone.biases_)
    assert clf.transformer_.dilations_.tolist() == [1]      # 32 would give 1, 2 and 4
    assert clf.transformer_.n_features_out_ == 84 * 4


def test_a_feature_that_is_constant_in_training():
    """Clean series give features that are equal in every training row, and
    their mean has a rounding error. The model must still be scikit-learn's."""
    rng = np.random.RandomState(0)
    y = np.arange(220) % 2
    t = np.linspace(0, 1, 20)
    X = np.sin(2 * np.pi * np.where(y, 9, 3)[:, None] * t) + 0.02 * rng.randn(220, 20)
    clf = MiniRocketClassifier(alpha=1.0, random_state=0).fit(X[:20], y[:20])
    F = clf.transformer_.transform(X)
    assert ((np.ptp(F[:20], axis=0) == 0) & (F[:20].std(axis=0) > 0)).any()
    scaler = SkScaler().fit(F[:20])
    reference = SkRidge().fit(scaler.transform(F[:20]), y[:20])
    np.testing.assert_allclose(clf.decision_function(X),
                               reference.decision_function(scaler.transform(F)), atol=1e-8)
    np.testing.assert_array_equal(clf.predict(X[20:]), y[20:])


def test_classifier_finds_a_bump_at_a_random_place():
    rng = np.random.RandomState(0)
    y = np.arange(120) % 2
    X = 0.2 * rng.randn(120, 64)
    for row, label in zip(X, y):
        at = rng.randint(5, 50)
        # the same area for both classes: one wide bump or two narrow ones
        if label:
            row[at:at + 8] += 1.5
        else:
            row[[at, at + 1, at + 2, at + 3]] += 1.5
            row[[at + 7, at + 8, at + 9, at + 10]] += 1.5
    clf = MiniRocketClassifier(n_features=840, random_state=0).fit(X[:80], y[:80])
    assert (clf.predict(X[80:]) == y[80:]).mean() > 0.9


def test_save_and_load(tmp_path):
    X = _integers(12, 20)
    y = np.array(["a", "b"] * 6)
    clf = MiniRocketClassifier(n_features=168, random_state=0).fit(X, y)
    nupyml.save(clf, tmp_path / "model")
    loaded = nupyml.load(tmp_path / "model")
    np.testing.assert_array_equal(loaded.decision_function(X), clf.decision_function(X))
    np.testing.assert_array_equal(loaded.transformer_.transform(X),
                                  clf.transformer_.transform(X))


def test_one_class_and_one_series():
    X = _integers(5, 20)
    clf = MiniRocketClassifier(n_features=84).fit(X, np.full(5, 7))
    np.testing.assert_array_equal(clf.predict(X), np.full(5, 7))
    one = MiniRocketClassifier(n_features=84).fit(X[:1], [3])
    np.testing.assert_array_equal(one.predict(X), np.full(5, 3))
