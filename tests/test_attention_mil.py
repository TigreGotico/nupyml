"""Attention MIL (Ilse, Tomczak and Welling, 2018).

The expected values come from equations 7 to 9 and the Bernoulli likelihood of
the paper, written out with loops in this file, and from the MIL assumption
``Y = max_k y_k`` enumerated over all instance labels of small bags.
"""
import itertools

import numpy as np
import pytest

from nupyml import load, nn, save
from nupyml.autograd import Tensor, gradcheck
from nupyml.utils.estimator_checks import check_estimator


def _softmax(scores):
    top = max(scores)
    exp = [np.exp(s - top) for s in scores]
    return [e / sum(exp) for e in exp]


def _pool(H, V, U, w):
    """Equations 7 to 9 for one bag, one instance at a time. V is (L, M)."""
    scores = []
    for h in H:
        score = 0.0
        for row in range(len(w)):
            value = np.tanh(sum(V[row, m] * h[m] for m in range(len(h))))
            if U is not None:
                value *= 1 / (1 + np.exp(-sum(U[row, m] * h[m] for m in range(len(h)))))
            score += w[row] * value
        scores.append(score)
    a = _softmax(scores)
    return sum(a_k * h for a_k, h in zip(a, H)), np.array(a)


def _weights_of(layer):
    """The paper's V, U (None when not gated) and w from a pooling layer."""
    U = None if layer.U is None else layer.U.weight.data.T
    return layer.V.weight.data.T, U, layer.w.weight.data[:, 0]


def _probability(model, bag, arrays=None):
    """P(Y = 1 | bag) of a fitted classifier, from its arrays or from ``arrays``."""
    arrays = model.weights_ if arrays is None else arrays
    h = np.asarray(bag, dtype=float)
    for i in range(len(model.hidden_layer_sizes)):
        key = f"embed.layers.{2 * i}."  # a ReLU follows each linear layer
        h = np.maximum(h @ arrays[key + "weight"] + arrays[key + "bias"], 0)
    U = arrays["pool.U.weight"].T if model.gated else None
    z, _ = _pool(h, arrays["pool.V.weight"].T, U, arrays["pool.w.weight"][:, 0])
    logit = z @ arrays["head.weight"][:, 0] + arrays["head.bias"][0]
    return 1 / (1 + np.exp(-logit))


def _loss(model, arrays, X, y):
    """Mean negative log-likelihood of the bag labels."""
    p = np.array([_probability(model, bag, arrays) for bag in X])
    return -np.mean(np.where(y == 1, np.log(p), np.log(1 - p)))


def _gradient(model, arrays, X, y, step=1e-6):
    """Central differences of ``_loss`` for each entry of each array."""
    grads = {}
    for key, array in arrays.items():
        grads[key] = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            keep = array[index]
            array[index] = keep + step
            up = _loss(model, arrays, X, y)
            array[index] = keep - step
            grads[key][index] = (up - _loss(model, arrays, X, y)) / (2 * step)
            array[index] = keep
    return grads


class _Recorder(np.random.RandomState):
    """Keeps each order of the bags that ``fit`` draws."""

    def permutation(self, x):
        self.orders = [*getattr(self, "orders", []), super().permutation(x)]
        return self.orders[-1]


def _bags(seed=0, n_bags=30, width=3):
    rng = np.random.RandomState(seed)
    y = np.arange(n_bags) % 2
    X = [rng.normal(size=(rng.randint(1, 6), width)) for _ in range(n_bags)]
    for bag, label in zip(X, y):
        bag[-1] += 2.0 * label
    return X, y


@pytest.mark.parametrize("gated", [False, True])
def test_layer_matches_the_equations(gated):
    layer = nn.AttentionMILPooling(3, 5, gated=gated, rng=1)
    H = np.random.RandomState(0).normal(size=(2, 4, 3)) * 2
    z, a = layer(H)
    assert z.shape == (2, 3) and a.shape == (2, 4)
    for bag in range(2):
        want_z, want_a = _pool(H[bag], *_weights_of(layer))
        np.testing.assert_allclose(a.data[bag], want_a, rtol=1e-12)
        np.testing.assert_allclose(z.data[bag], want_z, rtol=1e-12)


def test_order_of_instances_does_not_matter():
    layer = nn.AttentionMILPooling(3, 4, gated=True, rng=0)
    H = np.random.RandomState(1).normal(size=(1, 5, 3))
    order = [3, 0, 4, 2, 1]
    z, a = layer(H)
    z2, a2 = layer(H[:, order])
    np.testing.assert_allclose(z2.data, z.data, rtol=1e-12)
    np.testing.assert_allclose(a2.data, a.data[:, order], rtol=1e-12)


def test_one_instance_and_equal_instances():
    layer = nn.AttentionMILPooling(3, 4, rng=0)
    h = np.array([1.0, -2.0, 0.5])
    z, a = layer(h[None, None])
    assert a.data.tolist() == [[1.0]]
    np.testing.assert_allclose(z.data[0], h)
    z, a = layer(np.tile(h, (1, 4, 1)))
    np.testing.assert_allclose(a.data, 0.25)
    np.testing.assert_allclose(z.data[0], h)


@pytest.mark.parametrize("gated", [False, True])
def test_padding_has_no_effect(gated):
    layer = nn.AttentionMILPooling(3, 4, gated=gated, rng=0)
    H = np.random.RandomState(2).normal(size=(2, 4, 3))
    mask = np.array([[True, True, False, False], [True, True, True, True]])
    z, a = layer(H, mask=mask)
    want_z, want_a = _pool(H[0, :2], *_weights_of(layer))
    np.testing.assert_allclose(z.data[0], want_z, rtol=1e-12)
    np.testing.assert_allclose(a.data[0], [*want_a, 0, 0], rtol=1e-12)


@pytest.mark.parametrize("gated", [False, True])
def test_gradients(gated):
    layer = nn.AttentionMILPooling(3, 4, gated=gated, rng=0)
    mask = np.array([[True, True, False], [True, True, True]])
    H = Tensor(np.random.RandomState(3).normal(size=(2, 3, 3)), requires_grad=True)
    assert gradcheck(lambda x: (layer(x, mask=mask)[0] ** 2).sum(), [H])
    assert gradcheck(lambda x: (layer(x, mask=mask)[1] ** 2).sum(), [H])
    fixed = H.data.copy()
    assert gradcheck(lambda *_: (layer(fixed, mask=mask)[0] ** 2).sum(), list(layer.parameters()))


def test_float32_stays_float32():
    layer = nn.AttentionMILPooling(3, 4, gated=True, rng=0).astype(np.float32)
    mask = np.array([[True, False]])
    z, a = layer(np.ones((1, 2, 3), dtype=np.float32), mask=mask)
    assert z.dtype == np.float32 and a.dtype == np.float32


def test_parameter_count_and_no_bias():
    plain = nn.AttentionMILPooling(3, 4, rng=0)
    gated = nn.AttentionMILPooling(3, 4, gated=True, rng=0)
    assert sum(p.data.size for p in plain.parameters()) == 4 * 3 + 4
    assert sum(p.data.size for p in gated.parameters()) == 2 * 4 * 3 + 4


@pytest.mark.parametrize("H", [np.ones((3, 2)), np.ones((1, 0, 2))])
def test_layer_refuses_a_wrong_shape(H):
    with pytest.raises(ValueError, match="n_bags, n_instances"):
        nn.AttentionMILPooling(2, 3, rng=0)(H)


@pytest.mark.parametrize("mask", [np.ones((1, 3), bool), np.zeros((1, 2), bool)])
def test_layer_refuses_a_wrong_mask(mask):
    with pytest.raises(ValueError, match="mask must be"):
        nn.AttentionMILPooling(2, 3, rng=0)(np.ones((1, 2, 2)), mask=mask)


@pytest.mark.parametrize("gated", [False, True])
def test_probabilities_and_weights_match_the_equations(gated):
    X, y = _bags()
    model = nn.AttentionMILClassifier((4,), 3, gated=gated, max_iter=5, random_state=0).fit(X, y)
    want = np.array([_probability(model, bag) for bag in X])
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba[:, 1], want, rtol=1e-10)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert model.predict(X).tolist() == (want > 0.5).astype(int).tolist()
    weights = model.attention_weights(X)
    assert [len(a) for a in weights] == [len(bag) for bag in X]
    np.testing.assert_allclose([a.sum() for a in weights], 1)


def test_the_loss_is_the_mean_negative_log_likelihood_of_the_bag_labels():
    X, y = _bags(n_bags=11)
    # a step size of 0 keeps the initial weights, so the loss is theirs
    model = nn.AttentionMILClassifier((4,), 3, learning_rate=0.0, alpha=0.0, batch_size=4,
                                      max_iter=1, random_state=0).fit(X, y)
    p = np.array([_probability(model, bag) for bag in X])
    want = -np.mean(np.where(y == 1, np.log(p), np.log(1 - p)))
    np.testing.assert_allclose(model.loss_curve_, [want], rtol=1e-12)


def test_one_epoch_is_adam_on_the_batches_of_the_shuffled_bags():
    """Kingma and Ba (2015), algorithm 1, with ``alpha * weight`` added to the
    gradient, on batches of 4, 4 and 3 bags in the order that ``fit`` drew."""
    X, y = _bags(n_bags=11)
    rate, alpha = 0.01, 0.5

    def fit(**kwargs):
        rng = _Recorder(0)
        model = nn.AttentionMILClassifier((3,), 2, gated=True, batch_size=4, max_iter=1,
                                          random_state=rng, **kwargs).fit(X, y)
        return model, rng.orders

    start, _ = fit(learning_rate=0.0, alpha=0.0)
    model, (order,) = fit(learning_rate=rate, alpha=alpha)
    assert sorted(order) == list(range(11)) and list(order) != list(range(11))
    arrays = {key: array.copy() for key, array in start.weights_.items()}
    mean = {key: 0.0 for key in arrays}
    square = {key: 0.0 for key in arrays}
    total = 0.0
    for step, first in enumerate(range(0, 11, 4), start=1):
        batch = order[first:first + 4]
        bags = [X[i] for i in batch]
        total += _loss(start, arrays, bags, y[batch]) * len(batch)
        grads = _gradient(start, arrays, bags, y[batch])
        for key in arrays:
            g = grads[key] + alpha * arrays[key]
            mean[key] = 0.9 * mean[key] + 0.1 * g
            square[key] = 0.999 * square[key] + 0.001 * g * g
            arrays[key] -= rate * (mean[key] / (1 - 0.9 ** step)) / (
                np.sqrt(square[key] / (1 - 0.999 ** step)) + 1e-8)
    np.testing.assert_allclose(model.loss_curve_, [total / 11], rtol=1e-10)
    for key in arrays:
        np.testing.assert_allclose(model.weights_[key], arrays[key], rtol=0, atol=1e-7)


def test_arrays_have_the_sizes_of_the_parameters():
    X, y = _bags()
    model = nn.AttentionMILClassifier((6, 4), 5, gated=True, max_iter=1, random_state=0).fit(X, y)
    assert {key: array.shape for key, array in model.weights_.items()} == {
        "embed.layers.0.weight": (3, 6), "embed.layers.0.bias": (6,),
        "embed.layers.2.weight": (6, 4), "embed.layers.2.bias": (4,),
        "pool.V.weight": (4, 5), "pool.U.weight": (4, 5), "pool.w.weight": (5, 1),
        "head.weight": (4, 1), "head.bias": (1,)}


def test_initial_weights_follow_glorot_and_biases_are_zero():
    """Section 4 of the paper: Glorot and Bengio (2010) for the weights, 0 for the biases."""
    X, y = _bags(width=12)
    model = nn.AttentionMILClassifier((20,), 16, gated=True, learning_rate=0.0, alpha=0.0,
                                      max_iter=1, random_state=0).fit(X, y)
    for key, array in model.weights_.items():
        if key.endswith("bias"):
            assert not array.any()
        else:
            bound = np.sqrt(6 / sum(array.shape))
            assert 0.8 * bound < np.abs(array).max() <= bound


def test_every_small_bag():
    """All instance labelings of bags with 1 to 4 instances; the bag label is
    their maximum. The model sees the bag label only."""
    rng = np.random.RandomState(0)

    def make(repeats):
        X, instance_labels = [], []
        for _ in range(repeats):
            for size in range(1, 5):
                for labels in itertools.product([0, 1], repeat=size):
                    bag = rng.normal(scale=0.2, size=(size, 2))
                    bag[:, 0] += 3.0 * np.array(labels)
                    X.append(bag)
                    instance_labels.append(np.array(labels))
        return X, instance_labels, np.array([labels.max() for labels in instance_labels])

    X, _, y = make(6)
    model = nn.AttentionMILClassifier((8,), 8, learning_rate=0.01, max_iter=200,
                                      random_state=0).fit(X, y)
    X_new, instance_labels, y_new = make(1)
    assert len(y_new) == 2 + 4 + 8 + 16
    assert model.predict(X_new).tolist() == y_new.tolist()
    for weights, labels in zip(model.attention_weights(X_new), instance_labels):
        if 0 < labels.sum() < len(labels):
            assert weights[labels == 1].min() > weights[labels == 0].max()


def test_string_labels_and_three_dimensional_input():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(20, 3, 2))
    y = np.array(["speech", "noise"] * 10)
    X[y == "speech", 0] += 3
    model = nn.AttentionMILClassifier(learning_rate=0.02, random_state=0).fit(X, y)
    assert model.classes_.tolist() == ["noise", "speech"]
    assert model.predict(X).tolist() == y.tolist()
    np.testing.assert_array_equal(model.decision_function(X) > 0, y == "speech")


def test_no_instance_layers_pools_the_input():
    X, y = _bags()
    model = nn.AttentionMILClassifier((), 3, max_iter=2, random_state=0).fit(X, y)
    assert model.weights_["head.weight"].shape == (3, 1)
    np.testing.assert_allclose(model.predict_proba(X)[:, 1],
                               [_probability(model, bag) for bag in X], rtol=1e-10)


def test_seed_decides_the_model():
    X, y = _bags()
    fit = lambda seed: nn.AttentionMILClassifier(max_iter=3, random_state=seed).fit(X, y)
    np.testing.assert_array_equal(fit(1).decision_function(X), fit(1).decision_function(X))
    assert not np.array_equal(fit(1).decision_function(X), fit(2).decision_function(X))


def test_training_stops_when_the_loss_does_not_fall():
    X, y = _bags()
    model = nn.AttentionMILClassifier(learning_rate=0.0, alpha=0.0, n_iter_no_change=3,
                                      random_state=0).fit(X, y)
    assert model.n_iter_ == 4


def test_training_stops_only_after_epochs_in_a_row():
    X, y = _bags()
    model = nn.AttentionMILClassifier((4,), 3, learning_rate=0.05, batch_size=4, tol=0.0,
                                      n_iter_no_change=3, max_iter=300, random_state=0).fit(X, y)
    curve = np.array(model.loss_curve_)
    no_gain = curve[1:] >= np.minimum.accumulate(curve)[:-1]
    assert model.n_iter_ == len(curve) < 300
    assert no_gain[-3:].all() and no_gain.sum() > 3
    in_a_row = [no_gain[i:i + 3].all() for i in range(len(no_gain) - 2)]
    assert in_a_row.index(True) == len(no_gain) - 3


def test_save_and_load(tmp_path):
    X, y = _bags()
    model = nn.AttentionMILClassifier((5,), 3, gated=True, max_iter=3, random_state=0).fit(X, y)
    save(model, tmp_path / "mil")
    again = load(tmp_path / "mil")
    np.testing.assert_array_equal(again.predict_proba(X), model.predict_proba(X))
    for a, b in zip(again.attention_weights(X), model.attention_weights(X)):
        np.testing.assert_array_equal(a, b)


def test_new_parameters_wait_for_the_next_fit():
    X, y = _bags()
    model = nn.AttentionMILClassifier(max_iter=2, random_state=0).fit(X, y)
    before = model.predict_proba(X)
    model.set_params(hidden_layer_sizes=(3, 3), gated=True, attention_size=2)
    np.testing.assert_array_equal(model.predict_proba(X), before)


def test_check_estimator():
    assert len(check_estimator(nn.AttentionMILClassifier(max_iter=5, random_state=0))) == 13


GOOD = [np.zeros((2, 3)), np.ones((1, 3))]


@pytest.mark.parametrize("X,y,message", [
    ([], [], "no bag"),
    ([np.zeros(3), np.ones((1, 3))], [0, 1], "bag 0 must be"),
    ([np.zeros((0, 3)), np.ones((1, 3))], [0, 1], "bag 0 must be"),
    ([np.ones((1, 3)), np.ones((2, 2))], [0, 1], "bag 1 has 2 features"),
    ([np.ones((1, 3)), np.full((2, 3), np.nan)], [0, 1], "bag 1 holds NaN"),
    (GOOD, [0, 1, 0], "one label for each"),
    (GOOD, [[0], [1]], "one label for each"),
    (GOOD, [0.0, np.nan], "missing value: NaN"),
    (GOOD, [1, 1], "2 classes, not 1"),
    (GOOD + GOOD[:1], [0, 1, 2], "2 classes, not 3"),
])
def test_fit_refuses_bad_input(X, y, message):
    with pytest.raises(ValueError, match=message):
        nn.AttentionMILClassifier(random_state=0).fit(X, y)


@pytest.mark.parametrize("params", [{"batch_size": 0}, {"max_iter": 0}])
def test_fit_refuses_bad_parameters(params):
    with pytest.raises(ValueError, match="1 or more"):
        nn.AttentionMILClassifier(random_state=0, **params).fit(GOOD, [0, 1])


def test_predict_checks_the_width_and_the_fit():
    with pytest.raises(RuntimeError, match="not fitted"):
        nn.AttentionMILClassifier().predict(GOOD)
    model = nn.AttentionMILClassifier(max_iter=1, random_state=0).fit(GOOD, [0, 1])
    with pytest.raises(ValueError, match="expected 3"):
        model.predict([np.ones((2, 4))])
