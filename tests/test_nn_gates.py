"""Gates and weight normalisations: gradcheck and stored values of torch 2.16.0.

The torch values come from a script with the same inputs and weights:
``torch.nn.PReLU``, ``parametrizations.weight_norm`` and
``utils.spectral_norm`` (100 power iterations), and ``softmax`` of the logits
plus the same Gumbel noise.
"""
import pickle

import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck


def inputs():
    rng = np.random.RandomState(0)
    x = rng.normal(size=(3, 4))
    w = rng.normal(size=(4, 2))
    b = rng.normal(size=2)
    return rng, x, w, b


def linear(w, b):
    layer = nn.Linear(*w.shape, rng=0)
    layer.weight.data = w.copy()
    layer.bias.data = b.copy()
    return layer


def check(layer, *x):
    tensors = [Tensor(a, requires_grad=True) for a in x]
    n = len(tensors)
    assert gradcheck(lambda *a: layer(*a[:n]), tensors + layer.parameters(),
                     rtol=1e-3, atol=1e-5)


def test_prelu_matches_torch():
    _, x, _, _ = inputs()
    layer = nn.PReLU(4)
    layer.weight.data = np.array([0.1, 0.2, 0.3, 0.4])
    y = layer(Tensor(x))
    np.testing.assert_allclose(y.data, [
        [1.76405235, 0.40015721, 0.97873798, 2.2408932],
        [1.86755799, -0.19545558, 0.95008842, -0.06054288],
        [-0.01032189, 0.4105985, 0.14404357, 1.45427351]], atol=1e-8)
    (y ** 2).sum().backward()
    np.testing.assert_allclose(layer.weight.grad, [0.00213083, 0.38202882, 0, 0.0183272],
                               atol=1e-8)
    check(layer, x)


def test_prelu_shapes_and_slope():
    assert nn.PReLU()(Tensor(np.array([[-4.0, 2.0]]))).data.tolist() == [[-1.0, 2.0]]
    images = np.random.RandomState(1).normal(size=(2, 3, 4, 4))
    layer = nn.PReLU(3, init=0.5)
    np.testing.assert_allclose(layer(Tensor(images)).data,
                               np.where(images > 0, images, 0.5 * images))
    check(layer, images)


def test_maxout_is_the_largest_piece():
    _, x, _, _ = inputs()
    layer = nn.Maxout(4, 3, pieces=5, rng=0)
    pieces = x @ layer.linear.weight.data + layer.linear.bias.data
    expected = [[max(row[5 * i:5 * i + 5]) for i in range(3)] for row in pieces]
    np.testing.assert_allclose(layer(Tensor(x)).data, expected)
    check(layer, x)


def test_gumbel_softmax_matches_torch_and_is_straight_through():
    rng, x, _, _ = inputs()
    state = rng.get_state()
    target = np.arange(12.0).reshape(3, 4)
    logits = Tensor(x, requires_grad=True)
    soft = nn.gumbel_softmax(logits, tau=0.5, rng=rng)
    np.testing.assert_allclose(soft.data, [
        [0.71290287, 0.00198647, 0.03772528, 0.24738539],
        [0.99992775, 1.32e-06, 6.404e-05, 6.89e-06],
        [0.00153266, 0.02705088, 0.10486718, 0.86654928]], atol=1e-8)
    expected_grad = [[-1.16858067, 0.00071674, 0.08906235, 1.07880158],
                     [-0.00030011, 2.63e-06, 0.00025613, 4.135e-05],
                     [-0.00869457, -0.09935425, -0.17542876, 0.28347759]]
    (soft * target).sum().backward()
    np.testing.assert_allclose(logits.grad, expected_grad, atol=1e-8)
    # hard: a one-hot value with the gradient of the soft sample
    rng.set_state(state)
    logits = Tensor(x, requires_grad=True)
    hard = nn.gumbel_softmax(logits, tau=0.5, hard=True, rng=rng)
    assert hard.data.tolist() == np.eye(4)[soft.data.argmax(axis=1)].tolist()
    (hard * target).sum().backward()
    np.testing.assert_allclose(logits.grad, expected_grad, atol=1e-8)


def test_gumbel_softmax_frequencies_and_eval_mode():
    p = np.array([0.6, 0.3, 0.1])
    layer = nn.GumbelSoftmax(hard=True, rng=0)
    draws = layer(Tensor(np.tile(np.log(p), (20000, 1))))
    np.testing.assert_allclose(draws.data.mean(axis=0), p, atol=0.01)
    assert layer.eval()(Tensor(np.log(p)[None])).data.tolist() == [[1, 0, 0]]
    x = np.random.RandomState(0).normal(size=(2, 3))
    assert gradcheck(lambda a: nn.gumbel_softmax(a, tau=0.7, rng=3), [Tensor(x, requires_grad=True)])


def test_film_scales_and_shifts_each_feature_map():
    rng = np.random.RandomState(0)
    x, c = rng.normal(size=(2, 3, 2, 2)), rng.normal(size=(2, 5))
    layer = nn.FiLM(5, 3, rng=0)
    gamma = 1 + c @ layer.gamma.weight.data + layer.gamma.bias.data
    beta = c @ layer.beta.weight.data + layer.beta.bias.data
    expected = gamma[:, :, None, None] * x + beta[:, :, None, None]
    np.testing.assert_allclose(layer(Tensor(x), Tensor(c)).data, expected)
    check(layer, x, c)
    for part in (layer.gamma, layer.beta):
        part.weight.data[:] = 0
    np.testing.assert_array_equal(layer(Tensor(x), Tensor(c)).data, x)


def test_rezero_starts_as_identity():
    _, x, _, _ = inputs()
    layer = nn.ReZero(nn.Linear(4, 4, rng=0))
    np.testing.assert_array_equal(layer(Tensor(x)).data, x)
    layer.alpha.data[:] = 0.5
    np.testing.assert_allclose(
        layer(Tensor(x)).data, x + 0.5 * (x @ layer.layer.weight.data + layer.layer.bias.data))
    check(layer, x)


def test_scale_norm_matches_torch():
    _, x, _, _ = inputs()
    layer = nn.ScaleNorm(4)
    assert layer.g.data.tolist() == [2.0]
    np.testing.assert_allclose(layer(Tensor(x)).data, [
        [1.15993732, 0.2631199, 0.64356067, 1.47347989],
        [1.6120584, -0.84357703, 0.82010734, -0.13065011],
        [-0.13568205, 0.53973521, 0.18934649, 1.91165483]], atol=1e-8)
    assert not layer(Tensor(np.zeros((1, 4)))).data.any()
    check(layer, x)


def test_weight_norm_matches_torch():
    _, x, w, b = inputs()
    layer = nn.WeightNorm(linear(w, b))
    # the start keeps the weight
    np.testing.assert_allclose(layer.layer.weight.data, w)
    layer.g.data[:] = 2.0
    out = layer(Tensor(x))
    np.testing.assert_allclose(out.data, [
        [1.6273755, -3.07537977], [0.12457024, 0.30637572], [-1.67448098, -1.76795664]],
        atol=1e-8)
    (out ** 2).sum().backward()
    np.testing.assert_allclose(layer.g.grad, [[5.66552205, 15.64293932]], atol=1e-8)
    np.testing.assert_allclose(layer.v.grad, [
        [4.65946283, -23.95795475], [-1.97775886, -21.15288263],
        [-2.11376475, -5.40373283], [1.56502611, -10.37897459]], atol=1e-8)
    check(layer, x)


def test_spectral_norm_matches_torch():
    _, x, w, b = inputs()
    layer = nn.SpectralNorm(linear(w, b), n_power_iterations=100, rng=0)
    assert np.linalg.norm(layer.layer.weight.data, 2) == pytest.approx(1)
    out = layer(Tensor(x))
    np.testing.assert_allclose(out.data, [
        [-0.47915593, -0.34083973], [-1.22468132, 0.56101502], [-2.11717111, 0.00782704]],
        atol=1e-6)
    (out ** 2).sum().backward()
    np.testing.assert_allclose(layer.weight.grad, [
        [-1.77749862, 0.27993246], [0.95116269, -0.88501263],
        [0.90218778, -0.22925227], [-3.57841064, -1.07378416]], atol=1e-6)
    layer.eval()
    check(layer, x)


def test_spectral_norm_iterates_in_training_only():
    w = np.random.RandomState(0).normal(size=(6, 4))
    layer = nn.SpectralNorm(linear(w, np.zeros(4)), rng=0)
    layer.weight.data = w[:, ::-1] * 3
    u = layer.u.copy()
    layer.eval()(Tensor(np.ones((1, 6))))
    np.testing.assert_array_equal(layer.u, u)
    layer.train()
    for _ in range(200):
        layer(Tensor(np.ones((1, 6))))
    assert np.linalg.norm(layer.layer.weight.data, 2) == pytest.approx(1)


def test_weight_norms_of_a_convolution():
    images = np.random.RandomState(0).normal(size=(2, 2, 4, 4))
    plain = nn.Conv2d(2, 3, 3, rng=0)
    expected = plain(Tensor(images)).data.copy()
    normed = nn.WeightNorm(plain)
    np.testing.assert_allclose(normed(Tensor(images)).data, expected)
    assert normed.g.shape == (3, 1, 1, 1)
    spectral = nn.SpectralNorm(nn.Conv2d(2, 3, 3, rng=0), rng=0, n_power_iterations=50)
    spectral(Tensor(images))
    matrix = spectral.layer.weight.data.reshape(3, -1)
    assert np.linalg.norm(matrix, 2) == pytest.approx(1)
    with pytest.raises(ValueError):
        nn.WeightNorm(nn.Embedding(3, 2))


def layers():
    _, _, w, b = inputs()
    return [nn.PReLU(4), nn.Maxout(4, 2, rng=0), nn.GumbelSoftmax(rng=0),
            nn.ReZero(nn.Linear(4, 4, rng=0)), nn.ScaleNorm(4),
            nn.WeightNorm(linear(w, b)), nn.SpectralNorm(linear(w, b), rng=0)]


@pytest.mark.parametrize("index", range(7))
def test_state_dict_restores_the_output(index):
    _, x, _, _ = inputs()
    source, target = layers()[index], layers()[index]
    for p in source.parameters():
        p.data = p.data + 0.3
    source(Tensor(x))
    target.load_state_dict(source.state_dict())
    np.testing.assert_allclose(target.eval()(Tensor(x)).data, source.eval()(Tensor(x)).data)


def test_film_state_dict_and_two_layers_of_one_seed():
    film = nn.FiLM(3, 4, rng=0)
    assert set(film.state_dict()) == {"gamma.weight", "gamma.bias", "beta.weight", "beta.bias"}
    assert not np.array_equal(film.gamma.weight.data, film.beta.weight.data)


@pytest.mark.parametrize("cls,kwargs", [(nn.WeightNorm, {}), (nn.SpectralNorm, {"rng": 0})])
def test_a_normalised_layer_pickles_before_and_after_a_call(cls, kwargs):
    x = Tensor(np.random.RandomState(1).normal(size=(5, 6)))
    layer = cls(nn.Linear(6, 4, rng=0), **kwargs)
    for _ in range(2):
        copy = pickle.loads(pickle.dumps(layer)).eval()
        np.testing.assert_array_equal(copy(x).data, layer.eval()(x).data)
        layer.train()(x)


@pytest.mark.parametrize("cls", [nn.WeightNorm, nn.SpectralNorm])
def test_a_second_normalisation_of_one_layer_raises(cls):
    layer = nn.Linear(6, 4, rng=0)
    nn.WeightNorm(layer)
    with pytest.raises(ValueError, match="already"):
        cls(layer)


def test_scale_norm_floor_is_eps():
    """A norm of 1e-4 is above ``eps = 1e-5``, so the output has the length g."""
    out = nn.ScaleNorm(3)(np.array([[1e-4, 0.0, 0.0]]))
    np.testing.assert_allclose(out.data, [[np.sqrt(3), 0, 0]])
