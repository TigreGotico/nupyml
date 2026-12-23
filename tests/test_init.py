"""Orthogonal and layer-sequential unit-variance initial weights."""
import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.nn import init


@pytest.mark.parametrize("shape", [(6, 4), (4, 6), (5, 5), (3, 2, 2, 2), (9, 2, 2, 2)])
def test_orthogonal_has_orthonormal_rows_or_columns(shape):
    w = init.orthogonal(shape, gain=3.0, rng=0)
    assert w.shape == shape
    flat = w.reshape(shape[0], -1)
    gram = flat @ flat.T if flat.shape[0] <= flat.shape[1] else flat.T @ flat
    np.testing.assert_allclose(gram, 9.0 * np.eye(len(gram)), atol=1e-12)


class Net:
    """A ReLU network that gives the output of each linear layer."""

    def __init__(self, sizes, bias=False):
        self.layers = [nn.Linear(a, b, bias=bias, rng=i)
                       for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]
        self.weights = [layer.weight for layer in self.layers]
        self.calls = 0

    def __call__(self, X):
        self.calls += 1
        outputs, h = [], Tensor(X)
        for layer in self.layers:
            outputs.append(layer(h))
            h = outputs[-1].relu()
        return outputs


def batch(scale=1.0):
    rng = np.random.RandomState(0)
    return scale * (rng.normal(size=(200, 12)) @ rng.normal(size=(12, 12)) + 1.0)


def test_each_layer_gets_unit_variance_on_the_batch():
    net = Net([12, 30, 8, 8, 3])
    assert init.lsuv(net.weights, net, batch(), tol=1e-6, rng=0) is net.weights
    # the forward pass again, in numpy
    h = batch()
    for w in net.weights:
        h = h @ w.data
        assert h.var() == pytest.approx(1.0, abs=1e-6)
        h = np.maximum(h, 0)


def test_the_weights_are_scaled_orthonormal_matrices():
    net = Net([12, 30, 8])
    init.lsuv(net.weights, net, batch(), rng=0)
    for w in net.weights:
        gram = w.data @ w.data.T if w.shape[0] <= w.shape[1] else w.data.T @ w.data
        np.testing.assert_allclose(gram, gram[0, 0] * np.eye(len(gram)), atol=1e-12)


def test_the_scale_follows_the_batch():
    small, large = Net([12, 10]), Net([12, 10])
    init.lsuv(small.weights, small, batch(), tol=1e-6, rng=0)
    init.lsuv(large.weights, large, batch(100.0), tol=1e-6, rng=0)
    np.testing.assert_allclose(small.weights[0].data, 100.0 * large.weights[0].data, rtol=1e-6)


def test_tol_and_max_iter_limit_the_work():
    net = Net([12, 10, 10])
    init.lsuv(net.weights, net, batch(), tol=np.inf, rng=0)
    np.testing.assert_allclose(net.weights[0].data.T @ net.weights[0].data, np.eye(10), atol=1e-12)
    net = Net([12, 10, 10], bias=True)
    # a different constant for each unit adds variance that no scale of the weight removes
    net.layers[0].bias.data[:5] = 50.0
    net.calls = 0
    init.lsuv(net.weights, net, batch(), max_iter=4, rng=0)
    assert net.calls == 4 + 2          # the second layer needs one scale and one check


def test_a_constant_output_and_a_wrong_forward_fn_are_refused():
    net = Net([12, 10])
    with pytest.raises(ValueError, match="layer 0 is constant"):
        init.lsuv(net.weights, net, np.zeros((5, 12)))
    with pytest.raises(ValueError, match="returned 1 outputs for 2 weights"):
        init.lsuv([net.weights[0]] * 2, net, batch())


@pytest.mark.parametrize("result, name", [(lambda outputs: None, "NoneType"),
                                          (lambda outputs: outputs[-1], "Tensor")])
def test_a_forward_fn_without_a_list_is_refused(result, name):
    net = Net([12, 10, 2])
    # two rows, so the length of a lone tensor is the number of weights
    with pytest.raises(ValueError, match=f"must return a list .*, not {name}"):
        init.lsuv(net.weights, lambda X: result(net(X)), batch()[:2])


def test_a_batch_with_nan_is_refused():
    net, X = Net([12, 10, 4]), batch()
    X[3, 2] = np.nan
    with pytest.raises(ValueError, match="layer 0 is not finite"):
        init.lsuv(net.weights, net, X)
    assert all(np.isfinite(w.data).all() for w in net.weights)


@pytest.mark.parametrize("variance, scaled", [(1.09, False), (1.2, True), (0.91, False),
                                              (0.8, True)])
def test_a_layer_is_done_when_its_variance_is_within_tol(variance, scaled):
    layer = nn.Linear(1, 1, bias=False, rng=0)          # an orthonormal 1 x 1 weight is 1 or -1
    X = np.sqrt(variance) * np.array([[-1.0], [1.0]])
    init.lsuv([layer.weight], lambda X: [layer(Tensor(X))], X, tol=0.1, rng=0)
    assert abs(layer.weight.data[0, 0]) == pytest.approx(variance ** -0.5 if scaled else 1.0)


def test_lsuv_keeps_the_dtype():
    net = Net([12, 10])
    net.layers[0].astype(np.float32)
    init.lsuv(net.weights, net, batch().astype(np.float32), rng=0)
    assert net.weights[0].dtype == np.float32
