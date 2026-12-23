"""Convolution, pooling and embedding against plain loops and numbers of PyTorch 2.15.0."""
import tracemalloc

import numpy as np
import pytest

from nupyml.autograd import Tensor, gradcheck
from nupyml.autograd import functional as F

KERNELS = [(1, 1), (3, 3), (2, 3), (5, 1), (6, 7)]      # the last one is the image size


def leaf(array, dtype=float):
    return Tensor(np.array(array, dtype), requires_grad=True)


# --- conv2d -----------------------------------------------------------------

def integers(shape, step):
    return (np.arange(np.prod(shape)) * step % 11 - 5.0).reshape(shape)


def test_conv2d_equals_pytorch():
    """``torch.nn.functional.conv2d`` with stride 2 and padding 1, and its gradients."""
    x, w, b = (leaf(integers(*a)) for a in (((1, 2, 4, 5), 7), ((2, 2, 3, 2), 4), ((2,), 3)))
    out = F.conv2d(x, w, b, stride=2, padding=1)
    out.backward(integers(out.shape, 6))
    assert out.data.tolist() == [[[[-28, 31, 40], [29, -16, -97]],
                                  [[8, -4, -75], [5, -58, 60]]]]
    assert x.grad.tolist() == [[[[20, -13, -4, -8, 16], [-1, 31, -5, -14, -31],
                                 [-8, -9, 12, 29, -12], [-7, 0, -12, -20, 27]],
                                [[6, -3, 6, -18, 6], [54, -9, -12, -17, -1],
                                 [6, -15, 6, 25, -16], [-15, -6, 15, 31, -10]]]]
    assert w.grad.tolist() == [[[[-24, 3], [-9, 26], [29, -19]],
                                [[9, 19], [-33, -11], [-39, -23]]],
                               [[[20, -30], [13, -29], [20, 28]],
                                [[-20, 25], [19, -54], [15, -52]]]]
    assert b.grad.tolist() == [-6, 1]


def conv_by_loops(x, w, stride, padding, rng):
    """The output, a random ``g`` and the gradients of ``sum(out * g)``, by patches."""
    p, (kh, kw) = padding, w.shape[2:]
    padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    rows = range(0, padded.shape[2] - kh + 1, stride)
    cols = range(0, padded.shape[3] - kw + 1, stride)
    out = np.empty((len(x), len(w), len(rows), len(cols)))
    g = rng.randn(*out.shape)
    gx, gw = np.zeros_like(padded), np.zeros_like(w)
    for n in range(len(x)):
        for f in range(len(w)):
            for a, i in enumerate(rows):
                for b, j in enumerate(cols):
                    patch = np.s_[n, :, i:i + kh, j:j + kw]
                    out[n, f, a, b] = (padded[patch] * w[f]).sum()
                    gx[patch] += g[n, f, a, b] * w[f]
                    gw[f] += g[n, f, a, b] * padded[patch]
    return g, out, gx[:, :, p:p + x.shape[2], p:p + x.shape[3]], gw


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("padding", [0, 1, 4])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_conv2d_equals_loops(kernel, stride, padding, dtype):
    rng = np.random.RandomState(0)
    data, weight = rng.randn(2, 3, 6, 7), rng.randn(4, 3, *kernel)
    g, *expected = conv_by_loops(data, weight, stride, padding, rng)
    x, w = leaf(data, dtype), leaf(weight, dtype)
    out = F.conv2d(x, w, stride=stride, padding=padding)
    out.backward(g)
    for found, value in zip((out.data, x.grad, w.grad), expected):
        assert found.dtype == dtype
        assert np.allclose(found, value, rtol=0, atol=2e-4 if dtype == "float32" else 1e-11)


@pytest.mark.parametrize("kernel", KERNELS)
def test_conv2d_gradcheck(kernel):
    rng = np.random.RandomState(1)
    x, w, b = leaf(rng.randn(2, 2, 6, 7)), leaf(rng.randn(3, 2, *kernel)), leaf(rng.randn(3))
    assert gradcheck(lambda *a: F.conv2d(*a, stride=2, padding=1), [x, w, b],
                     eps=1e-5, rtol=1e-3, atol=1e-5)


def test_conv2d_keeps_one_copy_of_the_image_on_the_tape():
    """The 9 values of each 3 x 3 patch exist only during a product."""
    x, w = leaf(np.ones((4, 8, 64, 64)), "float32"), leaf(np.ones((8, 8, 3, 3)), "float32")
    tracemalloc.start()
    out = F.conv2d(x, w, padding=1)
    held = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert held < 1.3 * (x.data.nbytes + out.data.nbytes)


def test_windows_are_read_only():
    assert not F._windows(np.zeros((1, 1, 4, 4)), 2, 2, 1).flags.writeable


@pytest.mark.parametrize("function", [lambda x: F.conv2d(x, np.ones((1, 1, 3, 3))),
                                      lambda x: F.max_pool2d(x, 3), lambda x: F.avg_pool2d(x, 3)],
                         ids=["conv2d", "max_pool2d", "avg_pool2d"])
def test_a_window_larger_than_the_image_raises(function):
    with pytest.raises(ValueError, match="larger than"):
        function(leaf(np.ones((1, 1, 2, 2))))


# --- pooling ----------------------------------------------------------------

@pytest.mark.parametrize("size, stride", [(2, None), (3, 1), (3, 2), (2, 3), (1, 1), (6, 1)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pooling_equals_loops(size, stride, dtype):
    """With stride 1 one large pixel is the maximum of several windows."""
    rng = np.random.RandomState(2)
    data, step = rng.randn(2, 3, 6, 7), stride or size
    rows, cols = range(0, 6 - size + 1, step), range(0, 7 - size + 1, step)
    g = rng.randn(2, 3, len(rows), len(cols))
    for pool, reduce in ((F.max_pool2d, np.max), (F.avg_pool2d, np.mean)):
        expected, grad = np.empty(g.shape), np.zeros_like(data)
        for (n, c, a, b), share in np.ndenumerate(g):
            window = np.s_[n, c, rows[a]:rows[a] + size, cols[b]:cols[b] + size]
            expected[n, c, a, b] = reduce(data[window])
            if pool is F.max_pool2d:
                grad[window] += share * (data[window] == data[window].max())
            else:
                grad[window] += share / size ** 2
        x = leaf(data, dtype)
        out = pool(x, size, stride)
        out.backward(g)
        assert out.data.dtype == x.grad.dtype == dtype
        assert np.allclose(out.data, expected, atol=1e-6) and np.allclose(x.grad, grad, atol=1e-5)


# --- embedding --------------------------------------------------------------

@pytest.mark.parametrize("later", [10, -11, 10 ** 12, 5])
def test_embedding_keeps_the_tokens_of_the_forward_pass(later):
    """A change of the index array, to an invalid or a valid token, has no effect."""
    tokens, weight = np.array([1, 2, 3], np.int64), leaf(np.ones((10, 4)))
    out = F.embedding(tokens, weight)
    tokens[0] = later
    out.backward(np.ones((3, 4)))
    assert np.flatnonzero(weight.grad.any(axis=1)).tolist() == [1, 2, 3]


@pytest.mark.parametrize("tokens", [[[1, 2], [2, 7]], [-1, 9, -10, 0, 0], 3, []])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_embedding_adds_the_gradient_of_each_token(tokens, dtype):
    tokens = np.array(tokens, int)
    weight = leaf(np.random.RandomState(3).randn(10, 4), dtype)
    out = F.embedding(tokens, weight)
    g = np.random.RandomState(4).randn(*tokens.shape, 4)
    out.backward(g)
    expected = np.zeros((10, 4))
    for position, token in np.ndenumerate(tokens):
        expected[token] += g[position]
    assert np.array_equal(out.data, weight.data[tokens])
    assert weight.grad.dtype == dtype and np.allclose(weight.grad, expected, atol=1e-6)
