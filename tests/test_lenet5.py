"""LeNet-5 against a forward pass written with plain loops from the 1998 paper.

LeCun, Bottou, Bengio and Haffner, "Gradient-based learning applied to document
recognition", section II.B: the layer sizes, Table I, the squashing function
and the count of trainable parameters of each layer.
"""
import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck
from nupyml.datasets import load_digits
from nupyml.nn.lenet5 import _Subsampling

# Table I as printed: a row per S2 map, a column per C3 map.
TABLE_I = [
    "X...XXX..XXXX.XX",
    "XX...XXX..XXXX.X",
    "XXX...XXX..X.XXX",
    ".XXX..XXXX..X.XX",
    "..XXX..XXXX.XX.X",
    "...XXX..XXXX.XXX",
]


def squash(a):
    return 1.7159 * np.tanh(2.0 * a / 3.0)


def convolve(x, weight, bias, table=None):
    n_out, n_in, k, _ = weight.shape
    size = x.shape[1] - k + 1
    out = np.zeros((n_out, size, size))
    for o in range(n_out):
        for i in range(size):
            for j in range(size):
                total = bias[o]
                for m in range(n_in):
                    if table is not None and table[m][o] != "X":
                        continue
                    for u in range(k):
                        for v in range(k):
                            total += weight[o, m, u, v] * x[m, i + u, j + v]
                out[o, i, j] = squash(total)
    return out


def subsample(x, weight, bias):
    channels, h, w = x.shape
    out = np.zeros((channels, h // 2, w // 2))
    for c in range(channels):
        for i in range(h // 2):
            for j in range(w // 2):
                total = (x[c, 2 * i, 2 * j] + x[c, 2 * i, 2 * j + 1]
                         + x[c, 2 * i + 1, 2 * j] + x[c, 2 * i + 1, 2 * j + 1])
                out[c, i, j] = squash(weight[c] * total + bias[c])
    return out


def loop_forward(state, image):
    x = convolve(image[None], state["c1.weight"], state["c1.bias"])
    assert x.shape == (6, 28, 28)
    x = subsample(x, state["s2.weight"].ravel(), state["s2.bias"].ravel())
    assert x.shape == (6, 14, 14)
    x = convolve(x, state["c3.weight"], state["c3.bias"], TABLE_I)
    assert x.shape == (16, 10, 10)
    x = subsample(x, state["s4.weight"].ravel(), state["s4.bias"].ravel())
    assert x.shape == (16, 5, 5)
    x = convolve(x, state["c5.weight"], state["c5.bias"])
    assert x.shape == (120, 1, 1)
    hidden = squash(x.ravel() @ state["f6.weight"] + state["f6.bias"])
    return hidden @ state["output.weight"] + state["output.bias"]


def with_random_state(seed, n_classes=10):
    """A model whose every number is random, the unused C3 weights too."""
    rng = np.random.RandomState(seed)
    model = nn.LeNet5(n_classes, rng=0)
    model.load_state_dict({name: rng.normal(0, 0.15, value.shape)
                           for name, value in model.state_dict().items()})
    return model


def digits32(n):
    images = load_digits().images[:n] / 16.0
    big = np.kron(images, np.ones((4, 4)))
    return -0.1 + 1.275 * big, load_digits().target[:n]


def test_forward_equals_the_loop_version():
    model = with_random_state(1, n_classes=7)
    images = np.random.RandomState(2).uniform(-0.1, 1.175, (2, 32, 32))
    expected = np.stack([loop_forward(model.state_dict(), image) for image in images])
    np.testing.assert_allclose(model(Tensor(images)).data, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model(images[:, None]).data, expected, rtol=1e-10, atol=1e-12)


def test_trainable_parameters_of_each_layer_are_those_of_the_paper():
    model = with_random_state(3)
    model(np.random.RandomState(4).normal(size=(2, 32, 32))).sum().backward()
    counts = {}
    for name, p in model.named_parameters():
        layer = name.split(".")[0]
        counts[layer] = counts.get(layer, 0) + int(np.count_nonzero(p.grad))
    assert counts == {"c1": 156, "s2": 12, "c3": 1516, "s4": 32, "c5": 48120,
                      "f6": 10164, "output": 850}
    assert sum(counts.values()) - counts["output"] == 60000


def test_the_unused_c3_weights_follow_table_i():
    used = np.array([[row[o] == "X" for row in TABLE_I] for o in range(16)])
    model = with_random_state(5)
    model(np.random.RandomState(6).normal(size=(1, 32, 32))).sum().backward()
    assert np.array_equal(np.any(model.c3.weight.grad != 0, axis=(2, 3)), used)
    fresh = nn.LeNet5(rng=0).c3.weight.data
    assert np.array_equal(np.any(fresh != 0, axis=(2, 3)), used)


def test_initial_weights_fill_the_fan_in_range_of_the_paper():
    model = nn.LeNet5(rng=0)
    for weight, fan_in in ((model.c1.weight, 25), (model.c3.weight.data[:6], 75),
                           (model.c3.weight.data[6:15], 100), (model.c3.weight.data[15:], 150),
                           (model.c5.weight, 400), (model.f6.weight, 120),
                           (model.output.weight, 84)):
        largest = np.abs(getattr(weight, "data", weight)).max()
        assert 0.9 * 2.4 / fan_in < largest <= 2.4 / fan_in
    for weight in (model.s2.weight, model.s4.weight):       # a unit reads 4 values
        assert 2.4 / 8 < np.abs(weight.data).max() <= 2.4 / 4
    assert not any(np.any(p.data) for name, p in model.named_parameters() if name.endswith("bias"))


def test_subsampling_gradients():
    rng = np.random.RandomState(0)
    layer = _Subsampling(2, rng)
    layer.bias.data = rng.normal(size=layer.bias.shape)
    x = Tensor(rng.normal(size=(2, 2, 4, 4)), requires_grad=True)
    assert gradcheck(lambda t, w, b: layer(t), [x, layer.weight, layer.bias])


def test_input_gradient():
    model = with_random_state(7, n_classes=3)
    x = Tensor(np.random.RandomState(8).normal(size=(1, 32, 32)), requires_grad=True)
    assert gradcheck(lambda t: model(t), [x])


def test_parameter_gradients_along_random_directions():
    model = with_random_state(9, n_classes=3)
    rng = np.random.RandomState(10)
    x = rng.normal(size=(2, 32, 32))
    mix = rng.normal(size=(2, 3))

    def value():
        return float((model(x).data * mix).sum())

    (model(x) * Tensor(mix)).sum().backward()
    for name, p in model.named_parameters():
        direction = rng.normal(size=p.shape)
        start = p.data.copy()
        p.data = start + 1e-6 * direction
        plus = value()
        p.data = start - 1e-6 * direction
        minus = value()
        p.data = start
        assert (plus - minus) / 2e-6 == pytest.approx(
            float((p.grad * direction).sum()), rel=1e-5, abs=1e-7), name


def test_learns_digits():
    images, labels = digits32(700)
    model = nn.LeNet5(rng=0)
    optimizer = nn.Adam(model.parameters(), lr=0.005)
    loss = nn.CrossEntropyLoss()
    order = np.random.RandomState(0)
    for _ in range(8):
        for batch in np.array_split(order.permutation(500), 16):
            optimizer.zero_grad()
            loss(model(images[batch]), labels[batch]).backward()
            optimizer.step()
    accuracy = (model(images[500:]).data.argmax(axis=1) == labels[500:]).mean()
    assert accuracy > 0.85


def test_float32_in_gives_float32_out():
    x = np.random.RandomState(0).normal(size=(2, 32, 32)).astype(np.float32)
    double = nn.LeNet5(rng=0)(x.astype(float)).data
    model = nn.LeNet5(rng=0).astype(np.float32)
    out = model(Tensor(x))
    assert out.data.dtype == np.float32
    np.testing.assert_allclose(out.data, double, rtol=1e-4, atol=1e-5)


def test_save_and_load(tmp_path):
    model = with_random_state(11)
    other = nn.LeNet5(rng=1)
    x = np.random.RandomState(12).normal(size=(2, 32, 32))
    assert not np.array_equal(other(x).data, model(x).data)
    model.save(tmp_path / "lenet.npz")
    other.load(tmp_path / "lenet.npz")
    assert np.array_equal(other(x).data, model(x).data)


def test_the_seed_fixes_the_weights():
    a, b, c = (nn.LeNet5(rng=s).state_dict() for s in (3, 3, 4))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["c5.weight"], c["c5.weight"])


def test_constant_images_give_one_answer_each():
    out = nn.LeNet5(rng=0)(np.zeros((3, 32, 32))).data
    assert out.shape == (3, 10)
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])


@pytest.mark.parametrize("shape", [(32, 32), (1, 28, 28), (1, 3, 32, 32), (0, 32, 32)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError, match="LeNet5 needs images"):
        nn.LeNet5(rng=0)(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_pixels(bad):
    x = np.zeros((1, 32, 32))
    x[0, 3, 4] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        nn.LeNet5(rng=0)(x)
