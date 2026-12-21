import numpy as np

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck
from nupyml.nn.module import Module, Parameter


def test_tensor_preserves_float32_input():
    x = Tensor(np.ones((2, 3), dtype=np.float32))

    assert x.dtype == np.dtype(np.float32)


def test_float32_scalar_arithmetic_and_gradient_match_numpy():
    data = np.array([[0.5, -1.0], [2.0, 0.25]], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result = (x + 2.0) * 3.0
    result.sum().backward()

    expected = (data + 2.0) * 3.0
    assert result.dtype == np.dtype(np.float32)
    assert np.array_equal(result.data, expected)
    assert x.grad.dtype == np.dtype(np.float32)
    assert np.array_equal(x.grad, np.full(data.shape, 3.0, dtype=np.float32))


def test_float32_scalar_subtraction_and_division_match_numpy():
    data = np.array([[0.5, -1.0], [2.0, 0.25]], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result = (1.0 - x) / 2.0
    result.sum().backward()

    expected = (1.0 - data) / 2.0
    assert result.dtype == np.dtype(np.float32)
    assert np.array_equal(result.data, expected)
    assert x.grad.dtype == np.dtype(np.float32)
    assert np.array_equal(x.grad, np.full(data.shape, -0.5, dtype=np.float32))


def test_module_astype_casts_nested_parameters_and_buffers():
    model = nn.Sequential(
        nn.Linear(2, 3, rng=np.random.RandomState(0)),
        nn.BatchNorm1d(3),
    )
    expected_parameters = {
        name: parameter.data.astype(np.float32)
        for name, parameter in model.named_parameters()
    }
    expected_buffers = {
        name: buffer.astype(np.float32)
        for name, buffer in model.named_buffers()
    }

    result = model.astype(np.float32)

    assert result is model
    for name, parameter in model.named_parameters():
        assert parameter.data.dtype == np.dtype(np.float32)
        assert np.array_equal(parameter.data, expected_parameters[name])
    for name, buffer in model.named_buffers():
        assert buffer.dtype == np.dtype(np.float32)
        assert np.array_equal(buffer, expected_buffers[name])


def test_float32_sigmoid_matches_numpy_and_preserves_gradient_dtype():
    data = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result = x.sigmoid()
    result.sum().backward()

    expected = 1.0 / (1.0 + np.exp(-data))
    assert result.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(result.data, expected, rtol=1e-6, atol=0)
    assert x.grad.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(x.grad, expected * (1.0 - expected), rtol=1e-6, atol=0)


def test_float32_lstm_state_and_output_match_numpy():
    lstm = nn.LSTM(2, 3, rng=0).astype(np.float32)
    data = np.array([[[0.5, -1.0], [0.25, 2.0]]], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result, (h, c) = lstm(x)

    assert result.dtype == np.dtype(np.float32)
    assert h.dtype == np.dtype(np.float32)
    assert c.dtype == np.dtype(np.float32)

    # Independent NumPy evaluation of the same two LSTM steps.
    hidden = np.zeros((1, 3), dtype=np.float32)
    cell = np.zeros((1, 3), dtype=np.float32)
    expected_steps = []
    for t in range(data.shape[1]):
        gates = data[:, t, :] @ lstm.W_ih.data + hidden @ lstm.W_hh.data + lstm.b.data
        i = 1.0 / (1.0 + np.exp(-gates[:, :3]))
        f = 1.0 / (1.0 + np.exp(-gates[:, 3:6]))
        g = np.tanh(gates[:, 6:9])
        o = 1.0 / (1.0 + np.exp(-gates[:, 9:]))
        cell = f * cell + i * g
        hidden = o * np.tanh(cell)
        expected_steps.append(hidden)
    expected = np.stack(expected_steps, axis=1)
    np.testing.assert_allclose(result.data, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(h.data, hidden, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(c.data, cell, rtol=1e-6, atol=1e-6)

    result.sum().backward()
    assert x.grad.dtype == np.dtype(np.float32)
    assert lstm.W_ih.grad.dtype == np.dtype(np.float32)


def test_gradcheck_uses_float64_without_changing_input_dtype():
    x = Tensor(np.array([0.0, 0.5, -0.5], dtype=np.float32), requires_grad=True)
    checked_dtypes = []

    def fn(a):
        checked_dtypes.append(a.dtype)
        return a.tanh()

    assert gradcheck(fn, [x])
    assert checked_dtypes
    assert all(dtype == np.dtype(np.float64) for dtype in checked_dtypes)
    assert x.dtype == np.dtype(np.float32)


def test_module_astype_keeps_integer_buffers():
    class Counter(Module):
        buffers = ("steps",)

        def __init__(self):
            self.steps = np.array([2**60 + 1], dtype=np.int64)
            self.weight = Parameter(np.ones(3))

    model = Counter()
    model.astype(np.float32)

    assert model.steps.dtype == np.int64
    assert int(model.steps[0]) == 2**60 + 1
    assert model.weight.data.dtype == np.dtype(np.float32)


def test_module_astype_casts_buffers_inside_containers():
    class Masked(Module):
        buffers = ("masks",)

        def __init__(self):
            self.masks = [np.ones(3), {"inner": np.zeros(2)}]
            self.weight = Parameter(np.ones(2))

    model = Masked()
    model.astype(np.float32)

    assert model.masks[0].dtype == np.dtype(np.float32)
    assert model.masks[1]["inner"].dtype == np.dtype(np.float32)
    state = model.state_dict()
    assert state["masks.0"].dtype == np.dtype(np.float32)
    assert state["masks.1.inner"].dtype == np.dtype(np.float32)
    assert model.weight.data.dtype == np.dtype(np.float32)
