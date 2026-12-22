import numpy as np
import pytest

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


def test_gradcheck_rejects_a_wrong_backward_through_a_closure():
    w = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    original = w.data

    def wrong_square(a):
        return Tensor._make(
            a.data * a.data,
            (a,),
            lambda g: a._accumulate(g * 3.0 * a.data),
            "wrong_square",
        )

    assert not gradcheck(lambda _a: wrong_square(w).sum(), [w], raise_on_fail=False)
    assert w.data is original
    assert w.dtype == np.dtype(np.float32)


def test_gradcheck_sets_the_caller_gradient_and_restores_float32_data():
    w = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    original = w.data

    assert gradcheck(lambda a: (a * a).sum(), [w])

    np.testing.assert_allclose(w.grad, np.array([2.0, 4.0]))
    assert w.data is original
    assert w.dtype == np.dtype(np.float32)


def test_float32_save_load_round_trip_preserves_dtypes(tmp_path):
    a = nn.Sequential(
        nn.Linear(2, 3, rng=np.random.RandomState(0)),
        nn.BatchNorm1d(3),
    ).astype(np.float32)
    b = nn.Sequential(
        nn.Linear(2, 3, rng=np.random.RandomState(1)),
        nn.BatchNorm1d(3),
    ).astype(np.float32)
    x = Tensor(np.ones((4, 2), dtype=np.float32))
    a.eval()
    expected = a(x).data
    path = tmp_path / "float32-model.npz"
    a.save(path)

    b.load(path)
    b.eval()

    assert all(parameter.data.dtype == np.dtype(np.float32) for parameter in b.parameters())
    assert all(buffer.dtype == np.dtype(np.float32) for _, buffer in b.named_buffers())
    assert b(x).dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(b(x).data, expected)


@pytest.mark.parametrize("dtype", [np.int32, np.float16])
def test_module_astype_rejects_unsupported_dtypes(dtype):
    model = nn.Linear(2, 2, rng=np.random.RandomState(0))

    with pytest.raises(ValueError, match="float32.*float64"):
        model.astype(dtype)


@pytest.mark.xfail(strict=True, reason="TigreGotico/nupyml#58")
def test_gradcheck_restores_the_input_gradient_dtype():
    w = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)

    assert gradcheck(lambda a: (a * a).sum(), [w])

    assert w.data.dtype == np.float32
    assert w.grad is not None
    np.testing.assert_allclose(w.grad, np.array([2.0, 4.0]))
    assert w.grad.dtype == np.float32
