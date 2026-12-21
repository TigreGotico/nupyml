import numpy as np

from nupyml import nn
from nupyml.autograd import Tensor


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
