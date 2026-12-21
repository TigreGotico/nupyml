import numpy as np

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
