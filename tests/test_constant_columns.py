"""A column with one value in the training data gets scale 1, whatever the rounding does."""
import numpy as np
import pytest

from nupyml.preprocessing import PowerTransformer, StandardScaler

# the mean of seven times 0.1 is not 0.1, so the computed standard deviation is not 0
X = np.column_stack([np.full(7, 0.1), np.arange(7.0)])
NEW = np.array([[1.1, 3.0]])


def test_standard_scaler_fit():
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(scaler.scale_, [1.0, 2.0])
    np.testing.assert_allclose(scaler.transform(NEW), [[1.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("value", [1.1, 123.4, 12345.678])
@pytest.mark.parametrize("cuts", [[], [1], [3, 5]])
def test_standard_scaler_partial_fit(value, cuts):
    data = np.column_stack([np.full(7, value), np.arange(7.0)])
    scaler = StandardScaler()
    for chunk in np.split(data, cuts):
        scaler.partial_fit(chunk)
    np.testing.assert_allclose(scaler.scale_, [1.0, 2.0])
    np.testing.assert_allclose(scaler.var_, [0.0, 4.0])
    np.testing.assert_allclose(scaler.transform([[value + 1, 3.0]]), [[1.0, 0.0]],
                               atol=1e-6)


def test_standard_scaler_partial_fit_sees_a_change_in_a_later_chunk():
    scaler = StandardScaler().partial_fit([[2.0], [2.0]]).partial_fit([[5.0], [5.0]])
    np.testing.assert_allclose(scaler.scale_, [1.5])


def test_standard_scaler_partial_fit_of_a_model_saved_without_the_record():
    scaler = StandardScaler().partial_fit([[1.0], [3.0]])
    del scaler._first, scaler._constant
    scaler.partial_fit([[5.0], [5.0]])
    np.testing.assert_allclose(scaler.scale_, [np.std([1.0, 3.0, 5.0, 5.0])])


def test_power_transformer():
    data = np.column_stack([np.full(50, 0.3), np.arange(50.0)])
    model = PowerTransformer().fit(data)
    value = model.transform([[0.3, 0.0]])[0, 0]
    assert abs(value) < 1e-12
    assert 0.1 < model.transform([[1.3, 0.0]])[0, 0] < 10
