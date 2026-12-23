"""Delta, shifted delta cepstra and cepstral mean and variance normalisation."""
import numpy as np
import pytest

from nupyml.signal import cmvn, delta, shifted_delta_cepstra


def test_delta_of_a_ramp_is_its_slope():
    ramp = np.outer(np.arange(12.0), [2.0, -0.5]) + 3.0
    out = delta(ramp, width=2)
    assert np.allclose(out[2:-2], [2.0, -0.5])
    # first frame, edge repeated: (1*(x1-x0) + 2*(x2-x0)) / 10 = 0.5 * slope
    assert np.allclose(out[0], [1.0, -0.25])


def test_delta_delta_of_a_parabola():
    t = np.arange(20.0)
    assert np.allclose(delta(t ** 2, width=2, order=2)[4:-4], 2.0)


# librosa 1.0.1: librosa.feature.delta(x, width=5, axis=0, mode="nearest")
X = np.array([1.0, 4.0, 2.0, 8.0, 5.0, 7.0, 1.0, 9.0])
LIBROSA_DELTA = [0.5, 1.5, 1.2, 0.9, -0.3, -0.2, 1.0, 1.2]


def test_delta_matches_librosa():
    assert np.allclose(delta(X, width=2), LIBROSA_DELTA)


def test_delta_of_one_frame_and_of_a_constant_is_zero():
    assert np.array_equal(delta(np.ones((1, 3))), np.zeros((1, 3)))
    assert np.array_equal(delta(np.full((7, 2), 4.0), order=2), np.zeros((7, 2)))


def test_sdc_matches_a_loop():
    X = np.random.RandomState(0).randn(9, 2)
    out = shifted_delta_cepstra(X, d=1, shift=3, blocks=3)
    at = lambda t: X[min(max(t, 0), len(X) - 1)]
    expected = [np.concatenate([at(t + 3 * i + 1) - at(t + 3 * i - 1) for i in range(3)])
                for t in range(9)]
    assert np.allclose(out, expected)


def test_sdc_shape_of_the_7_1_3_7_setting():
    assert shifted_delta_cepstra(np.zeros((30, 7))).shape == (30, 49)


def test_cmvn_removes_offset_and_scale():
    X = np.random.RandomState(1).randn(50, 3)
    a = cmvn(X)
    assert np.allclose(a.mean(axis=0), 0)
    assert np.allclose(a.std(axis=0), 1)
    assert np.allclose(cmvn(3 * X + 7), a)
    assert np.allclose(cmvn(X + 7, variance=False), X - X.mean(axis=0))


def test_cmvn_constant_column_is_zero():
    X = np.column_stack([np.full(5, 0.1), np.arange(5.0)])
    assert np.array_equal(cmvn(X)[:, 0], np.zeros(5))


@pytest.mark.parametrize("func", [delta, shifted_delta_cepstra, cmvn])
def test_empty_input_is_an_error(func):
    with pytest.raises(ValueError):
        func(np.zeros((0, 3)))


def test_nan_stays_local():
    X = np.arange(12.0)
    X[6] = np.nan
    assert np.isfinite(delta(X)[:4]).all()
    assert np.isnan(delta(X)[5])


def test_sdc_with_a_wider_difference():
    x = np.arange(20.0) ** 2
    # (t + 2)^2 - (t - 2)^2 = 8 t, for the block centres 5 and 8
    assert np.allclose(shifted_delta_cepstra(x, d=2, shift=3, blocks=2)[5], [40, 64])


def test_cmvn_of_a_constant_that_has_a_rounding_deviation():
    X = np.full((3, 1), 0.1)
    assert X.std() > 0                        # the mean of three 0.1 is not 0.1
    assert np.array_equal(cmvn(X), np.zeros((3, 1)))
