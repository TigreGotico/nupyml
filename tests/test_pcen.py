"""PCEN: librosa values, the closed form on a constant, and the stream."""
import numpy as np
import pytest

from nupyml import load, save
from nupyml.signal import PCEN
from nupyml.utils.estimator_checks import check_estimator

E = np.array([[1.0, 100], [4, 50], [9, 0], [16, 25], [2, 75], [0, 1]])

# librosa 1.0.1: pcen(E.T, sr=1, hop_length=1, gain=0.98, bias=2, power=0.5,
#     eps=1e-6, b=0.025, zi=(0.975 * E[0])[:, None], max_size=1).T
LIBROSA = np.array([[0.31783696, 0.34546771],
                    [0.97875797, 0.18423543],
                    [1.60297673, 0.0],
                    [2.02751087, 0.09897775],
                    [0.38137247, 0.28097396],
                    [0.0, 0.00421453]])


def test_matches_librosa():
    assert np.allclose(PCEN().fit(E).transform(E), LIBROSA, atol=1e-8)


def test_constant_input_closed_form():
    X = np.full((8, 1), 5.0)
    expected = (5.0 / (1e-6 + 5.0) ** 0.98 + 2.0) ** 0.5 - 2.0 ** 0.5
    assert np.allclose(PCEN().fit(X).transform(X), expected)


@pytest.mark.parametrize("cuts", [(1, 2, 3, 4, 5), (3,), (2, 2)])
def test_stream_equals_the_whole_signal(cuts):
    stream = PCEN()
    out = np.vstack([stream.partial_transform(part)
                     for part in np.split(E, cuts) if len(part)])
    assert np.allclose(out, PCEN().fit(E).transform(E))


def test_transform_does_not_move_the_stream():
    stream = PCEN()
    stream.partial_transform(E[:3])
    before = stream.smooth_.copy()
    stream.transform(E)
    assert np.array_equal(stream.smooth_, before)


def test_saved_stream_continues(tmp_path):
    stream = PCEN()
    stream.partial_transform(E[:3])
    save(stream, tmp_path / "pcen")
    assert np.allclose(load(tmp_path / "pcen").partial_transform(E[3:]), LIBROSA[3:])


def test_conformance():
    check_estimator(PCEN())


@pytest.mark.parametrize("bad", [-E, E[:0], np.array([[np.nan, 1.0]])])
def test_bad_input_is_an_error(bad):
    with pytest.raises(ValueError):
        PCEN().fit(E).transform(bad)


def test_wrong_channel_count_is_an_error():
    with pytest.raises(ValueError, match="channels"):
        PCEN().fit(E).transform(E[:, :1])
