"""Motion: a synthetic scene with a moving square, hand-worked traces, brute force."""
import pickle

import numpy as np
import pytest

from nupyml import persistence
from nupyml.base import clone
from nupyml.image import (
    GaussianMixtureBackground, MotionHistory, SingleGaussianBackground,
    block_matching)
from nupyml.utils.estimator_checks import check_estimator

MODELS = [SingleGaussianBackground, GaussianMixtureBackground,
          lambda: GaussianMixtureBackground(complexity_prior=0.05)]


def _scene(channels=None, n_empty=30, noise=0.01, seed=0):
    """A noisy still scene, then a square that moves 3 pixels a frame."""
    rng = np.random.default_rng(seed)
    shape = (32, 48) if channels is None else (32, 48, channels)
    still = rng.uniform(0.2, 0.5, shape)
    frames, truth = [], []
    for t in range(n_empty + 10):
        frame = still + rng.normal(0, noise, shape)
        mask = np.zeros((32, 48), bool)
        if t >= n_empty:
            x = 2 + 3 * (t - n_empty)
            mask[10:18, x:x + 8] = True
            frame[mask] = 0.9
        frames.append(np.clip(frame, 0, 1))
        truth.append(mask)
    return np.array(frames), np.array(truth)


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("channels", [None, 3])
def test_moving_square(make, channels):
    frames, truth = _scene(channels)
    model = make().fit(frames[:30])
    found = np.array([model.apply(f) for f in frames[30:]])
    assert (found & truth[30:]).sum() == truth[30:].sum()
    # the noise passes the threshold on a few pixels only
    assert (found & ~truth[30:]).mean() < 0.03


@pytest.mark.parametrize("make", MODELS)
def test_integer_frames_and_saved_state(make, tmp_path):
    frames, _ = _scene()
    frames = np.round(frames * 255).astype(np.uint8)
    model = make().fit(frames[:32])
    same = make().fit(frames[:32] / 255)
    for frame in frames[32:36]:
        np.testing.assert_array_equal(model.apply(frame), same.apply(frame / 255))
    persistence.save(model, tmp_path / "state.npz")
    loaded = persistence.load(tmp_path / "state.npz")
    pickled = pickle.loads(pickle.dumps(model))
    for frame in frames[36:]:
        expected = model.apply(frame)
        np.testing.assert_array_equal(loaded.apply(frame), expected)
        np.testing.assert_array_equal(pickled.apply(frame), expected)


def test_single_gaussian_hand_trace():
    model = SingleGaussianBackground(learning_rate=0.5, threshold=3,
                                     initial_variance=0.01, min_variance=1e-6)
    model.partial_fit(np.array([[0.5]]))
    assert not model.apply(np.array([[0.7]]))[0, 0]      # 2 deviations
    # mean (0.5 + 0.7) / 2, variance 0.01 + 0.5 * (0.1**2 - 0.01)
    assert model.mean_[0, 0, 0] == pytest.approx(0.6)
    assert model.variance_[0, 0, 0] == pytest.approx(0.01)
    assert model.apply(np.array([[0.95]]))[0, 0]         # 3.5 deviations
    assert model.mean_[0, 0, 0] == pytest.approx(0.6)    # foreground is not learned


def _pixel():
    return GaussianMixtureBackground(n_components=2, learning_rate=0.25,
                                     initial_variance=0.01, min_variance=1e-6,
                                     background_ratio=0.7)


def test_mixture_hand_trace():
    model = _pixel().fit(np.array([[[0.2]], [[0.2]]]))
    # a match: the weight stays 1, the variance moves by 0.25 towards 0
    assert model.variances_[0, 0].tolist() == pytest.approx([0.0075, 0.01])
    # no match: a component of weight 0.25 before the division by 1 + 0.25 - 0.25
    assert model.apply(np.array([[0.8]]))[0, 0]
    np.testing.assert_allclose(model.weights_[0, 0], [0.75, 0.25])
    np.testing.assert_allclose(model.means_[0, 0, :, 0], [0.2, 0.8])
    # it matches the new one: 0.25 + 0.25 * 0.75, and the old one 0.75 * 0.75. Its
    # variance moves by 0.25 / 0.4375, so weight over deviation puts it first
    assert not model.apply(np.array([[0.8]]))[0, 0]
    np.testing.assert_allclose(model.weights_[0, 0], [0.4375, 0.5625])
    np.testing.assert_allclose(model.means_[0, 0, :, 0], [0.8, 0.2])
    np.testing.assert_allclose(model.variances_[0, 0], [0.01 * 3 / 7, 0.0075])


def test_mixture_learns_two_backgrounds_that_one_gaussian_cannot():
    flicker = np.tile(np.array([0.2, 0.8]), 100).reshape(200, 1, 1)
    mixture = GaussianMixtureBackground(learning_rate=0.05, background_ratio=0.9)
    single = SingleGaussianBackground()
    mixture.fit(flicker), single.fit(flicker)
    assert not mixture.apply(flicker[0])[0, 0] and not mixture.apply(flicker[1])[0, 0]
    assert single.apply(flicker[1])[0, 0]
    assert mixture.apply(np.array([[0.5]]))[0, 0]


def test_complexity_prior_drops_unused_components():
    values = np.r_[np.full(5, 0.2), 0.9, np.full(200, 0.2)].reshape(-1, 1, 1)
    plain = GaussianMixtureBackground(learning_rate=0.02).fit(values)
    pruned = GaussianMixtureBackground(learning_rate=0.02, complexity_prior=0.05).fit(values)
    assert (plain.weights_ > 0).sum() == 2 and (pruned.weights_ > 0).sum() == 1
    assert pruned.weights_.sum() == pytest.approx(1)


def test_motion_history_by_hand():
    model = MotionHistory(duration=3, threshold=0.5)
    frames = np.zeros((6, 4, 4))
    for t, column in enumerate([0, 1, 2], start=1):
        frames[t, 0, column] = 1
    frames[4:] = frames[3]
    history = [model.apply(f).copy() for f in frames]
    assert not history[0].any()
    np.testing.assert_array_equal(history[1][0], [3, 0, 0, 0])
    np.testing.assert_array_equal(history[2][0], [3, 3, 0, 0])
    np.testing.assert_array_equal(history[3][0], [2, 3, 3, 0])
    np.testing.assert_array_equal(history[4][0], [1, 2, 2, 0])
    np.testing.assert_array_equal(history[5][0], [0, 1, 1, 0])
    np.testing.assert_array_equal(model.motion_energy_[0], [False, True, True, False])


@pytest.mark.parametrize("cls", [SingleGaussianBackground, GaussianMixtureBackground,
                                 MotionHistory])
def test_contract_and_errors(cls):
    check_estimator(cls())
    model = cls().fit(np.zeros((3, 4)))
    assert model.frame_shape_ == (3, 4, 1)
    assert not hasattr(clone(model), "frame_shape_")
    with pytest.raises(ValueError, match="shape"):
        model.apply(np.zeros((4, 3)))
    assert model.fit(np.zeros((2, 5, 6))).frame_shape_ == (5, 6, 1)
    with pytest.raises(ValueError, match="at least one"):
        model.fit(np.zeros((0, 3, 4)))
    with pytest.raises(ValueError, match="NaN"):
        model.apply(np.full((5, 6), np.nan))


@pytest.mark.parametrize("channels", [None, 3])
def test_block_matching_against_brute_force(channels):
    rng = np.random.default_rng(1)
    shape = (27, 33) if channels is None else (27, 33, channels)
    a, b = rng.integers(0, 4, shape), rng.integers(0, 4, shape)
    a, b = a.astype(np.uint8), b.astype(np.uint8)
    size, radius = 8, 3
    flow = block_matching(a, b, size, radius)
    assert flow.shape == (3, 4, 2)
    for i in range(3):
        for j in range(4):
            costs = []
            for v in range(-radius, radius + 1):
                for u in range(-radius, radius + 1):
                    y, x = i * size + v, j * size + u
                    if 0 <= y <= 27 - size and 0 <= x <= 33 - size:
                        block = a[i * size:(i + 1) * size, j * size:(j + 1) * size]
                        cost = np.abs(block.astype(int) - b[y:y + size, x:x + size]).sum()
                        costs.append((cost, u * u + v * v, u, v))
            best = min(costs)
            u, v = flow[i, j]
            assert (next(c for c in costs if c[2:] == (u, v))[:2]) == best[:2]


def test_block_matching_finds_a_known_shift():
    image = np.random.default_rng(2).random((40, 40))
    moved = np.roll(image, (2, -3), axis=(0, 1))
    np.testing.assert_array_equal(block_matching(image, moved, 8, 4)[1:-1, 1:-1],
                                  np.broadcast_to([-3, 2], (3, 3, 2)))
    np.testing.assert_array_equal(block_matching(np.ones((8, 8)), np.ones((8, 8)), 4), 0)
    with pytest.raises(ValueError, match="smaller"):
        block_matching(np.ones((8, 8)), np.ones((8, 8)))


def test_block_matching_refuses_values_outside_the_range():
    with pytest.raises(ValueError, match="uint8 or uint16"):
        block_matching(np.ones((8, 8), np.int64), np.ones((8, 8), np.int64), 4)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        block_matching(np.full((8, 8), 9.0), np.full((8, 8), 9.0), 4)


@pytest.mark.parametrize("make", MODELS)
def test_still_colour_scene_is_background(make):
    rng = np.random.default_rng(0)
    frames = 0.5 + rng.normal(0, 0.05, (300, 24, 24, 3))
    model = make()
    masks = np.array([model.apply(f) for f in frames])
    assert masks[-100:].mean() < 0.02


def test_single_gaussian_colour_distance_by_hand():
    model = SingleGaussianBackground(learning_rate=0.5, threshold=3,
                                     initial_variance=0.01, min_variance=1e-6)
    model.partial_fit(np.full((1, 1, 3), 0.2))
    # squared differences (0.16, 0.04, 0.04), their mean 0.08 is 8 variances of 9
    pixel = np.array([[[0.6, 0.4, 0.4]]])
    assert not model.apply(pixel)[0, 0]
    np.testing.assert_allclose(model.mean_[0, 0], [0.4, 0.3, 0.3])
    np.testing.assert_allclose(model.variance_[0, 0], [0.025, 0.01, 0.01])
    # one channel off by 0.9: 0.81 / 0.025 / 3 = 10.8, above 9
    assert model.apply(np.array([[[1.3, 0.3, 0.3]]]))[0, 0]


def test_mixture_colour_distance_and_variance_by_hand():
    model = _pixel().partial_fit(np.full((1, 1, 3), 0.2))
    # squared differences (0.09, 0.03, 0.03), mean 0.05 < 2.5**2 * 0.01: a match,
    # and the mean moves a quarter of the way, so 0.75 of the difference remains;
    # the variance moves a quarter of the way to the mean square of the rest
    assert not model.apply(np.array([[[0.5, 0.2 + 0.03 ** 0.5, 0.2 + 0.03 ** 0.5]]]))[0, 0]
    np.testing.assert_allclose(model.variances_[0, 0],
                               [0.01 + 0.25 * (0.05 * 0.75 ** 2 - 0.01), 0.01])
    np.testing.assert_allclose(model.means_[0, 0, 0, 0], 0.275)


def test_variance_floor():
    still = np.full((60, 2, 2), 0.5)
    for model in (SingleGaussianBackground(learning_rate=0.2, min_variance=0.001),
                  GaussianMixtureBackground(learning_rate=0.2, min_variance=0.001)):
        model.fit(still)
        variance = model.variance_ if hasattr(model, "variance_") else model.variances_[..., 0]
        np.testing.assert_allclose(variance, 0.001)


def test_no_match_is_foreground_and_colour_motion_in_any_channel():
    model = GaussianMixtureBackground(learning_rate=0.5, background_ratio=1.0)
    model.partial_fit(np.zeros((1, 1)))
    assert model.apply(np.ones((1, 1)))[0, 0]       # even if all weight is background
    history = MotionHistory(duration=4).partial_fit(np.zeros((1, 1, 3)))
    assert history.apply(np.array([[[0.0, 0.9, 0.0]]]))[0, 0] == 4


@pytest.mark.parametrize("prior", [-0.1, 1.0, 100])
def test_complexity_prior_out_of_range(prior):
    with pytest.raises(ValueError, match="complexity_prior"):
        GaussianMixtureBackground(complexity_prior=prior).fit(np.zeros((2, 2, 2)))
