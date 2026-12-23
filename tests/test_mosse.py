"""``MOSSETracker`` against a ridge regression over all circular shifts.

The paper solves its least squares in the Fourier domain. The same filter is the
solution of an ordinary ridge regression over all circular shifts of the
training windows, which the tests solve with a dense matrix and no transform.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import nupyml
from nupyml.image import MOSSETracker
from nupyml.utils.estimator_checks import check_estimator


def _texture(shape, seed):
    """A smooth random grey image from 0 to 255."""
    image = gaussian_filter(np.random.RandomState(seed).uniform(size=shape), 1)
    return (image - image.min()) / np.ptp(image) * 255


def _scene(y, x, size=32, background=None, patch=None):
    """A frame with the patch at row ``y`` and column ``x`` of a fixed background."""
    frame = _texture((128, 128), 1) if background is None else background.copy()
    frame[y:y + size, x:x + size] = _texture((size, size), 2) if patch is None else patch
    return frame


def _prepared(window):
    """Section 3.1 of the paper: log, mean 0, norm 1, cosine window."""
    values = np.log(1 + window)
    values = values - values.mean()
    values = values / np.sqrt((values ** 2).sum())
    hann = [0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1)) for n in window.shape]
    return values * np.outer(*hann)


def _shifts(window):
    """The matrix C with ``C @ h`` equal to the circular correlation with ``h``."""
    height, width = window.shape
    return np.array([np.roll(window, (-dy, -dx), axis=(0, 1)).ravel()
                     for dy in range(height) for dx in range(width)])


def _peak(shape, sigma):
    y, x = np.indices(shape)
    squared = (y - shape[0] // 2) ** 2 + (x - shape[1] // 2) ** 2
    return np.exp(-squared / (2 * sigma ** 2)).ravel()


def _ridge(windows, weights, sigma, regularization):
    """``h`` that minimises the weighted squared error plus the penalty."""
    matrices = [_shifts(_prepared(w)) for w in windows]
    normal = sum(a * C.T @ C for a, C in zip(weights, matrices))
    moment = sum(a * C.T @ _peak(windows[0].shape, sigma)
                 for a, C in zip(weights, matrices))
    return np.linalg.solve(normal + regularization * np.eye(len(moment)), moment)


@pytest.mark.parametrize("shape", [(8, 8), (7, 10), (9, 7)])
def test_response_is_that_of_the_ridge_regression(shape):
    height, width = shape
    first, second = _texture((20, 20), 3), _texture((20, 20), 4)
    tracker = MOSSETracker(sigma=1.5, regularization=0.3, n_perturbations=0,
                           psr_threshold=np.inf)
    tracker.fit(first, (5, 6, 5 + width, 6 + height))
    window = first[6:6 + height, 5:5 + width]
    h = _ridge([window], [1.0], 1.5, 0.3)
    np.testing.assert_allclose(tracker.response_.ravel(), _shifts(_prepared(window)) @ h,
                               atol=1e-10)
    tracker.update(second)
    expected = _shifts(_prepared(second[6:6 + height, 5:5 + width])) @ h
    np.testing.assert_allclose(tracker.response_.ravel(), expected, atol=1e-10)


def test_update_is_the_ridge_regression_with_decaying_weights():
    frames = [_texture((30, 30), seed) for seed in (5, 6, 7)]
    rate = 0.3
    tracker = MOSSETracker(sigma=1.0, learning_rate=rate, regularization=0.05,
                           n_perturbations=0, psr_threshold=-np.inf)
    tracker.fit(frames[0], (10, 11, 19, 18))
    windows = [frames[0][11:18, 10:19]]
    for frame in frames[1:]:
        x1, y1, x2, y2 = tracker.update(frame)
        windows.append(frame[y1:y2, x1:x2])
        assert windows[-1].shape == (7, 9)
    last = _texture((30, 30), 8)
    x1, y1, x2, y2 = tracker.box_
    tracker.update(last)
    h = _ridge(windows, [(1 - rate) ** 2, rate * (1 - rate), rate], 1.0, 0.05)
    np.testing.assert_allclose(tracker.response_.ravel(),
                               _shifts(_prepared(last[y1:y2, x1:x2])) @ h, atol=1e-10)


def test_one_window_without_regularization_gives_the_gaussian_back():
    frame = _texture((40, 40), 9)
    tracker = MOSSETracker(sigma=2.0, regularization=0.0, n_perturbations=0)
    tracker.fit(frame, (3, 4, 20, 19))
    np.testing.assert_allclose(tracker.response_.ravel(), _peak((15, 17), 2.0), atol=1e-6)


def _warped(frame, centre, shape, matrix):
    """The window around ``centre`` after the 2 x 2 ``matrix``, pixel by pixel.

    Bilinear weights of the four neighbours; a point outside the frame takes the
    nearest pixel of the frame. Also tells if a point was outside.
    """
    rows, columns = frame.shape
    window, outside = np.zeros(shape), False
    for i in range(shape[0]):
        for j in range(shape[1]):
            y, x = matrix @ [i - shape[0] // 2, j - shape[1] // 2] + centre
            outside |= not (0 <= y <= rows - 1 and 0 <= x <= columns - 1)
            y, x = min(max(y, 0), rows - 1), min(max(x, 0), columns - 1)
            top, left = min(int(y), rows - 2), min(int(x), columns - 2)
            dy, dx = y - top, x - left
            window[i, j] = ((1 - dy) * (1 - dx) * frame[top, left]
                            + (1 - dy) * dx * frame[top, left + 1]
                            + dy * (1 - dx) * frame[top + 1, left]
                            + dy * dx * frame[top + 1, left + 1])
    return window, outside


@pytest.mark.parametrize("box", [(6, 7, 15, 15), (0, 0, 9, 8), (11, 12, 20, 20)])
def test_first_filter_is_the_ridge_regression_on_the_box_and_its_warped_copies(box):
    frame = _texture((20, 20), 13)
    x1, y1, x2, y2 = box
    shape, centre = (y2 - y1, x2 - x1), (y1 + (y2 - y1) // 2, x1 + (x2 - x1) // 2)
    tracker = MOSSETracker(sigma=1.5, regularization=0.2, n_perturbations=3,
                           perturbation=0.3, random_state=5).fit(frame, box)
    rng = np.random.RandomState(5)
    matrices = [np.eye(2)] + [np.eye(2) + rng.uniform(-0.3, 0.3, (2, 2)) for _ in range(3)]
    assert all(np.abs(m - np.eye(2)).max() <= 0.3 for m in matrices)
    assert any((m - np.eye(2)).min() < 0 for m in matrices)
    windows, outside = zip(*[_warped(frame, centre, shape, m) for m in matrices])
    assert any(outside) == (box != (6, 7, 15, 15))
    np.testing.assert_array_equal(windows[0], frame[y1:y2, x1:x2])
    h = _ridge(windows, [0.25] * 4, 1.5, 0.2)
    np.testing.assert_allclose(tracker.response_.ravel(),
                               _shifts(_prepared(windows[0])) @ h, atol=1e-10)


def test_a_colour_frame_counts_as_the_mean_of_its_channels():
    channels = [_texture((40, 40), seed) for seed in (20, 21, 22)]
    grey = MOSSETracker(random_state=0).fit(sum(channels) / 3, (8, 8, 24, 25))
    colour = MOSSETracker(random_state=0).fit(np.dstack(channels), (8, 8, 24, 25))
    np.testing.assert_allclose(colour.numerator_, grey.numerator_, atol=1e-12)
    np.testing.assert_allclose(colour.denominator_, grey.denominator_, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1e-200])
def test_very_small_pixel_values(scale):
    frame = _scene(40, 40) * scale
    tracker = MOSSETracker(random_state=0).fit(frame, (40, 40, 72, 72))
    assert np.isfinite(tracker.numerator_).all() and np.isfinite(tracker.denominator_).all()
    assert tracker.update(_scene(42, 43) * scale).tolist() == [43, 42, 75, 74]
    assert tracker.found_


@pytest.mark.parametrize("seed", range(3))
def test_perturbation_of_size_zero_gives_copies_of_the_box(seed):
    frame = _texture((40, 40), seed)
    alone = MOSSETracker(n_perturbations=0).fit(frame, (8, 8, 24, 25))
    copies = MOSSETracker(n_perturbations=5, perturbation=0.0).fit(frame, (8, 8, 24, 25))
    np.testing.assert_allclose(copies.numerator_, alone.numerator_, atol=1e-12)
    np.testing.assert_allclose(copies.denominator_, alone.denominator_, atol=1e-12)


def test_perturbed_copies_follow_the_seed():
    frame = _texture((40, 40), 0)

    def numerator(seed, n=8):
        tracker = MOSSETracker(n_perturbations=n, random_state=seed)
        return tracker.fit(frame, (8, 8, 24, 24)).numerator_

    np.testing.assert_array_equal(numerator(3), numerator(3))
    assert not np.allclose(numerator(3), numerator(4))
    assert not np.allclose(numerator(3), numerator(3, n=0))


@pytest.mark.parametrize("step", [(0, 0), (2, 3), (-3, 2), (1, -4), (-2, -2)])
def test_follows_a_patch_moved_by_known_steps(step):
    tracker = MOSSETracker(random_state=0).fit(_scene(48, 48), (48, 48, 80, 80))
    y, x = 48, 48
    for _ in range(8):
        y, x = y + step[0], x + step[1]
        assert tracker.update(_scene(y, x)).tolist() == [x, y, x + 32, y + 32]
        assert tracker.found_


def test_follows_through_a_change_of_contrast_and_colour_frames():
    tracker = MOSSETracker(random_state=0).fit(_scene(40, 40), (40, 40, 72, 72))
    for k in range(1, 6):
        frame = (1 - 0.1 * k) * _scene(40 + 2 * k, 40 + k)
        box = tracker.update(np.dstack([frame] * 3))
        assert box.tolist() == [40 + k, 40 + 2 * k, 72 + k, 72 + 2 * k]


def test_track_gives_one_box_for_each_frame():
    tracker = MOSSETracker(random_state=0).fit(_scene(40, 40), (40, 40, 72, 72))
    boxes = tracker.track([_scene(42, 40), _scene(44, 41)])
    assert boxes.tolist() == [[40, 42, 72, 74], [41, 44, 73, 76]]
    assert tracker.track([]).shape == (0, 4)


def test_peak_to_sidelobe_ratio_leaves_out_an_11_by_11_square():
    tracker = MOSSETracker(random_state=0).fit(_scene(40, 40), (40, 40, 72, 72))
    for y in (40, 43):
        tracker.update(_scene(y, 40))
        response = tracker.response_
        row, column = divmod(int(response.argmax()), 32)
        rest = [response[i, j] for i in range(32) for j in range(32)
                if abs(i - row) > 5 or abs(j - column) > 5]
        mean = sum(rest) / len(rest)
        deviation = (sum((v - mean) ** 2 for v in rest) / len(rest)) ** 0.5
        assert tracker.psr_ == pytest.approx((response.max() - mean) / deviation)


def test_a_lost_frame_changes_nothing_and_the_object_is_found_again():
    tracker = MOSSETracker(random_state=0).fit(_scene(40, 40), (40, 40, 72, 72))
    tracker.update(_scene(42, 41))
    numerator, denominator = tracker.numerator_.copy(), tracker.denominator_.copy()
    for hidden in (_texture((128, 128), 11), np.zeros((128, 128)), np.full((128, 128), 90.0)):
        assert tracker.update(hidden).tolist() == [41, 42, 73, 74]
        assert not tracker.found_ and tracker.psr_ < 7
        np.testing.assert_array_equal(tracker.numerator_, numerator)
        np.testing.assert_array_equal(tracker.denominator_, denominator)
    assert tracker.update(_scene(44, 42)).tolist() == [42, 44, 74, 76]
    assert tracker.found_


def test_a_flat_frame_never_moves_the_box():
    tracker = MOSSETracker(psr_threshold=-np.inf).fit(_scene(40, 40), (40, 40, 72, 72))
    assert tracker.update(np.zeros((128, 128))).tolist() == [40, 40, 72, 72]
    assert not tracker.found_ and tracker.psr_ == 0


def test_learning_rate_zero_keeps_the_first_filter():
    tracker = MOSSETracker(learning_rate=0.0, random_state=0)
    tracker.fit(_scene(40, 40), (40, 40, 72, 72))
    numerator = tracker.numerator_.copy()
    tracker.update(_scene(42, 41))
    assert tracker.found_
    np.testing.assert_array_equal(tracker.numerator_, numerator)


def test_the_centre_stays_in_the_frame():
    frame = _texture((64, 64), 12)
    tracker = MOSSETracker(psr_threshold=-np.inf, random_state=0).fit(frame, (0, 0, 16, 16))
    for k in range(1, 8):
        box = tracker.update(np.roll(frame, (-2 * k, -2 * k), axis=(0, 1)))
        centre = box[:2] + 8
        assert (centre >= 0).all() and (centre <= 63).all()
    assert box[0] < 0 or box[1] < 0


def test_the_centre_stops_at_the_far_edge_of_the_frame():
    scene = _texture((200, 200), 12)
    views = [scene[60 - 2 * k:156 - 2 * k, 60 - 2 * k:156 - 2 * k] for k in range(11)]
    tracker = MOSSETracker(psr_threshold=-np.inf, random_state=0)
    tracker.fit(views[0], (60, 60, 92, 92))
    centres = [(tracker.update(view)[:2] + 16).tolist() for view in views[1:]]
    assert centres == [[min(76 + 2 * k, 95)] * 2 for k in range(1, 11)]


def test_a_box_too_small_for_a_sidelobe():
    tracker = MOSSETracker(random_state=0).fit(_texture((20, 20), 0), (5, 5, 11, 11))
    assert np.isnan(tracker.psr_)
    tracker.update(_texture((20, 20), 0))
    assert tracker.found_ and tracker.box_.tolist() == [5, 5, 11, 11]


def test_no_box_takes_the_whole_frame():
    assert MOSSETracker().fit(_texture((12, 9), 0)).box_.tolist() == [0, 0, 9, 12]


def test_estimator_contract():
    check_estimator(MOSSETracker(random_state=0))


def test_save_and_load_keep_the_state(tmp_path):
    tracker = MOSSETracker(random_state=0).fit(_scene(40, 40), (40, 40, 72, 72))
    tracker.update(_scene(42, 41))
    nupyml.save(tracker, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    for frame in (_scene(44, 42), _scene(46, 44)):
        assert loaded.update(frame).tolist() == tracker.update(frame).tolist()
        np.testing.assert_array_equal(loaded.response_, tracker.response_)


def test_update_before_fit_raises():
    with pytest.raises(RuntimeError):
        MOSSETracker().update(np.ones((8, 8)))


@pytest.mark.parametrize("frame, message", [
    (np.ones(8), "frame"),
    (np.ones((0, 5)), "frame"),
    (np.ones((1, 1)), "at least 3"),
    (np.ones((8, 8)), "one grey level"),
    (np.full((8, 8), np.nan), "NaN"),
    (-np.eye(8), "negative"),
])
def test_bad_frames(frame, message):
    with pytest.raises(ValueError, match=message):
        MOSSETracker().fit(frame)


@pytest.mark.parametrize("box, message", [
    ((0, 0, 8), "4 whole numbers"),
    ((0.5, 0, 8, 8), "4 whole numbers"),
    ((-1, 0, 8, 8), "leaves"),
    ((0, 0, 17, 8), "leaves"),
    ((0, 0, 8, 17), "leaves"),
    ((0, 0, 2, 8), "at least 3"),
    ((8, 8, 0, 0), "at least 3"),
])
def test_bad_boxes(box, message):
    with pytest.raises(ValueError, match=message):
        MOSSETracker().fit(_texture((16, 16), 0), box)


@pytest.mark.parametrize("params", [
    {"sigma": 0}, {"learning_rate": 1.5}, {"learning_rate": -0.1}, {"regularization": -1},
    {"n_perturbations": -1}, {"perturbation": 1.0}, {"psr_threshold": np.nan},
])
def test_bad_parameters(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        MOSSETracker(**params).fit(_texture((16, 16), 0))
