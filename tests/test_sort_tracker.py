"""SortTracker (Bewley et al., 2016) against brute force, KalmanFilter and drawn tracks."""
from itertools import permutations

import numpy as np
import pytest

from nupyml import persistence
from nupyml.image import SortTracker
from nupyml.timeseries import KalmanFilter
from nupyml.utils.estimator_checks import check_estimator


def box(u, v, w=20.0, h=40.0):
    return [u - w / 2, v - h / 2, u + w / 2, v + h / 2]


def overlap(a, b):
    """Intersection over union of two boxes, one pair at a time."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def brute_pairs(old, new, threshold):
    """The pairs of the assignment with the largest total overlap, over all
    orders, without those below the threshold."""
    n = max(len(old), len(new))
    table = np.zeros((n, n))
    for i, a in enumerate(old):
        for j, b in enumerate(new):
            table[i, j] = overlap(a, b)
    best = max(permutations(range(n)), key=lambda p: sum(table[i, p[i]] for i in range(n)))
    return {(i, best[i]) for i in range(len(old))
            if best[i] < len(new) and table[i, best[i]] >= threshold}


@pytest.mark.parametrize("threshold", [0.05, 0.3, 0.6])
def test_association_equals_the_search_over_all_orders(threshold):
    rng = np.random.default_rng(0)
    n_pairs = 0
    for _ in range(150):
        old = [box(*rng.uniform(0, 40, 2), *rng.uniform(15, 30, 2))
               for _ in range(rng.integers(1, 6))]
        new = [box(*rng.uniform(0, 40, 2), *rng.uniform(15, 30, 2))
               for _ in range(rng.integers(1, 6))]
        tracker = SortTracker(max_age=1, min_hits=0, iou_threshold=threshold)
        _, ids = tracker.update(old)
        assert list(ids) == list(range(len(old)))
        # after one frame the velocity is 0, so each prediction is its old box
        boxes, ids = tracker.update(new)
        kept = brute_pairs(old, new, threshold)
        n_pairs += len(kept)
        assert {i for i in ids if i < len(old)} == {i for i, _ in kept}
        assert len(ids) == len(new)
        for i, j in kept:
            got = boxes[list(ids).index(i)]
            # the filtered box lies between the prediction and the detection
            assert overlap(got, new[j]) > overlap(old[i], new[j]) - 1e-9
    assert n_pairs > 20


def test_the_assignment_is_global_and_not_greedy():
    # IoU of track 0 with a, b: 0.82 and 0.67; of track 1: 0.60 and 0.18.
    # Greedy takes (0, a) first; the best total is (0, b) with (1, a).
    old = [box(0, 0, 20, 20), box(-7, 0, 20, 20)]
    a, b = box(-2, 0, 20, 20), box(4, 0, 20, 20)
    tracker = SortTracker(min_hits=0, iou_threshold=0.1)
    tracker.update(old)
    boxes, ids = tracker.update([a, b])
    assert list(ids) == [0, 1]
    centres = (boxes[:, 0] + boxes[:, 2]) / 2
    assert centres[0] > 0 > centres[1]


def test_one_track_is_the_kalman_filter_of_the_authors_noise_values():
    F = np.eye(7)
    F[0, 4] = F[1, 5] = F[2, 6] = 1
    rng = np.random.default_rng(1)
    detections, measured = [], []
    for t in range(12):
        u, v = 100 + 4 * t + rng.normal(), 50 - 2 * t + rng.normal()
        w, h = 30 + t + rng.normal(), 60 + t + rng.normal()
        detections.append(box(u, v, w, h))
        measured.append([u, v, w * h, w / h])
    reference = KalmanFilter(
        F=F, H=np.eye(4, 7), Q=np.diag([1, 1, 1, 1, 0.01, 0.01, 0.0001]),
        R=np.diag([1, 1, 10, 10]), x0=np.r_[measured[0], 0, 0, 0],
        P0=np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4]))
    means, covs = reference.filter(measured[1:])

    tracker = SortTracker(min_hits=0)
    tracker.update([detections[0]])
    for t in range(1, 12):
        boxes, ids = tracker.update([detections[t]])
        assert list(ids) == [0]
        np.testing.assert_allclose(tracker.means_[0], means[t - 1], rtol=1e-9)
        np.testing.assert_allclose(tracker.covariances_[0], covs[t - 1], rtol=1e-7,
                                   atol=1e-7)
        u, v, s, r = means[t - 1][:4]
        np.testing.assert_allclose(boxes[0], box(u, v, np.sqrt(s * r), np.sqrt(s / r)))


def test_crossing_objects_keep_their_ids():
    """Two boxes on straight lines pass each other; the velocity tells them apart."""
    tracker = SortTracker(min_hits=0)
    for t in range(40):
        a, b = box(10 + 5 * t, 100), box(205 - 5 * t, 106)
        # the order of the detections changes from frame to frame
        boxes, ids = tracker.update([a, b] if t % 2 else [b, a])
        assert list(ids) == [0, 1]
        centres = (boxes[:, 0] + boxes[:, 2]) / 2
        if t > 3:
            # id 0 went to b, the first detection of frame 0
            np.testing.assert_allclose(centres, [205 - 5 * t, 10 + 5 * t], atol=2.0)
    assert tracker.n_ids_ == 2


def test_min_hits_counts_frames_in_a_row_after_the_first():
    tracker = SortTracker(max_age=2, min_hits=2)
    seen = [tracker.update([box(50, 50)] if present else [])[1].tolist()
            for present in [1, 1, 0, 1, 1, 0, 1]]
    # frames 1 and 2: first detection and one hit; frame 3 resets the count;
    # frames 4 and 5 give two hits in a row; frame 7 needs no new probation
    assert seen == [[], [], [], [], [0], [], [0]]


def test_the_first_report_of_a_steady_object_is_frame_min_hits_plus_one():
    tracker = SortTracker(min_hits=3)
    assert [len(tracker.update([box(50, 50)])[1]) for _ in range(5)] == [0, 0, 0, 1, 1]


def test_a_false_detection_takes_no_id():
    tracker = SortTracker(min_hits=1)
    tracker.update([box(50, 50), box(500, 500)])
    _, ids = tracker.update([box(50, 50), box(900, 900)])
    assert ids.tolist() == [0] and tracker.n_ids_ == 1


def test_ids_come_in_increasing_order_when_an_older_track_gets_its_id_later():
    a, b = box(0, 0), box(500, 0)
    tracker = SortTracker(max_age=3, min_hits=2)
    for frame in [[a], [a, b], [b], [a, b]]:
        tracker.update(frame)
    # b has id 0 from frame 4; a lost its count in frame 3 and gets id 1 now
    boxes, ids = tracker.update([a, b])
    assert tracker.ids_.tolist() == [1, 0]
    assert ids.tolist() == [0, 1]
    np.testing.assert_allclose((boxes[:, 0] + boxes[:, 2]) / 2, [500, 0], atol=1e-6)


@pytest.mark.parametrize("max_age", [0, 1, 3])
def test_max_age_is_the_longest_gap_that_keeps_the_id(max_age):
    for gap, expected in [(max_age, 0), (max_age + 1, 1)]:
        tracker = SortTracker(max_age=max_age, min_hits=0)
        tracker.update([box(50, 50)])
        for _ in range(gap):
            assert len(tracker.update([])[1]) == 0
        assert tracker.update([box(50, 50)])[1].tolist() == [expected]
        assert len(tracker.ids_) == 1


def test_a_track_moves_on_through_a_gap():
    tracker = SortTracker(max_age=5, min_hits=0)
    for t in range(20):
        tracker.update([box(10 * t, 100)])
    for _ in range(4):
        tracker.update([])
    boxes, ids = tracker.update([box(240, 100)])    # 40 away from the last one
    assert ids.tolist() == [0]
    np.testing.assert_allclose((boxes[0, 0] + boxes[0, 2]) / 2, 240, atol=1.0)


def test_a_shrinking_box_keeps_a_positive_area_through_a_gap():
    tracker = SortTracker(max_age=50, min_hits=0)
    for area in [900, 700, 500, 300, 100]:
        tracker.update([box(50, 50, area ** 0.5, area ** 0.5)])
    assert tracker.means_[0, 6] < 0
    for _ in range(50):
        tracker.update([])
        assert tracker.means_[0, 2] > 0
    assert np.isfinite(tracker.means_).all()


def test_an_overlap_equal_to_the_threshold_is_a_pair():
    # boxes of width 2 shifted by 1: intersection 1, union 3
    for threshold, expected in [(1 / 3, [0]), (0.34, [1])]:
        tracker = SortTracker(min_hits=0, iou_threshold=threshold)
        tracker.update([[0, 0, 2, 1]])
        assert tracker.update([[1, 0, 3, 1]])[1].tolist() == expected


def test_empty_frames_and_reset():
    tracker = SortTracker(min_hits=0)
    boxes, ids = tracker.update([])
    assert boxes.shape == (0, 4) and ids.shape == (0,) and ids.dtype.kind == "i"
    assert tracker.update(np.zeros((0, 4)))[0].shape == (0, 4)
    tracker.update([box(5, 5)])
    assert tracker.n_frames_ == 3
    assert tracker.reset() is tracker
    assert tracker.n_frames_ == 0 and tracker.n_ids_ == 0 and len(tracker.ids_) == 0
    assert tracker.update([box(5, 5)])[1].tolist() == [0]


def test_two_equal_detections_make_two_tracks():
    tracker = SortTracker(min_hits=0)
    for _ in range(3):
        _, ids = tracker.update([box(5, 5), box(5, 5)])
        assert ids.tolist() == [0, 1]


@pytest.mark.parametrize("bad", [
    [[0, 0, 1]], [0, 0, 1, 1], np.zeros((0, 5)), [[0, 0, np.nan, 1]],
    [[0, 0, np.inf, 1]], [[1, 0, 0, 1]], [[0, 0, 1, 0]],
    # the area or the ratio is outside the floats
    [[0, 0, 1e300, 1e300]], [[0, 0, 1e-200, 1e-200]], [[0, 0, 1e200, 1e-200]],
    [[0, 0, 1e155, 1e145]],
])
def test_bad_boxes_raise_and_change_nothing(bad):
    tracker = SortTracker()
    tracker.update([box(5, 5)])
    with pytest.raises(ValueError):
        tracker.update(bad)
    assert tracker.n_frames_ == 1 and len(tracker.ids_) == 1


@pytest.mark.parametrize("params", [
    {"max_age": -1}, {"max_age": 1.5}, {"min_hits": -1}, {"iou_threshold": 0.0},
    {"iou_threshold": 1.1}, {"iou_threshold": np.nan},
])
def test_bad_parameters_raise_at_update(params):
    tracker = SortTracker(**params)
    with pytest.raises(ValueError, match=next(iter(params))):
        tracker.update([box(5, 5)])


def test_fit_is_update_over_each_frame_from_no_track():
    frames = [[box(10 * t, 10), box(200, 10 * t)] for t in range(6)]
    tracker = SortTracker(min_hits=1)
    tracker.update([box(900, 900)])
    assert tracker.fit(frames) is tracker
    online = SortTracker(min_hits=1)
    for (boxes, ids), frame in zip(tracker.tracks_, frames):
        want_boxes, want_ids = online.update(frame)
        np.testing.assert_array_equal(boxes, want_boxes)
        np.testing.assert_array_equal(ids, want_ids)
    assert tracker.n_frames_ == 6 and tracker.n_ids_ == 2 and len(tracker.tracks_) == 6
    assert tracker.fit([]).tracks_ == [] and tracker.n_frames_ == 0
    assert not hasattr(tracker.reset(), "tracks_")


def test_check_estimator_passes():
    assert "check_fit_returns_self" in check_estimator(SortTracker())


def test_save_and_load_go_on_as_the_original(tmp_path):
    tracker = SortTracker(max_age=2, min_hits=1)
    for t in range(4):
        tracker.update([box(10 * t, 10), box(200, 10 * t)])
    persistence.save(tracker, tmp_path / "tracker.npz")
    loaded = persistence.load(tmp_path / "tracker.npz")
    for t in range(4, 8):
        frame = [box(10 * t, 10), box(200, 10 * t), box(400, 400)]
        want, got = tracker.update(frame), loaded.update(frame)
        np.testing.assert_array_equal(want[0], got[0])
        np.testing.assert_array_equal(want[1], got[1])
    assert loaded.n_ids_ == tracker.n_ids_ == 3
