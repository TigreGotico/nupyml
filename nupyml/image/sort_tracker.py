"""SORT: keep the identity of detected boxes from frame to frame.

A detector finds boxes in one image at a time and does not know which box of
this image is which box of the last one. SORT gives each object a Kalman filter
with a constant-velocity model. In each frame it predicts where each known box
went, pairs the predictions with the detections so that the total overlap is
largest, and corrects each filter with its detection.

It reads box geometry only, no pixels. It is fast, and it loses the identity of
an object that stays hidden or that jumps further than its own size.
"""
import numbers

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..base import BaseEstimator

# State (u, v, s, r, du, dv, ds): centre, area, width / height, and the change
# of the first three per frame. A detection measures the first four.
_F = np.eye(7)
_F[:3, 4:] = np.eye(3)
_H = np.eye(4, 7)
# The paper gives no noise values. These are those of the authors' code. They
# are in pixels, so boxes in other units give another balance.
_Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])
_R = np.diag([1.0, 1.0, 10.0, 10.0])
_P0 = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4])


def _to_measurement(boxes):
    """``(x1, y1, x2, y2)`` rows to ``(u, v, s, r)`` rows."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    return np.column_stack([boxes[:, 0] + w / 2, boxes[:, 1] + h / 2, w * h, w / h])


def _to_boxes(states):
    """The ``(x1, y1, x2, y2)`` rows of ``(u, v, s, r, ...)`` rows."""
    u, v, s, r = states[:, :4].T
    w = np.sqrt(s * r)
    h = s / w
    return np.column_stack([u - w / 2, v - h / 2, u + w / 2, v + h / 2])


def _iou(a, b):
    """Intersection over union of each box of ``a`` with each box of ``b``."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(high - low, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


class SortTracker(BaseEstimator):
    """Online multi-object tracker SORT (Bewley et al., 2016).

    Bewley, Ge, Ott, Ramos and Upcroft, "Simple online and realtime tracking".

    Call ``update`` once for each frame, in order, with the boxes of a detector,
    and call it for a frame with no detection too, or give ``fit`` all frames of
    a video at once. Use it to count objects or to follow them when a detector
    runs on each frame.

    Parameters
    ----------
    max_age : int
        The largest number of frames in a row without a detection that a track
        survives. A longer gap removes it, and the object then gets a new id.
    min_hits : int
        A new track gets an id, and is reported, after it has a detection in
        this many frames in a row that follow its first one. This holds back
        false detections. With 0 each detection is reported at once.
    iou_threshold : float
        A detection and a predicted box with a smaller intersection over union
        are not a pair. In ``(0, 1]``.

    Attributes
    ----------
    tracks_ : list of (boxes, ids)
        Set by ``fit``: what ``update`` gives for each frame of its video.
    n_frames_ : int
        Frames seen.
    n_ids_ : int
        Ids given so far, which are ``0`` to ``n_ids_ - 1``.
    ids_ : ndarray of int, shape (n_tracks,)
        The id of each live track, ``-1`` while it has none.
    means_, covariances_ : ndarray, shapes (n_tracks, 7) and (n_tracks, 7, 7)
        The Kalman state of each live track: centre ``u, v``, area ``s``,
        width over height ``r``, and the change of ``u, v, s`` per frame.

    Differences from the paper and the authors' code: a track that has its id
    keeps it through a gap without a new probation; the first frames of a
    video get no exemption from ``min_hits``; an id is given when the track is
    first reported, so false detections leave no holes in the numbers. The
    pairs always come from one assignment over all overlaps, as in the paper;
    the authors' code takes the pairs above the threshold at once when no box
    has two of them, so it keeps a pair that the assignment gives up for two
    pairs below the threshold with a larger sum. The
    values of ``max_age``, ``min_hits`` and ``iou_threshold``, and the noise of
    the filter, are those of the authors' code.
    """

    _estimator_tags = {"input": "detections"}

    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

    def fit(self, X, y=None):
        """Track the video ``X``, one ``(n_detections, 4)`` array for each frame.

        It starts from no track. ``update`` then goes on after the last frame.
        ``y`` is ignored.
        """
        self.reset()
        self.tracks_ = [self.update(frame) for frame in X]
        return self

    def reset(self):
        """Forget all tracks and start the ids at 0 again."""
        self.__dict__.pop("tracks_", None)
        self.n_frames_ = 0
        self.n_ids_ = 0
        self.means_ = np.zeros((0, 7))
        self.covariances_ = np.zeros((0, 7, 7))
        self.ids_ = np.zeros(0, dtype=np.int64)
        self._hits = np.zeros(0, dtype=np.int64)
        self._misses = np.zeros(0, dtype=np.int64)
        return self

    def update(self, detections):
        """Take the detections of the next frame.

        Parameters
        ----------
        detections : array-like, shape (n_detections, 4)
            Boxes ``(x1, y1, x2, y2)`` in pixels, as ``non_max_suppression``
            takes them. An empty list stands for a frame with no detection.

        Returns
        -------
        boxes : ndarray, shape (n, 4)
            The filtered box of each reported track: one that has an id and a
            detection in this frame.
        ids : ndarray of int, shape (n,)
            The id of each box, in increasing order.
        """
        boxes = self._check(detections)
        if not hasattr(self, "n_frames_"):     # the first frame
            self.reset()
        self.n_frames_ += 1
        self._predict()

        matched_tracks = matched_boxes = np.zeros(0, dtype=np.int64)
        if len(boxes) and len(self.ids_):
            overlap = _iou(_to_boxes(self.means_), boxes)
            rows, cols = linear_sum_assignment(overlap, maximize=True)
            good = overlap[rows, cols] >= self.iou_threshold
            matched_tracks, matched_boxes = rows[good], cols[good]
        self._correct(matched_tracks, _to_measurement(boxes[matched_boxes]))

        seen = np.zeros(len(self.ids_), dtype=bool)
        seen[matched_tracks] = True
        self._hits = np.where(seen, self._hits + 1, 0)
        self._misses = np.where(seen, 0, self._misses + 1)

        # each detection with no pair starts a track
        new = np.ones(len(boxes), dtype=bool)
        new[matched_boxes] = False
        self._start(_to_measurement(boxes[new]))

        self._keep(self._misses <= self.max_age)
        detected = self._misses == 0
        ready = detected & (self.ids_ < 0) & (self._hits >= self.min_hits)
        self.ids_[ready] = self.n_ids_ + np.arange(ready.sum())
        self.n_ids_ += int(ready.sum())

        shown = np.flatnonzero(detected & (self.ids_ >= 0))
        shown = shown[np.argsort(self.ids_[shown])]
        return _to_boxes(self.means_[shown]), self.ids_[shown]

    def _check(self, detections):
        for name, low in (("max_age", self.max_age), ("min_hits", self.min_hits)):
            if not isinstance(low, numbers.Integral) or low < 0:
                raise ValueError(f"{name} must be an integer of 0 or more, got {low!r}")
        if not 0 < self.iou_threshold <= 1:
            raise ValueError(f"iou_threshold must be in (0, 1], got {self.iou_threshold!r}")
        boxes = np.asarray(detections, float)
        if boxes.shape == (0,):
            boxes = boxes.reshape(0, 4)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"detections must have shape (n, 4), got {boxes.shape}")
        if not np.isfinite(boxes).all():
            raise ValueError("detections contain NaN or infinity")
        if (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError("each box needs x2 > x1 and y2 > y1")
        with np.errstate(all="ignore"):     # an area or a ratio outside the floats
            if not np.isfinite(_to_boxes(_to_measurement(boxes))).all():
                raise ValueError("a box is too large, too small or too thin for float64")
        return boxes

    def _predict(self):
        # an area that would reach 0 stops its change, so that each box is real
        self.means_[self.means_[:, 2] + self.means_[:, 6] <= 0, 6] = 0.0
        self.means_ = self.means_ @ _F.T
        self.covariances_ = _F @ self.covariances_ @ _F.T + _Q

    def _correct(self, tracks, measured):
        P = self.covariances_[tracks]
        HP = _H @ P
        S = HP @ _H.T + _R
        gain = np.linalg.solve(S, HP).transpose(0, 2, 1)     # P H' S^-1
        innovation = measured - self.means_[tracks, :4]
        self.means_[tracks] += (gain @ innovation[:, :, None])[:, :, 0]
        self.covariances_[tracks] = P - gain @ HP

    def _start(self, measured):
        n = len(measured)
        means = np.hstack([measured, np.zeros((n, 3))])
        self.means_ = np.vstack([self.means_, means])
        self.covariances_ = np.concatenate([self.covariances_, np.tile(_P0, (n, 1, 1))])
        self.ids_ = np.concatenate([self.ids_, np.full(n, -1, dtype=np.int64)])
        zeros = np.zeros(n, dtype=np.int64)
        self._hits = np.concatenate([self._hits, zeros])
        self._misses = np.concatenate([self._misses, zeros])

    def _keep(self, alive):
        self.means_ = self.means_[alive]
        self.covariances_ = self.covariances_[alive]
        self.ids_ = self.ids_[alive]
        self._hits = self._hits[alive]
        self._misses = self._misses[alive]


__all__ = ["SortTracker"]
