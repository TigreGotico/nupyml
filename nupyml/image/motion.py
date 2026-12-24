"""Motion and presence from a fixed camera: background models, motion history
and block matching.

A frame is 2-D gray or (height, width, channels). ``uint8`` and ``uint16``
frames are divided by the largest value of their type and float frames are
taken as in [0, 1], so the variance and threshold parameters are in [0, 1]
units. The streaming classes do not check the range of floats;
``block_matching`` does.

The streaming classes take one frame a call: ``apply(frame)`` returns the result
for that frame and ``partial_fit(frame)`` only updates the state. ``fit(frames)``
starts again and runs over a sequence; a single 2-D array is one gray frame. Pass
one colour frame as ``frames[None]``, or its rows are read as gray frames.
"""
import numpy as np

from ..base import BaseEstimator
from .color import _unit


def _frame(frame, bounded=False):
    x = _unit(frame, bounded)
    if x.ndim == 2:
        x = x[..., None]
    if x.ndim != 3 or x.size == 0:
        raise ValueError("a frame is (height, width) or (height, width, channels)")
    if not np.isfinite(x).all():
        raise ValueError("the frame contains NaN or infinity")
    return x


class _Stream(BaseEstimator):
    def fit(self, frames, y=None):
        """Forget the state and learn from each frame in turn."""
        frames = np.asarray(frames)
        if frames.ndim == 2:
            frames = frames[None]
        if len(frames) == 0:
            raise ValueError("fit needs at least one frame")
        vars(self).pop("frame_shape_", None)
        for frame in frames:
            self.partial_fit(frame)
        return self

    def partial_fit(self, frame, y=None):
        """Update the state with one frame."""
        x = _frame(frame)
        if not hasattr(self, "frame_shape_"):
            self._start(x)
            self.frame_shape_ = x.shape
        elif x.shape != self.frame_shape_:
            raise ValueError(f"the frame has shape {x.shape}, the state has "
                             f"{self.frame_shape_}")
        else:
            self._update(x)
        return self


class SingleGaussianBackground(_Stream):
    """One normal distribution for each pixel of the empty scene.

    Wren, Azarbayejani, Darrell and Pentland (1996, 1997), "Pfinder: real-time
    tracking of the human body". A pixel is foreground when its Mahalanobis
    distance from the background, divided by the root of the number of
    channels, is above ``threshold``, so one value serves gray and colour; only background pixels
    update the mean and variance, at ``learning_rate``. This is the scene model
    of Pfinder only. Deviations: one variance for each channel, not a full
    covariance; a threshold on the distance, where the paper compares with its
    models of the person; an update of the variance in the same way as the mean
    (the paper gives the formula for the mean); no shadow handling. The paper uses YUV colour
    (see ``rgb_to_ycbcr``). Use it for a steady indoor scene; it cannot learn a
    background that flickers, and what appears and then stays remains
    foreground.

    ``apply`` returns the boolean foreground mask, also kept in ``mask_``. The
    first frame is taken as background. Give ``uint8``, ``uint16`` or floats in [0, 1]; the range of floats
    is not checked.
    """

    def __init__(self, learning_rate=0.05, threshold=3.0, initial_variance=0.004,
                 min_variance=0.0002):
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.initial_variance = initial_variance
        self.min_variance = min_variance

    def _start(self, x):
        self.mean_ = x.copy()
        self.variance_ = np.full(x.shape, float(self.initial_variance))
        self.mask_ = np.zeros(x.shape[:2], bool)

    def _update(self, x):
        distance = ((x - self.mean_) ** 2 / self.variance_).mean(axis=-1)
        self.mask_ = distance > self.threshold ** 2
        rate = np.where(self.mask_, 0.0, self.learning_rate)[..., None]
        self.mean_ += rate * (x - self.mean_)
        self.variance_ += rate * ((x - self.mean_) ** 2 - self.variance_)
        np.maximum(self.variance_, self.min_variance, out=self.variance_)

    def apply(self, frame):
        """The foreground mask of ``frame``; the model then learns from it."""
        self.partial_fit(frame)
        return self.mask_


class GaussianMixtureBackground(_Stream):
    """Several normal distributions for each pixel, for a background that changes.

    Stauffer and Grimson (1999), "Adaptive background mixture models for
    real-time tracking". A sample matches the first component, in the order of
    weight over deviation, within ``match_sigmas`` deviations. The components
    that come first in that order, up to a weight of ``background_ratio``, are
    background. Use it where leaves, screens or lamps flicker, or light changes.

    Each component has one variance for all channels. Both this variance and the
    distance of a match take the mean of the squared differences over channels,
    where the paper writes their sum, so ``match_sigmas`` means the same for
    gray and colour. Use ``n_components`` of at least 2: with 1, a new object
    is background after one frame.
    Deviation from the paper: the mean and variance move at
    ``learning_rate / weight`` (at most 1), as in Zivkovic (2004), not at
    ``learning_rate`` times the density, which depends on the units of the
    frame.

    ``complexity_prior > 0`` adds the update of Zivkovic (2004), "Improved
    adaptive Gaussian mixture model for background subtraction": every weight
    loses ``learning_rate * complexity_prior`` a frame and a component at zero is
    dropped, so each pixel keeps only as many components as it needs. 0.05 is
    the value of the author's code in OpenCV. Only this update is taken: matching,
    order and new components stay as above, and a component is dropped when its
    weight reaches zero (OpenCV drops it one step earlier). The prior must be
    below 1.

    ``apply`` returns the boolean foreground mask, also kept in ``mask_``. The
    first frame is taken as background. ``weights_`` is (height, width,
    n_components), in the order of weight over deviation. Give ``uint8``,
    ``uint16`` or floats in [0, 1]; the range of floats is not checked.
    """

    def __init__(self, n_components=3, learning_rate=0.01, match_sigmas=2.5,
                 background_ratio=0.7, initial_variance=0.004,
                 min_variance=0.0002, complexity_prior=0.0):
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.match_sigmas = match_sigmas
        self.background_ratio = background_ratio
        self.initial_variance = initial_variance
        self.min_variance = min_variance
        self.complexity_prior = complexity_prior

    def _start(self, x):
        if self.n_components < 1:
            raise ValueError("n_components must be at least 1")
        if not 0 <= self.complexity_prior < 1:
            raise ValueError("complexity_prior must be at least 0 and below 1; "
                             f"got {self.complexity_prior}")
        shape = x.shape[:2] + (self.n_components,)
        self.weights_ = np.zeros(shape)
        self.weights_[..., 0] = 1
        self.means_ = np.repeat(x[:, :, None], self.n_components, axis=2)
        self.variances_ = np.full(shape, float(self.initial_variance))
        self.mask_ = np.zeros(x.shape[:2], bool)

    def _update(self, x):
        rate = self.learning_rate
        weights, means, variances = self.weights_, self.means_, self.variances_
        x = x[:, :, None]
        near = (((x - means) ** 2).mean(axis=-1)
                < self.match_sigmas ** 2 * variances) & (weights > 0)
        found = near.any(axis=-1)
        match = near & (np.arange(self.n_components) == near.argmax(axis=-1)[..., None])

        used = weights > 0
        weights += rate * (match - weights) - rate * self.complexity_prior * used
        np.maximum(weights, 0, out=weights)
        step = np.where(match, np.minimum(rate / np.where(match, weights, 1), 1), 0)
        means += step[..., None] * (x - means)
        variances += step * (((x - means) ** 2).mean(axis=-1) - variances)

        # a pixel with no match gives up its last (least probable) component
        new = ~found
        means[new, -1] = x[new, 0]
        variances[new, -1] = self.initial_variance
        weights[new, -1] = rate
        match[new, -1] = True
        np.maximum(variances, self.min_variance, out=variances)
        weights /= weights.sum(axis=-1, keepdims=True)

        order = np.argsort(-weights / np.sqrt(variances), axis=-1, kind="stable")
        self.weights_ = np.take_along_axis(weights, order, axis=-1)
        self.means_ = np.take_along_axis(means, order[..., None], axis=2)
        self.variances_ = np.take_along_axis(variances, order, axis=-1)
        match = np.take_along_axis(match, order, axis=-1)
        before = np.cumsum(self.weights_, axis=-1) - self.weights_
        background = before <= self.background_ratio
        self.mask_ = new | ~(match & background).any(axis=-1)

    def apply(self, frame):
        """The foreground mask of ``frame``; the model then learns from it."""
        self.partial_fit(frame)
        return self.mask_


class MotionHistory(_Stream):
    """One image that shows where something moved, and how long ago.

    Bobick and Davis (1996), "Real-time recognition of activity using temporal
    templates", and (2001), "The recognition of human movement using temporal
    templates". A pixel that changes by more than ``threshold`` since the last
    frame is set to ``duration``; each other pixel falls by one a frame, down to
    zero. ``history_`` is the motion history image (bright is recent) and
    ``motion_energy_`` the motion energy image: the pixels that moved in the
    last ``duration`` frames. For gestures, give ``hu_moments`` of both to a
    classifier. The motion mask is a plain difference of two frames; a colour
    pixel changes when any channel does. Give ``uint8``, ``uint16`` or floats in [0, 1]; the range of floats
    is not checked.
    """

    def __init__(self, duration=15, threshold=0.1):
        self.duration = duration
        self.threshold = threshold

    def _start(self, x):
        self.previous_ = x.copy()
        self.history_ = np.zeros(x.shape[:2])
        self.motion_energy_ = np.zeros(x.shape[:2], bool)

    def _update(self, x):
        moved = (np.abs(x - self.previous_) > self.threshold).any(axis=-1)
        self.previous_ = x.copy()
        self.history_ = np.where(moved, float(self.duration),
                                 np.maximum(self.history_ - 1, 0))
        self.motion_energy_ = self.history_ > 0

    def apply(self, frame):
        """Add one frame and return the motion history image."""
        self.partial_fit(frame)
        return self.history_


def block_matching(frame1, frame2, block_size=16, search_radius=7):
    """For each block of ``frame1``, the shift that finds it again in ``frame2``.

    Jain and Jain (1981), "Displacement measurement and its application in
    interframe image coding". This is the full search of every shift up to
    ``search_radius``, with the sum of absolute differences; the paper has a
    faster partial search and uses the squared error. Use it for coarse motion
    on a small processor.

    Returns (rows, columns, 2): ``(u, v)``, the shift to the right and down, as
    ``lucas_kanade`` does. Blocks do not overlap; a rest at the right or bottom
    is left out. Of equal costs the shortest shift wins.
    """
    a, b = _frame(frame1, bounded=True), _frame(frame2, bounded=True)
    if a.shape != b.shape:
        raise ValueError("the two frames must have the same shape")
    rows, cols = a.shape[0] // block_size, a.shape[1] // block_size
    if rows == 0 or cols == 0:
        raise ValueError("the frame is smaller than one block")
    r, height, width = search_radius, rows * block_size, cols * block_size
    padded = np.pad(b, ((r, r), (r, r), (0, 0)), constant_values=np.inf)
    a = a[:height, :width]
    best = np.full((rows, cols), np.inf)
    flow = np.zeros((rows, cols, 2), int)
    span = range(-r, r + 1)
    for v, u in sorted(((v, u) for v in span for u in span),
                       key=lambda s: s[0] ** 2 + s[1] ** 2):
        difference = np.abs(a - padded[r + v:r + v + height, r + u:r + u + width])
        cost = difference.reshape(rows, block_size, cols, block_size, -1).sum(axis=(1, 3, 4))
        better = cost < best - 1e-9          # equal costs differ by rounding
        best[better] = cost[better]
        flow[better] = u, v
    return flow
