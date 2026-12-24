"""Follow one object through a video with an adaptive correlation filter."""
import numpy as np
from scipy.ndimage import map_coordinates

from ..base import BaseEstimator, check_is_fitted
from ..utils import check_random_state

# half of the 11 x 11 square around the peak that the sidelobe leaves out
_PEAK_RADIUS = 5


def _frame(X):
    frame = np.asarray(X, float)
    if frame.ndim == 3:
        frame = frame.mean(axis=2)
    if frame.ndim != 2 or frame.size == 0:
        raise ValueError(f"a frame is a (height, width) or (height, width, "
                         f"channels) array with pixels, got shape {np.shape(X)}")
    if not np.isfinite(frame).all():
        raise ValueError("the frame contains NaN or infinity")
    if frame.min() < 0:
        raise ValueError("pixel values must not be negative")
    return frame


def _sample(frame, center, shape, matrix):
    """The window of ``shape`` around ``center``, warped by the 2 x 2 ``matrix``.

    A point outside the frame takes the value of the nearest pixel.
    """
    offsets = np.indices(shape) - (np.array(shape) // 2)[:, None, None]
    points = np.tensordot(matrix, offsets, axes=1) + center[:, None, None]
    return map_coordinates(frame, points, order=1, mode="nearest")


def _spectrum(window):
    """Log, zero mean, unit norm, cosine window, then the 2-D Fourier transform."""
    values = np.log1p(window)
    if np.ptp(values) == 0:
        values = np.zeros_like(values)
    else:
        values -= values.mean()
        values /= np.abs(values).max()  # the squares of very small values are 0
        values /= np.linalg.norm(values)
    height, width = values.shape
    return np.fft.rfft2(values * np.outer(np.hanning(height), np.hanning(width)))


def _peak_to_sidelobe(response, peak):
    """How far the peak stands above the rest, in standard deviations of the rest.

    NaN when the response is so small that nothing is left around the peak.
    """
    if np.ptp(response) == 0:
        return 0.0
    sidelobe = np.ones(response.shape, bool)
    sidelobe[tuple(slice(max(0, p - _PEAK_RADIUS), p + _PEAK_RADIUS + 1)
                   for p in peak)] = False
    rest = response[sidelobe]
    if rest.size == 0:
        return np.nan
    if rest.std() == 0:
        return 0.0
    return float((response[peak] - rest.mean()) / rest.std())


class MOSSETracker(BaseEstimator):
    """Track one object with a MOSSE correlation filter (Bolme et al., 2010).

    D. S. Bolme, J. R. Beveridge, B. A. Draper and Y. M. Lui, "Visual Object
    Tracking using Adaptive Correlation Filters", CVPR 2010.

    ``fit`` learns a filter whose response on the box of the first frame is a
    Gaussian peak at the centre. ``update`` correlates the filter with the next
    frame, moves the box to the peak and learns the new appearance. All of this
    is element-wise work on 2-D Fourier transforms, so it is cheap. Use it to
    follow one object that moves by a small part of its box between two frames.
    Half a box is the limit of the method, and the cosine window lowers it: with
    the default parameters, expect steps up to about an eighth of the side of a
    box of 48 pixels or more, and smaller steps for a smaller box. The box
    keeps its size: the tracker does not estimate scale or rotation.

    The filter is ``numerator_ / (denominator_ + regularization)``, the
    conjugate filter H* of the paper.

    Differences from the paper:

    * ``numerator_`` and ``denominator_`` start as means over the training
      windows, not sums. The first filter is the same without regularization,
      and it weighs as much as one frame in the running average.
    * The box itself is a training window, in addition to the perturbed ones.
    * The paper does not give the size of the random affine perturbations.
      Here each entry of the 2 x 2 matrix moves from the identity by at most
      ``perturbation``, and the centre stays.
    * The logarithm is ``log(1 + pixel)``, and a window that leaves the frame
      repeats the edge pixels.
    * A colour frame becomes grey: each pixel is the mean of its channels.
    * The default ``regularization`` of 0.1 is the value of figure 4 of the
      paper. That figure compares filters, and it uses its own image scale.

    Parameters
    ----------
    sigma : float
        Standard deviation of the wanted Gaussian peak, in pixels.
    learning_rate : float in [0, 1]
        Weight of the newest frame in the filter. 0 keeps the first filter.
    regularization : float
        Added to the energy spectrum. It prevents division by a small number.
    n_perturbations : int
        Number of randomly warped copies of the first box to learn from.
    perturbation : float in [0, 1)
        Size of the random warp.
    psr_threshold : float
        A frame with a lower peak-to-sidelobe ratio counts as lost: the box
        stays and the filter does not change. The ratio leaves out an 11 x 11
        square around the peak. A small box keeps few pixels outside it and
        gives low ratios, so lower the threshold for it. A box with no side
        above 6 pixels keeps none, and only a flat response counts as lost.
    random_state : None, int or RandomState
        Seed of the perturbations.

    Attributes
    ----------
    box_ : ndarray of 4 ints
        ``(x1, y1, x2, y2)`` of the object, with ``x2`` and ``y2`` excluded. The
        centre stays in the frame, so the box can cross its edge.
    found_ : bool
        False when the last frame counted as lost.
    psr_ : float
        Peak-to-sidelobe ratio of the last response. NaN for a box too small to
        have a sidelobe.
    response_ : ndarray
        Last correlation output, of the size of the box.
    numerator_, denominator_ : ndarray
        The two running averages, as half spectra (``numpy.fft.rfft2``).

    Examples
    --------
    >>> import numpy as np
    >>> from nupyml.image import MOSSETracker
    >>> frame = np.random.RandomState(0).uniform(size=(64, 64))
    >>> tracker = MOSSETracker(random_state=0).fit(frame, (16, 16, 48, 48))
    >>> tracker.update(np.roll(frame, (3, -2), axis=(0, 1))).tolist()
    [14, 19, 46, 51]
    """

    _estimator_tags = {"requires_positive_X": True}

    def __init__(self, sigma=2.0, learning_rate=0.125, regularization=0.1,
                 n_perturbations=8, perturbation=0.1, psr_threshold=7.0,
                 random_state=None):
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_perturbations = n_perturbations
        self.perturbation = perturbation
        self.psr_threshold = psr_threshold
        self.random_state = random_state

    def _check_params(self):
        if not self.sigma > 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if not 0 <= self.learning_rate <= 1:
            raise ValueError(f"learning_rate must be in [0, 1], got {self.learning_rate}")
        if not self.regularization >= 0:
            raise ValueError(f"regularization must not be negative, "
                             f"got {self.regularization}")
        if not self.n_perturbations >= 0:
            raise ValueError(f"n_perturbations must not be negative, "
                             f"got {self.n_perturbations}")
        if not 0 <= self.perturbation < 1:
            raise ValueError(f"perturbation must be in [0, 1), got {self.perturbation}")
        if np.isnan(self.psr_threshold):
            raise ValueError("psr_threshold must not be NaN")

    def _target(self):
        """Spectrum of the wanted output: a Gaussian at the centre of the box."""
        height, width = self.shape_
        y, x = np.ogrid[:height, :width]
        squared = (y - height // 2) ** 2 + (x - width // 2) ** 2
        return np.fft.rfft2(np.exp(-squared / (2 * self.sigma ** 2)))

    def _respond(self, spectrum):
        energy = self.denominator_ + self.regularization
        conjugate_filter = np.divide(self.numerator_, energy, where=energy > 0,
                                     out=np.zeros_like(self.numerator_))
        return np.fft.irfft2(spectrum * conjugate_filter, s=self.shape_)

    def _box(self):
        corner = self.center_ - np.array(self.shape_) // 2
        return np.concatenate([corner[::-1], (corner + self.shape_)[::-1]])

    def fit(self, X, box=None):
        """Learn the object inside ``box`` of the frame ``X``.

        ``box`` is ``(x1, y1, x2, y2)`` in whole pixels, inside the frame, with
        at least 3 pixels on each side. None takes the whole frame.
        """
        self._check_params()
        frame = _frame(X)
        height, width = frame.shape
        box = np.asarray((0, 0, width, height) if box is None else box)
        if box.shape != (4,) or not np.array_equal(box, np.round(box)):
            raise ValueError(f"box must be 4 whole numbers (x1, y1, x2, y2), got {box}")
        x1, y1, x2, y2 = box.astype(int)
        if not (0 <= x1 and x2 <= width and 0 <= y1 and y2 <= height):
            raise ValueError(f"box {box} leaves the {width} x {height} frame")
        if x2 - x1 < 3 or y2 - y1 < 3:
            raise ValueError(f"box {box} needs at least 3 pixels on each side")
        if np.ptp(frame[y1:y2, x1:x2]) == 0:
            raise ValueError("the box has one grey level: there is nothing to track")

        self.shape_ = (int(y2 - y1), int(x2 - x1))
        self.center_ = np.array([y1, x1]) + np.array(self.shape_) // 2
        rng = check_random_state(self.random_state)
        warps = [np.eye(2)] + [
            np.eye(2) + rng.uniform(-self.perturbation, self.perturbation, (2, 2))
            for _ in range(self.n_perturbations)]
        spectra = np.array([_spectrum(_sample(frame, self.center_, self.shape_, m))
                            for m in warps])
        self.numerator_ = (self._target() * spectra.conj()).mean(axis=0)
        self.denominator_ = (np.abs(spectra) ** 2).mean(axis=0)

        self.response_ = self._respond(spectra[0])
        peak = np.unravel_index(np.argmax(self.response_), self.shape_)
        self.psr_ = _peak_to_sidelobe(self.response_, peak)
        self.found_ = True
        self.box_ = self._box()
        return self

    def update(self, X):
        """Find the object in the next frame and return its box.

        When the frame counts as lost (see ``found_``), the box is the last one.
        """
        check_is_fitted(self, "numerator_")
        frame = _frame(X)
        window = _sample(frame, self.center_, self.shape_, np.eye(2))
        self.response_ = self._respond(_spectrum(window))
        peak = np.unravel_index(np.argmax(self.response_), self.shape_)
        self.psr_ = _peak_to_sidelobe(self.response_, peak)
        self.found_ = bool(np.ptp(self.response_) > 0
                           and not self.psr_ < self.psr_threshold)
        if self.found_:
            step = np.array(peak) - np.array(self.shape_) // 2
            self.center_ = np.clip(self.center_ + step, 0, np.array(frame.shape) - 1)
            spectrum = _spectrum(_sample(frame, self.center_, self.shape_, np.eye(2)))
            rate = self.learning_rate
            self.numerator_ = (rate * self._target() * spectrum.conj()
                               + (1 - rate) * self.numerator_)
            self.denominator_ = (rate * np.abs(spectrum) ** 2
                                 + (1 - rate) * self.denominator_)
        self.box_ = self._box()
        return self.box_.copy()

    def track(self, frames):
        """``update`` on each frame in turn; one box per row."""
        return np.array([self.update(frame) for frame in frames], int).reshape(-1, 4)


__all__ = ["MOSSETracker"]
