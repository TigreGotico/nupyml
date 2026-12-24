"""Recognise faces from a grid of LBP histograms (Ahonen, Hadid and Pietikainen, 2004)."""
import numbers

import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_array, column_or_1d
from .features import local_binary_pattern


def _uniform_table(n_points):
    """The label of each of the ``2 ** n_points`` codes.

    A code is uniform when its bits, read as a circle, change at most twice.
    Each uniform code has its own label; all other codes share the last one.
    """
    codes = np.arange(2 ** n_points)
    turned = (codes >> 1) | ((codes & 1) << (n_points - 1))
    changes = (((codes ^ turned)[:, None] >> np.arange(n_points)) & 1).sum(axis=1)
    uniform = changes <= 2
    table = np.full(codes.size, uniform.sum())
    table[uniform] = np.arange(uniform.sum())
    return table


class LBPFaceRecognizer(ClassifierMixin, BaseEstimator):
    """Name a face by the nearest gallery face in grids of LBP histograms.

    Ahonen, Hadid and Pietikainen, "Face Recognition with Local Binary
    Patterns", ECCV 2004, and "Face Description with Local Binary Patterns:
    Application to Face Recognition", IEEE TPAMI 28(12), 2006.

    Each pixel gets the label of its uniform local binary pattern. The label
    image is cut into a grid of regions, and the face is described by the label
    histogram of each region. A new face gets the name of the gallery face with
    the smallest weighted chi-square distance. Use it to tell apart a few known
    people from a few pictures each: nothing is trained, and ``partial_fit``
    adds a face to the gallery.

    The images must be grey, of one size, and cropped and aligned on the face.
    This class does not find, align or mask a face, and does not equalise it.

    Differences from the paper:

    * The paper uses windows of equal size. Here the grid covers the whole label
      image, so the sizes of two regions can differ by one pixel in each
      direction.
    * Pixels nearer than ``radius`` to the border have no label and are not
      counted.
    * The paper learns the region weights from a training set. Here the caller
      gives them in ``weights``.

    The class gives the nearest face for each image, also for a stranger. To
    refuse a stranger, set a limit on the values of :meth:`distances`.

    Parameters
    ----------
    n_points : int, default=8
        Points on the circle of the pattern, from 2 to 16.
    radius : int, default=2
        Radius of the circle in pixels.
    grid : tuple of two ints, default=(7, 7)
        Number of regions down and across.
    weights : array of shape ``grid``, default=None
        Weight of each region in the distance. None gives each region 1.

    Attributes
    ----------
    histograms_ : ndarray of shape (n_faces, grid[0], grid[1], n_labels)
        The pixel counts of the gallery faces. ``n_labels`` is
        ``n_points * (n_points - 1) + 3``, which is 59 for 8 points.
    labels_ : ndarray of shape (n_faces,)
        The name of each gallery face.
    classes_ : ndarray
        The different names.
    image_shape_ : tuple of two ints
        The size of the gallery images.
    """

    _estimator_tags = {"input": "images"}

    def __init__(self, n_points=8, radius=2, grid=(7, 7), weights=None):
        self.n_points = n_points
        self.radius = radius
        self.grid = grid
        self.weights = weights

    def _check_images(self, images):
        images = check_array(images, ensure_2d=False)
        if images.ndim != 3 or len(images) == 0:
            raise ValueError("Expected grey images of shape (n_images, height, "
                             f"width) with n_images >= 1, got shape {images.shape}")
        if not (isinstance(self.n_points, numbers.Integral)
                and 2 <= self.n_points <= 16):
            raise ValueError(f"n_points must be an int from 2 to 16, got {self.n_points!r}")
        if not (isinstance(self.radius, numbers.Integral) and self.radius >= 1):
            raise ValueError(f"radius must be a positive int, got {self.radius!r}")
        if np.shape(self.grid) != (2,) or not all(
                isinstance(n, numbers.Integral) and n >= 1 for n in self.grid):
            raise ValueError(f"grid must be two positive ints, got {self.grid!r}")
        if any(side - 2 * self.radius < n
               for side, n in zip(images.shape[1:], self.grid)):
            raise ValueError(f"Images of shape {images.shape[1:]} are too small for "
                             f"radius {self.radius} and grid {self.grid}")
        return images

    def _region_weights(self):
        if self.weights is None:
            return np.ones(self.grid)
        weights = np.asarray(self.weights, dtype=float)
        if weights.shape != tuple(self.grid) or not np.all(
                np.isfinite(weights) & (weights >= 0)) or not weights.any():
            raise ValueError(f"weights must have shape {tuple(self.grid)}, be "
                             "finite and not negative, and not all zero")
        return weights

    def _histograms(self, images):
        table = _uniform_table(self.n_points)
        n_labels = self.n_points * (self.n_points - 1) + 3
        rows, cols = self.grid
        r = self.radius
        height, width = images.shape[1] - 2 * r, images.shape[2] - 2 * r
        # region number of each labelled pixel
        row = np.repeat(np.arange(rows), np.diff(np.arange(rows + 1) * height // rows))
        col = np.repeat(np.arange(cols), np.diff(np.arange(cols + 1) * width // cols))
        first_bin = (row[:, None] * cols + col) * n_labels
        out = np.empty((len(images), rows, cols, n_labels))
        for k, image in enumerate(images):
            codes = local_binary_pattern(image, self.n_points, r)[r:-r, r:-r]
            bins = first_bin + table[codes.astype(int)]
            out[k] = np.bincount(bins.ravel(), minlength=rows * cols * n_labels
                                 ).reshape(rows, cols, n_labels)
        return out

    def _gallery(self, images, y):
        images = self._check_images(images)
        self._region_weights()
        y = column_or_1d(y)
        if len(y) != len(images):
            raise ValueError("Found input variables with inconsistent numbers of "
                             f"samples: [{len(images)}, {len(y)}]")
        if (y != y).any():          # NaN, also inside an object array
            raise ValueError("y holds NaN")
        return images, y

    def fit(self, images, y):
        """Store the histograms of ``images`` under the names ``y``."""
        images, y = self._gallery(images, y)
        self.classes_ = np.unique(y)          # first: it refuses names it cannot sort
        self.image_shape_ = images.shape[1:]
        self.histograms_ = self._histograms(images)
        self.labels_ = y.copy()
        return self

    def partial_fit(self, images, y):
        """Add faces to the gallery. The first call is the same as ``fit``."""
        if not hasattr(self, "histograms_"):
            return self.fit(images, y)
        images, y = self._gallery(images, y)
        self._check_size(images)
        labels = np.concatenate([self.labels_, y])
        if labels.dtype.kind == "U" and not self.labels_.dtype.kind == y.dtype.kind == "U":
            raise ValueError("The gallery cannot hold numbers and strings as names")
        self.classes_ = np.unique(labels)
        self.histograms_ = np.concatenate([self.histograms_, self._histograms(images)])
        self.labels_ = labels
        return self

    def _check_size(self, images):
        if images.shape[1:] != tuple(self.image_shape_):
            raise ValueError(f"Expected images of shape {tuple(self.image_shape_)}, "
                             f"got {images.shape[1:]}")

    def transform(self, images):
        """The region histograms of each image as one row, region after region."""
        check_is_fitted(self, "histograms_")
        images = self._check_images(images)
        self._check_size(images)
        return self._histograms(images).reshape(len(images), -1)

    def distances(self, images):
        """Weighted chi-square distance of each image to each gallery face.

        Returns an array of shape ``(n_images, n_faces)``. A bin that is empty
        in both histograms adds nothing.
        """
        queries = self.transform(images)
        gallery = self.histograms_.reshape(len(self.histograms_), -1)
        per_bin = np.repeat(self._region_weights().ravel(), self.histograms_.shape[-1])
        out = np.empty((len(queries), len(gallery)))
        for k, query in enumerate(queries):
            total = query + gallery
            out[k] = ((query - gallery) ** 2 / np.where(total > 0, total, 1)) @ per_bin
        return out

    def predict(self, images):
        """The name of the nearest gallery face. A tie takes the face added first."""
        nearest = self.distances(images).argmin(axis=1)
        return self.labels_[nearest]


__all__ = ["LBPFaceRecognizer"]
