"""Find one kind of object with HOG and a linear SVM (Dalal & Triggs, 2005)."""
import numpy as np
from scipy import ndimage

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..svm import LinearSVC
from ..utils import check_two_classes
from .features import _hog
from .vision import non_max_suppression


class HOGDetector(BaseEstimator, ClassifierMixin):
    """Sliding-window detector: HOG and a linear SVM (Dalal & Triggs, 2005).

    N. Dalal and B. Triggs, "Histograms of oriented gradients for human
    detection", CVPR 2005. ``fit`` learns one linear SVM on the HOG vectors of
    object and background windows, and ``detect`` scores each window of an image
    at several sizes. Use it to find one kind of rigid, upright object from a
    few hundred pictures.

    The window size is the size of the training images. The larger of the two
    labels is the object. With ``negative_images``, pictures that hold no object,
    ``fit`` scans them once, adds each window that scores above zero to the
    background examples and trains again (the "hard examples" of the paper).

    Differences from the paper: the descriptor is
    ``histogram_of_oriented_gradients``, which has no vote interpolation, no
    Gaussian window and uses L2 block normalisation, not L2-Hys. A colour image
    becomes grey. All hard examples are kept. Overlapping detections are removed
    by greedy non-maximum suppression. The SVM penalises its intercept, as
    ``LinearSVC`` does; SVMLight, the solver of the paper, does not. The defaults
    of ``stride`` and ``scale`` are not from the paper.

    Parameters
    ----------
    orientations, pixels_per_cell, cells_per_block :
        As in ``histogram_of_oriented_gradients``.
    C : the penalty of the linear SVM. 0.01 is the value of the paper.
    stride : pixels between two windows, at each size of the image.
    scale : ratio of one image size to the next smaller one, above 1.
    iou_threshold : two detections that overlap more than this become one.
    """

    _estimator_tags = {"input": "images", "binary_only": True}

    def __init__(self, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), C=0.01, stride=8, scale=1.2,
                 iou_threshold=0.3):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.C = C
        self.stride = stride
        self.scale = scale
        self.iou_threshold = iou_threshold

    def fit(self, X, y, negative_images=None):
        """Learn from windows ``X``, ``(n, height, width)``, and their labels."""
        self._check_params()
        X = _check_stack(X)
        y = np.asarray(y)
        if y.shape != (len(X),):
            raise ValueError(f"y must hold one label for each of the {len(X)} "
                             f"images, got shape {y.shape}")
        classes = np.unique(y)
        if classes.dtype.kind == "f" and np.isnan(classes).any():
            raise ValueError("y holds NaN")
        check_two_classes(self, classes)
        if len(classes) > 2:
            raise ValueError(f"HOGDetector takes two classes, got {len(classes)}")
        window = X.shape[1:]
        for size, cell, block in zip(window, self.pixels_per_cell,
                                     self.cells_per_block):
            if size < max(2, cell * block):
                raise ValueError(f"the images of shape {window} are smaller "
                                 "than one block of cells")
        features = self._describe(X)
        target = (y == classes[1]).astype(int)
        svm = LinearSVC(C=self.C).fit(features, target)
        coef, intercept = svm.coef_[0], float(svm.intercept_[0])
        hard = features[:0]
        if negative_images is not None:
            found = [hard]
            for image in negative_images:
                for vectors, scores, _ in self._scan(_check_image(image), window,
                                                     coef, intercept):
                    found.append(vectors[scores > 0])
            hard = np.concatenate(found)
        if len(hard):
            svm = LinearSVC(C=self.C).fit(
                np.concatenate([features, hard]),
                np.concatenate([target, np.zeros(len(hard), int)]))
            coef, intercept = svm.coef_[0], float(svm.intercept_[0])
        self.classes_, self.window_ = classes, window
        self.coef_, self.intercept_ = coef, intercept
        self.n_hard_negatives_ = len(hard)
        return self

    def _describe(self, windows):
        return _hog(windows, self.orientations, self.pixels_per_cell,
                    self.cells_per_block)

    def _check_params(self):
        counts = {"orientations": [self.orientations],
                  "pixels_per_cell": self.pixels_per_cell,
                  "cells_per_block": self.cells_per_block, "stride": [self.stride]}
        for name, values in counts.items():
            if not all(isinstance(v, (int, np.integer)) and v >= 1 for v in values):
                raise ValueError(f"{name} must hold whole numbers of at least 1, "
                                 f"got {getattr(self, name)}")
        if not self.scale > 1:
            raise ValueError(f"scale must be above 1, got {self.scale}")

    def _scan(self, image, window, coef, intercept):
        """Yield the HOG vectors, scores and boxes of one row of windows at a
        time, for each size of ``image``."""
        self._check_params()
        height, width = window
        full = np.array(image.shape)
        factor, last = 1.0, None
        while True:
            size = np.round(full / factor).astype(int)
            factor *= self.scale
            if size[0] < height or size[1] < width:
                return
            if np.array_equal(size, last):
                continue        # a scale near 1 gives the same size again
            last = size
            level = image
            if (size < full).any():
                # blur first, or the small image aliases
                level = ndimage.gaussian_filter(image, (full / size - 1) / 2)
                level = ndimage.zoom(level, size / full, order=1,
                                     mode="nearest", grid_mode=True)
            ratio_y, ratio_x = full / size
            left = np.arange(0, size[1] - width + 1, self.stride)
            for top in range(0, size[0] - height + 1, self.stride):
                windows = np.stack([level[top:top + height, x:x + width]
                                    for x in left])
                features = self._describe(windows)
                boxes = np.column_stack([
                    left * ratio_x, np.full(len(left), top * ratio_y),
                    (left + width) * ratio_x,
                    np.full(len(left), (top + height) * ratio_y)])
                yield features, features @ coef + intercept, boxes

    def decision_function(self, X):
        """The SVM score of each window of ``X``; above zero means object."""
        check_is_fitted(self, "coef_")
        X = _check_stack(X)
        if X.shape[1:] != self.window_:
            raise ValueError(f"the images must have shape {self.window_}, "
                             f"got {X.shape[1:]}")
        return self._describe(X) @ self.coef_ + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]

    def detect(self, image, threshold=0.0):
        """Find the objects in ``image``.

        Returns ``(boxes, scores)``, best first. A box is ``(x1, y1, x2, y2)``
        in pixels of ``image``; ``x2`` and ``y2`` are outside the box. Only
        windows with a score above ``threshold`` count. The image is not
        enlarged, so an object smaller than the window is not found.
        """
        check_is_fitted(self, "coef_")
        boxes, scores = [np.empty((0, 4))], [np.empty(0)]
        for _, level_scores, level_boxes in self._scan(
                _check_image(image), self.window_, self.coef_, self.intercept_):
            above = level_scores > threshold
            boxes.append(level_boxes[above])
            scores.append(level_scores[above])
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        keep = np.array(non_max_suppression(boxes, scores, self.iou_threshold),
                        dtype=int)
        return boxes[keep], scores[keep]


def _check_stack(X):
    """A finite ``(n, height, width)`` float array; a last colour axis is
    averaged away."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 4:
        X = X.mean(axis=3)
    if X.ndim != 3 or len(X) == 0:
        raise ValueError("expected a non-empty stack of images of shape "
                         f"(n, height, width), got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("the images hold NaN or infinity")
    return X


def _check_image(image):
    image = np.asarray(image, dtype=float)
    if image.ndim not in (2, 3):
        raise ValueError(f"expected one image, got shape {image.shape}")
    return _check_stack(image[None])[0]


__all__ = ["HOGDetector"]
