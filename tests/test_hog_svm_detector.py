"""HOGDetector: HOG and a linear SVM over a sliding window (Dalal & Triggs 2005).

The references are a descriptor and a window scan written here as plain loops,
and the hinge-loss ``LinearSVC`` of scikit-learn.
"""
import numpy as np
import pytest
from sklearn.svm import LinearSVC as SklearnLinearSVC

import nupyml
from nupyml.image import HOGDetector, histogram_of_oriented_gradients
from nupyml.utils.estimator_checks import check_estimator

SIZE = 16
SMALL = {"pixels_per_cell": (4, 4), "cells_per_block": (2, 2), "stride": 4}


def loop_hog(image, orientations=9, cell=(4, 4), block=(2, 2)):
    """The descriptor, one pixel at a time."""
    height, width = image.shape

    def slope(line, i):
        low, high = max(i - 1, 0), min(i + 1, len(line) - 1)
        return (line[high] - line[low]) / (high - low)

    rows, cols = height // cell[0], width // cell[1]
    hist = np.zeros((rows, cols, orientations))
    for r in range(rows * cell[0]):
        for c in range(cols * cell[1]):
            gy, gx = slope(image[:, c], r), slope(image[r], c)
            angle = np.degrees(np.arctan2(gy, gx)) % 180
            k = min(int(angle // (180 / orientations)), orientations - 1)
            hist[r // cell[0], c // cell[1], k] += np.hypot(gx, gy)
    if rows < block[0] or cols < block[1]:
        return hist.ravel()
    out = []
    for i in range(rows - block[0] + 1):
        for j in range(cols - block[1] + 1):
            v = hist[i:i + block[0], j:j + block[1]].ravel()
            out.extend(v / np.sqrt(np.dot(v, v) + 1e-10))
    return np.array(out)


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
    return w * h / union


def loop_scan(model, image, stride):
    """Every window of the image at its own size, scored one by one."""
    height, width = model.window_
    boxes, scores = [], []
    for top in range(0, image.shape[0] - height + 1, stride):
        for left in range(0, image.shape[1] - width + 1, stride):
            window = image[top:top + height, left:left + width]
            boxes.append((left, top, left + width, top + height))
            scores.append(loop_hog(window) @ model.coef_ + model.intercept_)
    return np.array(boxes, float), np.array(scores)


def blob(rng, size=SIZE):
    """A bright disc on noise."""
    y, x = np.mgrid[:size, :size] - (size - 1) / 2
    disc = np.hypot(x, y) < size * 0.3
    return disc + rng.normal(0, 0.1, (size, size))


def data(n=30, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % 2
    X = np.stack([blob(rng) if label else rng.normal(0, 0.1, (SIZE, SIZE))
                  for label in y])
    return X, y


def scene(places, shape=(48, 64), seed=1):
    rng = np.random.RandomState(seed)
    image = rng.normal(0, 0.1, shape)
    for top, left, size in places:
        image[top:top + size, left:left + size] = blob(rng, size)
    return image


@pytest.mark.parametrize("shape,orientations,cell,block", [
    ((16, 16), 9, (4, 4), (2, 2)),
    ((19, 30), 6, (4, 5), (2, 3)),      # pixels left over, blocks not square
    ((12, 12), 9, (8, 8), (2, 2)),      # fewer cells than one block
])
def test_descriptor_equals_a_pixel_loop(shape, orientations, cell, block):
    image = np.random.RandomState(0).rand(*shape)
    got = histogram_of_oriented_gradients(image, orientations, cell, block)
    np.testing.assert_allclose(
        got, loop_hog(image, orientations, cell, block), atol=1e-12)


def test_the_svm_equals_scikit_learn_on_the_loop_descriptors():
    X, y = data()
    model = HOGDetector(C=0.5, **SMALL).fit(X, y)
    features = np.array([loop_hog(image) for image in X])
    reference = SklearnLinearSVC(loss="hinge", C=0.5, tol=1e-10,
                                 max_iter=1_000_000).fit(features, y)
    np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-4)
    np.testing.assert_allclose(model.intercept_, reference.intercept_[0],
                               atol=1e-4)
    test, _ = data(10, seed=5)
    expected = [loop_hog(im) @ model.coef_ + model.intercept_ for im in test]
    np.testing.assert_allclose(model.decision_function(test), expected,
                               atol=1e-10)


@pytest.mark.parametrize("stride", [1, 4, 7])
def test_detect_equals_a_plain_loop_over_all_windows(stride):
    X, y = data()
    model = HOGDetector(C=1.0, **SMALL).fit(X, y)
    model.set_params(stride=stride, scale=1e9, iou_threshold=0.2)
    image = scene([(4, 8, SIZE), (24, 40, SIZE)])
    boxes, scores = loop_scan(model, image, stride)
    kept = []
    for i in np.argsort(-scores):
        if scores[i] > -0.2 and all(iou(boxes[i], boxes[j]) <= 0.2 for j in kept):
            kept.append(i)
    got_boxes, got_scores = model.detect(image, threshold=-0.2)
    np.testing.assert_allclose(got_boxes, boxes[kept])
    np.testing.assert_allclose(got_scores, scores[kept], atol=1e-10)
    assert kept


def test_detect_finds_planted_objects_at_two_sizes():
    X, y = data(60)
    model = HOGDetector(C=1.0, scale=2.0, iou_threshold=0.2, **SMALL).fit(X, y)
    image = scene([(8, 8, SIZE), (24, 72, 2 * SIZE)], shape=(64, 112))
    boxes, scores = model.detect(image)
    assert np.all(np.diff(scores) <= 0)
    for truth in [(8, 8, 24, 24), (72, 24, 104, 56)]:
        assert max(iou(truth, box) for box in boxes) > 0.7


def test_window_boxes_and_sizes_of_the_image_pyramid():
    """A constant score of 1 keeps every window of every size."""
    X, y = data()
    model = HOGDetector(scale=2.0, iou_threshold=1.0, **SMALL).fit(X, y)
    model.coef_, model.intercept_ = np.zeros_like(model.coef_), 1.0
    boxes, _ = model.detect(np.zeros((40, 33)))
    # size (40, 33): tops 0..24, lefts 0..16; half size (20, 16): top 0 and 4,
    # left 0; then (10, 8) is smaller than the window
    expected = {(x, y_, x + 16, y_ + 16) for y_ in range(0, 25, 4)
                for x in range(0, 17, 4)}
    expected |= {(0, 0, 33 / 16 * 16, 32), (0, 8, 33, 40)}
    assert len(boxes) == len(expected)
    np.testing.assert_allclose(sorted(map(tuple, boxes)), sorted(expected))


def test_hard_negatives_are_the_false_positives_of_the_first_model():
    X, y = data()
    params = dict(C=1.0, scale=1e9, **SMALL)
    first = HOGDetector(**params).fit(X, y)
    rng = np.random.RandomState(3)
    negatives = [rng.normal(0, 0.1, (32, 40)), rng.rand(28, 28)]
    negatives[0][4:20, 8:24] = blob(rng)    # a distractor: scores above zero
    hard = []
    for image in negatives:
        boxes, scores = loop_scan(first, image, 4)
        for (left, top, right, bottom), score in zip(boxes.astype(int), scores):
            if score > 0:
                hard.append(loop_hog(image[top:bottom, left:right]))
    assert hard
    model = HOGDetector(**params).fit(X, y, negative_images=negatives)
    assert model.n_hard_negatives_ == len(hard)
    features = np.array([loop_hog(image) for image in X] + hard)
    target = np.concatenate([y, np.zeros(len(hard))])
    reference = SklearnLinearSVC(loss="hinge", C=1.0, tol=1e-10,
                                 max_iter=1_000_000).fit(features, target)
    np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-4)
    np.testing.assert_allclose(model.intercept_, reference.intercept_[0],
                               atol=1e-4)


def test_negative_images_with_no_false_positive_change_nothing():
    X, y = data()
    plain = HOGDetector(**SMALL).fit(X, y)
    flat = HOGDetector(**SMALL).fit(X, y, negative_images=[])
    assert flat.n_hard_negatives_ == 0
    np.testing.assert_array_equal(flat.coef_, plain.coef_)


def test_labels_colour_and_determinism():
    X, y = data()
    names = np.array(["back", "disc"])[y]
    model = HOGDetector(**SMALL).fit(X, names)
    assert list(model.predict(X)) == list(names)
    colour = np.repeat(X[..., None], 3, axis=3)
    again = HOGDetector(**SMALL).fit(colour, names)
    np.testing.assert_allclose(again.coef_, model.coef_, atol=1e-10)
    image = scene([(8, 8, SIZE)])
    np.testing.assert_allclose(model.detect(np.dstack([image] * 3))[0],
                               model.detect(image)[0])


def test_constant_and_small_images():
    X, y = data()
    model = HOGDetector(**SMALL).fit(X, y)
    np.testing.assert_allclose(
        model.decision_function(np.ones((2, SIZE, SIZE))), model.intercept_)
    boxes, scores = model.detect(np.zeros((8, 100)))
    assert boxes.shape == (0, 4) and scores.shape == (0,)


def test_bad_input_raises_a_value_error():
    X, y = data()
    fit = HOGDetector(**SMALL).fit
    bad = X.copy()
    bad[0, 0, 0] = np.nan
    for images, labels in [(bad, y), (X[0], y), (X[:0], y[:0]), (X, y[:-1]),
                           (X[:1], y[:1]), (X, np.arange(len(X)) % 3),
                           (X[:, :7], y)]:
        with pytest.raises(ValueError):
            fit(images, labels)
    model = fit(X, y)
    with pytest.raises(ValueError, match="shape"):
        model.predict(np.zeros((1, 16, 17)))
    for image in [np.zeros(30), np.full((20, 20), np.inf)]:
        with pytest.raises(ValueError):
            model.detect(image)
    with pytest.raises(ValueError, match="scale"):
        model.set_params(scale=1.0).detect(X[0])
    with pytest.raises(ValueError, match="stride"):
        model.set_params(scale=1.2, stride=0).detect(X[0])
    with pytest.raises(RuntimeError):
        HOGDetector().detect(X[0])


def test_save_and_load(tmp_path):
    X, y = data()
    model = HOGDetector(**SMALL).fit(X, y)
    path = tmp_path / "model.npz"
    nupyml.save(model, path)
    loaded = nupyml.load(path)
    image = scene([(8, 8, SIZE)])
    for a, b in zip(loaded.detect(image), model.detect(image)):
        np.testing.assert_array_equal(a, b)


def test_check_estimator():
    assert check_estimator(HOGDetector())
