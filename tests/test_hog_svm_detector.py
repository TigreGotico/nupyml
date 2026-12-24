"""HOGDetector: HOG and a linear SVM over a sliding window (Dalal & Triggs 2005).

The references are a descriptor and a window scan written here as plain loops,
and the hinge-loss ``LinearSVC`` of scikit-learn.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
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


def loop_resize(image, size):
    """Linear interpolation between the centres of the pixels; an edge pixel
    repeats."""
    rows, cols = image.shape
    out = np.empty(size)
    for i in range(size[0]):
        y = min(max((i + 0.5) * rows / size[0] - 0.5, 0), rows - 1)
        r = min(int(y), rows - 2)
        for j in range(size[1]):
            x = min(max((j + 0.5) * cols / size[1] - 0.5, 0), cols - 1)
            c = min(int(x), cols - 2)
            top = (c + 1 - x) * image[r, c] + (x - c) * image[r, c + 1]
            bottom = (c + 1 - x) * image[r + 1, c] + (x - c) * image[r + 1, c + 1]
            out[i, j] = (r + 1 - y) * top + (y - r) * bottom
    return out


def loop_pyramid_scan(model, image, stride, scale):
    """Every window of each size of the image: its box, score and descriptor.
    Each size is scanned once."""
    height, width = model.window_
    full = np.array(image.shape)
    sizes, factor = [], 1.0
    while True:
        size = tuple(int(v) for v in np.round(full / factor))
        if size[0] < height or size[1] < width:
            break
        if size not in sizes:
            sizes.append(size)
        factor *= scale
    boxes, scores, vectors = [], [], []
    for size in sizes:
        level = image
        if size != image.shape:
            level = loop_resize(gaussian_filter(image, (full / size - 1) / 2), size)
        ratio_y, ratio_x = full / size
        for top in range(0, size[0] - height + 1, stride):
            for left in range(0, size[1] - width + 1, stride):
                vectors.append(loop_hog(level[top:top + height, left:left + width]))
                scores.append(vectors[-1] @ model.coef_ + model.intercept_)
                boxes.append((left * ratio_x, top * ratio_y,
                              (left + width) * ratio_x, (top + height) * ratio_y))
    return np.array(boxes), np.array(scores), vectors, sizes


def slanted(rng, height, width, thick=2):
    """A bright slanted bar on noise, in a window that is not square."""
    y, x = np.mgrid[:height, :width]
    bar = np.abs((x - width / 2) - 0.5 * (y - height / 2)) < thick
    return bar + rng.normal(0, 0.1, (height, width))


def slanted_data(n=40, height=12, width=20):
    rng = np.random.RandomState(0)
    y = np.arange(n) % 2
    X = np.stack([slanted(rng, height, width) if label
                  else rng.normal(0, 0.1, (height, width)) for label in y])
    return X, y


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


@pytest.mark.parametrize("stride,scale", [(3, 1.3), (2, 2.0)])
def test_detect_equals_a_loop_over_each_size_for_a_window_that_is_not_square(
        stride, scale):
    X, y = slanted_data()
    model = HOGDetector(C=1.0, pixels_per_cell=(4, 4), stride=stride,
                        scale=scale).fit(X, y)
    assert model.window_ == (12, 20)
    rng = np.random.RandomState(5)
    image = rng.normal(0, 0.1, (50, 77))
    image[5:17, 40:60] = slanted(rng, 12, 20)
    image[24:48, 2:42] = slanted(rng, 24, 40, thick=4)
    boxes, scores, _, sizes = loop_pyramid_scan(model, image, stride, scale)
    assert len(sizes) > 1
    kept = []
    for i in np.argsort(-scores):
        if scores[i] > -0.3 and all(iou(boxes[i], boxes[j]) <= 0.3 for j in kept):
            kept.append(i)
    got_boxes, got_scores = model.detect(image, threshold=-0.3)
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


def test_hard_negatives_come_from_each_size_of_the_image_once():
    X, y = data()
    params = dict(C=1.0, scale=1.05, pixels_per_cell=(4, 4), stride=1)
    first = HOGDetector(**params).fit(X, y)
    rng = np.random.RandomState(3)
    negative = rng.normal(0, 0.1, (18, 18))
    negative[1:17, 1:17] = blob(rng)
    _, scores, vectors, sizes = loop_pyramid_scan(first, negative, 1, 1.05)
    # 18 / 1.05 ** 2 and 18 / 1.05 ** 3 both round to 16
    assert sizes == [(18, 18), (17, 17), (16, 16)]
    assert scores[-1] > 0               # the one window of the size (16, 16)
    hard = [vector for vector, score in zip(vectors, scores) if score > 0]
    model = HOGDetector(**params).fit(X, y, negative_images=[negative])
    assert model.n_hard_negatives_ == len(hard)
    features = np.array([loop_hog(image) for image in X] + hard)
    target = np.concatenate([y, np.zeros(len(hard))])
    reference = SklearnLinearSVC(loss="hinge", C=1.0, tol=1e-10,
                                 max_iter=1_000_000).fit(features, target)
    # LinearSVC stops at a relative duality gap of 1e-6
    np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-3)
    np.testing.assert_allclose(model.intercept_, reference.intercept_[0],
                               atol=1e-3)
    boxes, _ = model.set_params(iou_threshold=1.0).detect(negative, threshold=-9)
    assert len(boxes) == len(scores) == 9 + 4 + 1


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


def test_a_colour_image_counts_as_the_mean_of_its_channels():
    X, y = data()
    rng = np.random.RandomState(2)
    colour = X[..., None] * [0.5, 1.0, 1.5] + rng.normal(0, 0.05, X.shape + (3,))
    model = HOGDetector(**SMALL).fit(colour, y)
    grey = HOGDetector(**SMALL).fit(colour.mean(axis=3), y)
    np.testing.assert_allclose(model.coef_, grey.coef_, atol=1e-10)
    np.testing.assert_allclose(model.decision_function(colour),
                               grey.decision_function(colour.mean(axis=3)),
                               atol=1e-10)
    image = scene([(8, 8, SIZE)])
    image = image[..., None] * [0.5, 1.0, 1.5] + rng.normal(0, 0.05, image.shape + (3,))
    found = model.detect(image, threshold=-1.0)
    assert len(found[0])
    for a, b in zip(found, grey.detect(image.mean(axis=2), threshold=-1.0)):
        np.testing.assert_allclose(a, b, atol=1e-10)


def test_predict_gives_the_object_for_a_score_above_zero():
    X, y = data()
    model = HOGDetector(C=1.0, **SMALL).fit(X, np.array(["back", "disc"])[y])
    rng = np.random.RandomState(4)
    row, col = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
    disc = np.hypot(col, row) < SIZE * 0.3
    faint = np.stack([level * disc + rng.normal(0, 0.1, (SIZE, SIZE))
                      for level in np.linspace(0, 1, 80)])
    scores = np.array([loop_hog(image) @ model.coef_ + model.intercept_
                       for image in faint])
    assert ((scores > 0) & (scores < 0.2)).any() and (scores < 0).any()
    assert list(model.predict(faint)) == list(np.where(scores > 0, "disc", "back"))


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


def test_bad_parameters_and_labels_raise_at_fit():
    X, y = data()
    for name, value in [("stride", 0), ("stride", 2.5), ("scale", 1.0),
                        ("orientations", 0), ("pixels_per_cell", (0, 4)),
                        ("cells_per_block", (0, 0))]:
        with pytest.raises(ValueError, match=name):
            HOGDetector(**{**SMALL, name: value}).fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        HOGDetector(**SMALL).fit(X, np.where(y == 1, np.nan, 0.0))
    wide = HOGDetector(pixels_per_cell=(4, 8))      # a block is 8 by 16 pixels
    assert wide.fit(X[:, :8], y).window_ == (8, 16)
    with pytest.raises(ValueError, match="smaller"):
        wide.fit(X[:, :, :8], y)


def test_a_fit_that_fails_in_the_scan_leaves_the_model_as_it_was():
    X, y = data()
    bad = [np.full((SIZE, SIZE), np.nan)]
    model = HOGDetector(**SMALL)
    with pytest.raises(ValueError, match="NaN"):
        model.fit(X, y, negative_images=bad)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(X)
    model.fit(X, y)
    before = model.decision_function(X)
    wide, labels = slanted_data()
    with pytest.raises(ValueError, match="NaN"):
        model.fit(wide, np.array(["u", "v"])[labels], negative_images=bad)
    assert model.window_ == (SIZE, SIZE) and list(model.classes_) == [0, 1]
    np.testing.assert_array_equal(model.decision_function(X), before)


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
