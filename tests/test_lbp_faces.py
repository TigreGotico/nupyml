"""LBPFaceRecognizer against a plain loop, scikit-image and scikit-learn."""
import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from sklearn.metrics.pairwise import additive_chi2_kernel

import nupyml
from nupyml.base import clone
from nupyml.image import LBPFaceRecognizer
from nupyml.utils.estimator_checks import check_estimator


def _noise(n=3, height=25, width=32, seed=3):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, (n, height, width)).astype(float)


def _loop_descriptor(image, n_points, radius, grid):
    """The descriptor pixel by pixel. A uniform code is one whose circular bit
    string changes at most twice; scipy interpolates the circle."""
    def changes(code):
        bits = format(code, f"0{n_points}b")
        return sum(bits[i] != bits[i - 1] for i in range(n_points))

    uniform = [c for c in range(2 ** n_points) if changes(c) <= 2]
    height, width = image.shape[0] - 2 * radius, image.shape[1] - 2 * radius
    out = np.zeros(grid + (len(uniform) + 1,))
    for i in range(height):
        for j in range(width):
            y, x = i + radius, j + radius
            code = 0
            for k in range(n_points):
                angle = 2 * np.pi * k / n_points
                point = [[round(y - radius * np.sin(angle), 9)],
                         [round(x + radius * np.cos(angle), 9)]]
                value = map_coordinates(image, point, order=1)[0]
                code += int(value >= image[y, x] - 1e-9) << k
            label = uniform.index(code) if code in uniform else len(uniform)
            row = max(r for r in range(grid[0]) if r * height // grid[0] <= i)
            col = max(c for c in range(grid[1]) if c * width // grid[1] <= j)
            out[row, col, label] += 1
    return out


@pytest.mark.parametrize("n_points, radius, grid", [(8, 2, (3, 4)), (8, 1, (7, 7)),
                                                    (4, 3, (2, 5))])
def test_histograms_equal_a_loop_over_the_pixels(n_points, radius, grid):
    images = _noise(2)
    model = LBPFaceRecognizer(n_points, radius, grid).fit(images, [0, 1])
    want = np.array([_loop_descriptor(im, n_points, radius, grid) for im in images])
    np.testing.assert_array_equal(model.histograms_, want)
    np.testing.assert_array_equal(model.transform(images), want.reshape(2, -1))


@pytest.mark.parametrize("n_points, n_labels", [(8, 59), (16, 243)])
def test_label_counts_of_the_paper(n_points, n_labels):
    model = LBPFaceRecognizer(n_points=n_points).fit(_noise(1), ["a"])
    assert model.histograms_.shape == (1, 7, 7, n_labels)
    assert model.histograms_.sum() == (25 - 4) * (32 - 4)


def test_distances_equal_scikit_image():
    # scikit-image 0.26.0: local_binary_pattern(im, 8, 2, method="nri_uniform"),
    # border of 2 cut off, 3 by 4 regions, chi-square of the counts. Its labels
    # have another order, which does not change the distance.
    images = _noise(3)
    model = LBPFaceRecognizer(grid=(3, 4)).fit(images, [0, 1, 2])
    d = model.distances(images)
    np.testing.assert_allclose([d[0, 1], d[0, 2], d[1, 2]],
                               [196.83625355510696, 171.88507508907736,
                                167.39484601641797], rtol=1e-12)
    np.testing.assert_array_equal(np.diag(d), 0)


def test_weighted_distance_is_the_sum_over_regions():
    gallery, queries = _noise(4), _noise(2, seed=8)
    weights = np.array([[0.0, 1.0, 4.0], [2.0, 1.0, 0.0]])
    model = LBPFaceRecognizer(grid=(2, 3), weights=weights).fit(gallery, range(4))
    q = model.transform(queries).reshape(2, 6, 59)
    g = model.histograms_.reshape(4, 6, 59)
    want = sum(w * -additive_chi2_kernel(q[:, j], g[:, j])
               for j, w in enumerate(weights.ravel()))
    np.testing.assert_allclose(model.distances(queries), want, rtol=1e-12)


def test_weights_decide_which_region_counts():
    a, b = _noise(2, 20, 20)
    query = np.concatenate([a[:10], b[10:]])
    top = LBPFaceRecognizer(radius=1, grid=(2, 1), weights=[[1], [0]])
    bottom = LBPFaceRecognizer(radius=1, grid=(2, 1), weights=[[0], [1]])
    assert top.fit([a, b], ["a", "b"]).predict([query])[0] == "a"
    assert bottom.fit([a, b], ["a", "b"]).predict([query])[0] == "b"


def _faces(seed, noise):
    """Three people: a fixed pattern each, shown with noise."""
    people = np.random.RandomState(0).randint(30, 200, (3, 30, 30))
    rng = np.random.RandomState(seed)
    y = np.repeat(np.arange(3), 4)
    return people[y] + rng.randint(-noise, noise + 1, (12, 30, 30)), np.array(
        ["ana", "bo", "cy"])[y]


def test_names_new_pictures_and_ignores_gain_and_offset():
    X, y = _faces(1, 8)
    Xt, yt = _faces(2, 8)
    model = LBPFaceRecognizer(radius=1, grid=(4, 4)).fit(X, y)
    assert model.score(Xt, yt) == 1.0
    np.testing.assert_array_equal(model.distances(2 * Xt + 40), model.distances(Xt))


def test_partial_fit_adds_a_face_without_a_new_fit():
    X, y = _faces(1, 8)
    model = LBPFaceRecognizer(grid=(4, 4)).partial_fit(X[:8], y[:8])
    assert list(model.classes_) == ["ana", "bo"]
    model.partial_fit(X[8:], y[8:])
    full = LBPFaceRecognizer(grid=(4, 4)).fit(X, y)
    np.testing.assert_array_equal(model.histograms_, full.histograms_)
    np.testing.assert_array_equal(model.labels_, y)
    assert list(model.classes_) == ["ana", "bo", "cy"]


def test_a_tie_takes_the_face_added_first_and_one_face_is_enough():
    image = _noise(1)
    model = LBPFaceRecognizer().fit(np.concatenate([image, image]), ["z", "a"])
    assert model.predict(image)[0] == "z"
    assert LBPFaceRecognizer().fit(image, ["x"]).predict(_noise(2, seed=5)).tolist() == ["x", "x"]


def test_constant_image_has_one_label_in_each_region():
    model = LBPFaceRecognizer(grid=(2, 2)).fit(np.full((1, 14, 14), 7.0), [0])
    assert (model.histograms_ > 0).sum() == 4
    assert model.histograms_.max() == 25


@pytest.mark.parametrize("images, match", [
    (np.zeros((20, 20)), "shape"),
    (np.zeros((0, 20, 20)), "shape"),
    (np.zeros((2, 20, 20, 3)), "shape"),
    (np.full((2, 20, 20), np.nan), "NaN"),
    (np.zeros((2, 10, 20)), "too small"),
])
def test_bad_images(images, match):
    with pytest.raises(ValueError, match=match):
        LBPFaceRecognizer().fit(images, [0, 1])


@pytest.mark.parametrize("params", [
    {"n_points": 1}, {"n_points": 17}, {"radius": 0}, {"radius": 1.5},
    {"grid": (0, 3)}, {"grid": (3,)}, {"grid": 7},
])
def test_bad_parameters(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        LBPFaceRecognizer(**params).fit(_noise(2), [0, 1])


@pytest.mark.parametrize("weights", [np.ones((3, 3)), -np.ones((7, 7)),
                                     np.zeros((7, 7)), np.full((7, 7), np.nan)])
def test_bad_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        LBPFaceRecognizer(weights=weights).fit(_noise(2), [0, 1])
    model = LBPFaceRecognizer().fit(_noise(2), [0, 1]).set_params(weights=weights)
    with pytest.raises(ValueError, match="weights"):
        model.predict(_noise(2))


def test_wrong_number_of_names_and_another_image_size():
    with pytest.raises(ValueError, match="inconsistent"):
        LBPFaceRecognizer().fit(_noise(2), [0])
    model = LBPFaceRecognizer().fit(_noise(2), [0, 1])
    with pytest.raises(ValueError, match="Expected images of shape"):
        model.predict(_noise(1, 26, 32))
    with pytest.raises(ValueError, match="Expected images of shape"):
        model.partial_fit(_noise(1, 26, 32), [2])


def test_a_refused_face_leaves_the_gallery_as_it_was():
    X = _noise(4)
    unsorted = np.array([None, "a"], dtype=object)
    model = LBPFaceRecognizer()
    with pytest.raises(ValueError, match="missing value: None"):
        model.fit(X[:2], unsorted)
    assert not hasattr(model, "histograms_")
    model.fit(X[:2], np.array(["a", "b"], dtype=object))
    with pytest.raises(ValueError, match="missing value: None"):
        model.partial_fit(X[2:], unsorted)
    assert len(model.histograms_) == len(model.labels_) == 2


def test_names_that_would_change_are_refused():
    X = _noise(4)
    for names in ([0, np.nan, 1, 2], np.array([0, np.nan, 1, 2], dtype=object),
                  np.array(["ana", np.nan, "bo", "cy"], dtype=object)):
        with pytest.raises(ValueError, match="NaN"):
            LBPFaceRecognizer().fit(X, names)
        model = LBPFaceRecognizer().fit(X[:2], np.array(["ana", "bo"], dtype=object))
        with pytest.raises(ValueError, match="NaN"):
            model.partial_fit(X, names)
    for first, second in (([1, 2], ["ana", "bo"]), (["ana", "bo"], [1, 2]),
                          ([1, 2], [b"ana", b"bo"]), (["ana", "bo"], [b"c", b"d"])):
        model = LBPFaceRecognizer().fit(X[:2], first)
        with pytest.raises(ValueError, match="mixes"):
            model.partial_fit(X[2:], second)
        assert model.predict(X[:2]).tolist() == first


def test_the_gallery_keeps_its_own_copy_of_the_names():
    y = np.array(["ana", "bo"])
    model = LBPFaceRecognizer().fit(_noise(2), y)
    y[:] = "x"
    assert model.predict(_noise(2)).tolist() == ["ana", "bo"]


def test_the_smallest_image_has_one_label_in_each_region():
    model = LBPFaceRecognizer().fit(_noise(1, 11, 11), [0])
    np.testing.assert_array_equal(model.histograms_.sum(axis=-1), 1)


def test_contract_clone_and_save(tmp_path):
    check_estimator(LBPFaceRecognizer())
    X, y = _faces(1, 8)
    model = LBPFaceRecognizer(grid=(3, 3), weights=np.arange(9.0).reshape(3, 3)).fit(X, y)
    assert clone(model).grid == (3, 3)
    nupyml.save(model, tmp_path / "faces.nupyml")
    back = nupyml.load(tmp_path / "faces.nupyml")
    np.testing.assert_array_equal(back.distances(X), model.distances(X))
    np.testing.assert_array_equal(back.predict(X), model.predict(X))
