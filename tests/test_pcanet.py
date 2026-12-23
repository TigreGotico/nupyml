"""PCANet against a pixel-by-pixel version of the equations of Chan et al. (2015)."""
import numpy as np
import pytest

from nupyml import load, save
from nupyml.datasets import load_digits
from nupyml.image import PCANet
from nupyml.pipeline import make_pipeline
from nupyml.svm import LinearSVC
from nupyml.utils.estimator_checks import check_estimator


def _patch_columns(image, k1, k2):
    """Eq. (1): the mean-removed patch around each pixel, zero outside the image."""
    h, w = image.shape
    top, left = (k1 - 1) // 2, (k2 - 1) // 2
    out = []
    for r in range(h):
        for c in range(w):
            patch = np.zeros((k1, k2))
            for i in range(k1):
                for j in range(k2):
                    y, x = r - top + i, c - left + j
                    if 0 <= y < h and 0 <= x < w:
                        patch[i, j] = image[y, x]
            flat = patch.ravel()
            out.append(flat * 0 if np.all(flat == flat[0]) else flat - flat.mean())
    return np.array(out).T


def _filters(maps, size, n):
    """Eq. (3) and (6): leading left singular vectors of the patch matrix."""
    X = np.hstack([_patch_columns(m, *size) for m in maps])
    U = np.linalg.svd(X, full_matrices=False)[0][:, :n]
    for column in U.T:
        if column[np.argmax(np.abs(column))] < 0:
            column *= -1
    return U


def _apply(image, U, size):
    return [(u @ _patch_columns(image, *size)).reshape(image.shape) for u in U.T]


def _by_hand(train, test, n_filters, size, block, stride):
    """Eq. (7) to (9), one image, one map and one block at a time."""
    banks, maps = [], list(train)
    for n in n_filters:
        banks.append(_filters(maps, size, n))
        maps = [out for m in maps for out in _apply(m, banks[-1], size)]
    features = []
    for image in test:
        maps = [image]
        for U in banks[:-1]:
            maps = [out for m in maps for out in _apply(m, U, size)]
        f = []
        for m in maps:
            code = sum(2 ** bit * (out > 0)
                       for bit, out in enumerate(_apply(m, banks[-1], size)))
            for r in range(0, code.shape[0] - block[0] + 1, stride[0]):
                for c in range(0, code.shape[1] - block[1] + 1, stride[1]):
                    cell = code[r:r + block[0], c:c + block[1]]
                    f += [np.sum(cell == v) for v in range(2 ** n_filters[-1])]
        features.append(f)
    return banks, np.array(features, float)


CASES = [
    # n_filters, patch, block, overlap, stride
    ((3,), (3, 3), (4, 4), 0.0, (4, 4)),
    ((3, 2), (3, 3), (4, 3), 0.5, (2, 2)),       # 1.5 rounds up to 2
    ((2, 3), (4, 2), (5, 5), 0.5, (3, 3)),       # even patch; 2.5 rounds up to 3
    ((2, 2, 2), (3, 5), (3, 4), 0.25, (2, 3)),
]


@pytest.mark.parametrize("n_filters,patch,block,overlap,stride", CASES)
def test_filters_and_features_equal_the_equations(n_filters, patch, block, overlap, stride):
    rng = np.random.default_rng(0)
    train, test = rng.random((4, 7, 9)), rng.random((3, 7, 9))
    net = PCANet(n_filters, patch, block, overlap).fit(train)
    banks, expected = _by_hand(train, test, n_filters, patch, block, stride)
    for got, U in zip(net.filters_, banks, strict=True):
        np.testing.assert_allclose(got.reshape(len(got), -1), U.T, atol=1e-10)
    np.testing.assert_array_equal(net.transform(test), expected)
    assert net.n_features_out_ == expected.shape[1]


def test_filters_are_orthonormal_eigenvectors_with_zero_mean():
    images = np.random.default_rng(1).random((5, 8, 8))
    W = PCANet((4,), 3, 4).fit(images).filters_[0].reshape(4, 9)
    X = np.hstack([_patch_columns(m, 3, 3) for m in images])
    scatter = X @ X.T
    values = np.sort(np.linalg.eigvalsh(scatter))[::-1][:4]
    np.testing.assert_allclose(scatter @ W.T, W.T * values, atol=1e-9)
    np.testing.assert_allclose(W @ W.T, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(W.sum(axis=1), 0, atol=1e-10)


def test_output_size_is_the_one_of_the_paper():
    # MNIST setting: 28 x 28, blocks of 7 with half overlap (stride 4) give
    # 6 x 6 blocks, and the output has 2**L2 * L1 * B values
    images = np.random.default_rng(2).random((2, 28, 28))
    F = PCANet().fit_transform(images)
    assert F.shape == (2, 2 ** 8 * 8 * 36)
    np.testing.assert_array_equal(F.reshape(2, -1, 256).sum(axis=2), 49)


def test_more_images_than_one_batch():
    images = np.random.default_rng(3).random((70, 5, 6))
    net = PCANet((3, 2), 3, 3).fit(images)
    banks, expected = _by_hand(images, images[60:], (3, 2), (3, 3), (3, 3), (2, 2))
    np.testing.assert_allclose(net.filters_[1].reshape(2, -1), banks[1].T, atol=1e-10)
    np.testing.assert_array_equal(net.transform(images)[60:], expected)


def test_flattened_rows_equal_images():
    images = np.random.default_rng(4).random((6, 5, 7))
    a = PCANet((2, 2), 3, 3).fit(images)
    b = PCANet((2, 2), 3, 3, image_shape=(5, 7)).fit(images.reshape(6, -1))
    np.testing.assert_array_equal(a.transform(images), b.transform(images.reshape(6, -1)))
    assert a.n_features_in_ == b.n_features_in_ == 35


def test_gain_of_the_image_has_no_effect():
    images = np.random.default_rng(5).random((5, 8, 8))
    net = PCANet((3, 3), 3, 4).fit(images)
    np.testing.assert_array_equal(net.transform(images), net.transform(8.0 * images))


# the mean of nine copies of 0.9 is not 0.9 in float64
@pytest.mark.parametrize("value", [0.0, 0.9, -0.9])
def test_a_patch_of_equal_pixels_gives_code_zero(value):
    # the inner 3 x 3 pixels of a 9 x 9 image see no border
    train = np.random.default_rng(6).random((5, 9, 9))
    net = PCANet((8,), 3, 3, 0.0).fit(train)
    F = net.transform(np.full((1, 9, 9), value)).reshape(3, 3, 256)
    assert F[1, 1, 0] == 9


def test_constant_training_images():
    F = PCANet((2, 2), 3, 2, 0.0).fit_transform(np.zeros((3, 4, 4))).reshape(3, 2, 4, 4)
    np.testing.assert_array_equal(F[..., 0], 4)
    assert F.sum() == 3 * 2 * 16


def test_one_image():
    F = PCANet((2,), 3, 4).fit_transform(np.random.default_rng(7).random((1, 4, 4)))
    assert F.shape == (1, 4) and F.sum() == 16


def test_determinism():
    images = np.random.default_rng(8).random((10, 8, 8))
    a, b = (PCANet((3, 3), 3, 4).fit_transform(images) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_save_and_load(tmp_path):
    images = np.random.default_rng(9).random((8, 6, 6))
    net = PCANet((3, 2), 3, 3).fit(images)
    save(net, tmp_path / "net.npz")
    back = load(tmp_path / "net.npz")
    np.testing.assert_array_equal(back.transform(images), net.transform(images))


def test_check_estimator():
    assert len(check_estimator(PCANet((2, 2), 3, 2))) == 13


@pytest.mark.parametrize("kwargs,match", [
    ({"n_filters": ()}, "n_filters"),
    ({"n_filters": 8}, "n_filters"),
    ({"n_filters": (9,)}, "n_filters"),
    ({"n_filters": (0,)}, "n_filters"),
    ({"n_filters": (2.5,)}, "n_filters"),
    ({"patch_size": 0}, "patch_size"),
    ({"patch_size": (3, 3, 3)}, "patch_size"),
    ({"block_size": 9}, "does not fit"),
    ({"block_overlap": 1.0}, "block_overlap"),
    ({"block_overlap": -0.1}, "block_overlap"),
    ({"image_shape": (4, 4)}, "image_shape"),
])
def test_bad_parameters(kwargs, match):
    params = {"n_filters": (2,), "patch_size": 3, "block_size": 4, **kwargs}
    with pytest.raises(ValueError, match=match):
        PCANet(**params).fit(np.random.default_rng(0).random((3, 8, 8)))


@pytest.mark.parametrize("X,match", [
    (np.zeros(16), "1D"),
    (np.zeros((2, 4, 4, 3)), "4D"),
    (np.zeros((0, 4, 4)), "no pixels"),
    (np.zeros((0, 16)), "no pixels"),
    (np.zeros((3, 15)), "image_shape"),
    (np.full((2, 4, 4), np.nan), "NaN"),
])
def test_bad_input(X, match):
    with pytest.raises(ValueError, match=match):
        PCANet((2,), 3, 4).fit(X)


def test_transform_needs_the_shape_of_fit():
    net = PCANet((2,), 3, 4).fit(np.random.default_rng(0).random((3, 4, 6)))
    with pytest.raises(ValueError, match="fitted on"):
        net.transform(np.zeros((2, 6, 4)))
    with pytest.raises(ValueError, match="image_shape"):
        net.transform(np.zeros((2, 24)))
    with pytest.raises(RuntimeError):
        PCANet().transform(np.zeros((2, 8, 8)))


def test_features_help_a_linear_classifier_on_digits():
    digits = load_digits()
    order = np.random.RandomState(0).permutation(len(digits.target))
    train, test = order[:300], order[300:900]
    X, y = digits.images / 16.0, digits.target
    net = make_pipeline(PCANet((6, 6), 3, 4), LinearSVC()).fit(X[train], y[train])
    raw = LinearSVC().fit(digits.data[train] / 16.0, y[train])
    acc = np.mean(net.predict(X[test]) == y[test])
    raw_acc = raw.score(digits.data[test] / 16.0, y[test])
    assert acc > raw_acc + 0.01
