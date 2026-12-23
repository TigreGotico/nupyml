"""Descriptors and two-view geometry of ``nupyml.image`` against independent values.

The expected values are the invariance itself (the same scene turned or enlarged, from
a closed form), two pinhole cameras, hand counts, a plain loop, or numbers of
scikit-image 0.26.0 for the arrays shown.
"""
import numpy as np
import pytest
import scipy.ndimage as ndi

from nupyml.image import (blob_detection, graycomatrix, local_binary_pattern,
                          orb_descriptors, ransac_fundamental, sift)


# --- keypoint descriptors ---------------------------------------------------

def scene(zoom, size):
    """A sum of Gaussian spots, drawn at ``zoom`` pixels for each unit."""
    rng = np.random.RandomState(3)
    y, x = np.mgrid[:size, :size] / zoom
    return sum(a * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s * s))
               for cy, cx, a, s in zip(rng.uniform(8, 56, 25), rng.uniform(8, 56, 25),
                                       rng.uniform(-1, 1, 25), rng.uniform(2, 6, 25)))


def distances(found, descriptors, expected, reference):
    """Distance of each expected keypoint to its own descriptor and to the nearest of
    the others."""
    own, other = [], []
    for point, descriptor in zip(expected, reference):
        match = np.flatnonzero(np.all(np.isclose(found, point), axis=1))
        assert len(match) == 1, point
        d = np.linalg.norm(descriptors - descriptor, axis=1)
        own.append(d[match[0]])
        other.append(np.delete(d, match[0]).min())
    return np.array(own), np.array(other)


SIFT = dict(contrast_threshold=0.02, n_keypoints=1000)


def test_sift_descriptors_turn_with_the_image():
    points, desc = sift(scene(1, 65), **SIFT)
    turned, turned_desc = sift(np.rot90(scene(1, 65)), **SIFT)
    assert len(points) == len(turned) >= 10
    expected = [(64 - x, y, s) for y, x, s in points]
    own, _ = distances(turned, turned_desc, expected, desc)
    assert own.max() < 1e-8


def test_sift_descriptors_follow_the_scale():
    """Twice the size: each keypoint moves to twice the place and twice the scale. A
    point with two equal gradient directions may choose the other one."""
    points, desc = sift(scene(1, 65), **SIFT)
    large, large_desc = sift(scene(2, 129), n_octaves=4, **SIFT)
    own, other = distances(large, large_desc, 2 * points, desc)
    assert np.median(own) < 0.05
    assert np.mean(own < 0.5 * other) > 0.9


def test_sift_caps_the_strongest_directions():
    """The entries cut at 0.2 stay equal after the last normalisation."""
    _, desc = sift(scene(1, 65), **SIFT)
    at_the_cap = np.isclose(desc, desc.max(axis=1, keepdims=True), rtol=1e-12).sum(axis=1)
    assert np.median(at_the_cap) >= 2


def test_sift_keeps_the_strongest_keypoints():
    """A strong spot in the last rows wins over weak spots in the first rows."""
    y, x = np.mgrid[:65, :65]

    def spot(cy, cx):
        return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 3.0 ** 2))

    image = 0.4 * spot(12, 12) + 0.4 * spot(12, 50) + spot(50, 30)
    points, desc = sift(image, contrast_threshold=0.02, n_keypoints=1)
    assert points.shape == (1, 3) and desc.shape == (1, 128)
    assert np.hypot(points[0, 0] - 50, points[0, 1] - 30) <= 4


def test_orb_bits_turn_with_the_image():
    image = ndi.gaussian_filter(np.random.RandomState(0).rand(61, 61), 2)
    points = [(20, 24), (30, 30), (25, 40), (38, 22)]
    _, bits = orb_descriptors(image, points)
    for turns in (1, 2, 3):
        points = [(60 - x, y) for y, x in points]
        _, turned = orb_descriptors(np.rot90(image, turns), points)
        assert np.array_equal(turned, bits)


def test_orb_bits_survive_turns_between_the_axes():
    """The spots are drawn at their turned centres, so nothing is interpolated. The
    limit is a mean over 20 scenes. Unrelated points differ in about half of the bits."""
    y, x = np.mgrid[-15:16, -15:16]

    def draw(centres, heights, angle):
        c, s = np.cos(angle), np.sin(angle)
        turned = centres @ np.array([[c, s], [-s, c]])
        return 5.0 + sum(h * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 18)
                         for h, (cy, cx) in zip(heights, turned))

    changed = []
    for seed in range(20):
        rng = np.random.RandomState(seed)
        spots = rng.uniform(-16, 16, (30, 2)), rng.uniform(-1, 1, 30)
        _, bits = orb_descriptors(draw(*spots, 0.0), [(15, 15)])
        for angle in np.deg2rad([30, 45]):
            _, turned = orb_descriptors(draw(*spots, angle), [(15, 15)])
            changed.append(np.mean(bits != turned))
    assert np.mean(changed) < 0.08


def test_orb_drops_keypoints_whose_turned_pattern_can_leave_the_image():
    """A corner of the 15 x 15 pattern is 7 * sqrt(2) = 9.9 pixels from its centre."""
    image = np.random.RandomState(0).rand(40, 40)
    points = [(10, 10), (10, 29), (29, 10), (29, 29), (9, 20), (30, 20), (20, 9), (20, 30)]
    kept, _ = orb_descriptors(image, points)
    assert kept.tolist() == [[10, 10], [10, 29], [29, 10], [29, 29]]


def test_orb_uses_the_strongest_corners():
    """The one strong square is the lowest one in the image."""
    image = np.zeros((90, 90))
    image[20:30, 20:30] = image[20:30, 55:65] = 0.7
    image[60:70, 40:50] = 1.0
    points, _ = orb_descriptors(image, n_keypoints=4)
    corners = {(y, x) for y in (60, 69) for x in (40, 49)}
    assert len(points) == 4
    assert all(min(abs(y - cy) + abs(x - cx) for cy, cx in corners) <= 2
               for y, x in points)


def test_blob_detection_finds_dark_blobs_in_the_negative():
    y, x = np.mgrid[:60, :60]
    dark = np.where((y - 30) ** 2 + (x - 25) ** 2 < 36, 0, 200).astype(np.uint8)
    blobs = blob_detection(dark.max() - dark, min_sigma=2, max_sigma=10, threshold=20)
    assert len(blobs) == 1
    assert blobs[0][:2].tolist() == [30, 25] and abs(blobs[0][2] - 6) < 1


# --- texture ----------------------------------------------------------------

def test_graycomatrix_levels_have_equal_width():
    """800 steps of a ramp give 100 pixels to each of 8 levels. In each of 3 rows
    there are 99 pairs inside a level and one pair to the next level."""
    ramp = np.tile(np.arange(800) / 799, (3, 1))
    expected = 3 * (np.diag([99] * 8) + np.diag([1] * 7, 1))
    assert np.array_equal(graycomatrix(ramp, levels=8), expected)


@pytest.mark.parametrize("top, levels", [(8, 8), (49, 49), (100, 7)])
@pytest.mark.parametrize("gain", [1, 10000])
def test_graycomatrix_levels_equal_the_bins_of_a_histogram(top, levels, gain):
    """The grey values 0 to ``top`` in one row: the row sums count the left pixels."""
    values = np.arange(top + 1.0)
    counts, _ = np.histogram(values, bins=levels)
    counts[-1] -= 1                                    # the last pixel has no neighbour
    assert np.array_equal(graycomatrix(gain * values[None], levels=levels).sum(axis=1), counts)


def test_graycomatrix_of_a_constant_image_is_in_the_lowest_level():
    matrix = graycomatrix(np.full((4, 5), 7.0), levels=8)
    assert matrix[0, 0] == matrix.sum() == 16


IMAGE = np.array([[3, 1, 4, 1, 5],
                  [9, 2, 6, 5, 3],
                  [5, 8, 9, 7, 9],
                  [3, 2, 3, 8, 4],
                  [6, 2, 6, 4, 3]], dtype=float)


@pytest.mark.parametrize("n_points, codes", [
    (8, [[251, 224, 240], [1, 0, 81], [255, 207, 0]]),
    (16, [[65487, 31744, 65408], [1, 0, 37249], [65535, 63743, 0]])])
def test_lbp_equals_scikit_image(n_points, codes):
    """``skimage.feature.local_binary_pattern(IMAGE, n_points, 1)``, interior."""
    assert np.array_equal(local_binary_pattern(IMAGE, n_points, 1)[1:-1, 1:-1], codes)


@pytest.mark.parametrize("n_points, radius", [(8, 1), (16, 1), (12, 2), (24, 3)])
def test_lbp_equals_scipy_interpolation(n_points, radius):
    image = np.random.RandomState(0).rand(14, 11)
    y, x = np.mgrid[radius:14 - radius, radius:11 - radius]
    expected = np.zeros(y.shape)
    for k in range(n_points):
        a = 2 * np.pi * k / n_points
        ring = ndi.map_coordinates(image, [y - radius * np.sin(a),
                                           x + radius * np.cos(a)], order=1)
        expected += (ring >= image[y, x]) * 2.0 ** k
    codes = local_binary_pattern(image, n_points, radius)
    assert np.array_equal(codes[radius:-radius, radius:-radius], expected)


def test_lbp_of_flat_ground_sets_all_bits():
    codes = local_binary_pattern(np.full((9, 9), 0.1), 16, 2)
    assert np.all(codes[2:-2, 2:-2] == 2 ** 16 - 1)


# --- fundamental matrix -----------------------------------------------------

def two_cameras(rng, n, noise):
    """The images of ``n`` points in two cameras of 640 x 480 pixels, and the true F."""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.0]])
    points = np.column_stack([rng.uniform(-1, 1, (n, 2)), rng.uniform(4, 8, n)])
    c, s = np.cos(0.1), np.sin(0.1)
    R, t = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), np.array([0.6, 0.1, 0.05])
    first, second = points @ K.T, (points @ R.T + t) @ K.T
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K).T @ cross @ R @ np.linalg.inv(K)
    return [p[:, :2] / p[:, 2:] + noise * rng.randn(n, 2) for p in (first, second)] + [F]


def epipolar_distance(F, p1, p2):
    """Pixels between each second point and the epipolar line of the first."""
    lines = np.column_stack([p1, np.ones(len(p1))]) @ F.T
    return (np.abs(np.sum(np.column_stack([p2, np.ones(len(p2))]) * lines, axis=1))
            / np.hypot(lines[:, 0], lines[:, 1]))


@pytest.mark.parametrize("seed", range(3))
def test_ransac_fundamental_in_pixels(seed):
    """45 good matches with 0.3 pixels of noise and 15 random ones."""
    rng = np.random.RandomState(seed)
    p1, p2, F_true = two_cameras(rng, 60, noise=0.3)
    p2[:15] = rng.uniform([0, 0], [640, 480], (15, 2))
    bad = epipolar_distance(F_true, p1, p2) > 5
    F, inliers = ransac_fundamental(p1, p2, threshold=1.0, random_state=0)
    assert bad.sum() >= 12
    assert not inliers[bad].any()
    assert inliers[15:].sum() >= 40
    clean1, clean2, _ = two_cameras(np.random.RandomState(100 + seed), 200, noise=0.0)
    assert np.median(epipolar_distance(F, clean1, clean2)) < 1.0


def test_ransac_fundamental_treats_the_two_images_alike():
    """The distance counts both epipolar lines, so the order of the images is free."""
    p1, p2, _ = two_cameras(np.random.RandomState(1), 40, noise=0.5)
    p2 = p2 * [1.5, 1.0]
    _, forward = ransac_fundamental(p1, p2, threshold=0.7, n_iter=50, random_state=0)
    _, backward = ransac_fundamental(p2, p1, threshold=0.7, n_iter=50, random_state=0)
    assert 8 < forward.sum() < 40
    assert np.array_equal(forward, backward)


def test_ransac_fundamental_in_units_of_the_image_width():
    rng = np.random.RandomState(0)
    p1, p2, F_true = two_cameras(rng, 60, noise=0.3)
    p2[:15] = rng.uniform([0, 0], [640, 480], (15, 2))
    bad = epipolar_distance(F_true, p1, p2) > 5
    _, inliers = ransac_fundamental(p1 / 640, p2 / 640, threshold=1 / 640, random_state=0)
    assert not inliers[bad].any() and inliers[15:].sum() >= 40


def test_ransac_fundamental_threshold_scales_with_the_points():
    """Points in units of a tenth of a pixel and a threshold in the same units give
    the same inliers."""
    p1, p2, _ = two_cameras(np.random.RandomState(1), 40, noise=0.5)
    _, inliers = ransac_fundamental(p1, p2, threshold=0.7, n_iter=50, random_state=0)
    _, scaled = ransac_fundamental(10 * p1, 10 * p2, threshold=7.0, n_iter=50,
                                   random_state=0)
    assert 8 < inliers.sum() < 40
    assert np.array_equal(inliers, scaled)
