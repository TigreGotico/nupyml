"""Filters and segmentation of ``nupyml.image`` against independent values.

The expected values are a plain loop written from the definition, a closed form
(two flat halves, nearest marker on flat ground, a polygon that grows), a property
of the exact operator, or numbers of scikit-image 0.26.0 for the arrays shown.
"""
import numpy as np
import pytest
import scipy.ndimage as ndi

from nupyml.image import (MeanShiftSegmentation, active_contour,
                          anisotropic_diffusion, bilateral_filter, canny,
                          non_local_means, slic, total_variation_denoise,
                          watershed)

IMAGE = np.array([[0.5, 0.0, 0.3, 0.3, 0.7, 0.9],
                  [0.3, 0.5, 0.2, 0.4, 0.7, 0.6],
                  [0.8, 0.8, 0.1, 0.6, 0.7, 0.7],
                  [0.8, 0.1, 0.5, 0.9, 0.8, 0.9],
                  [0.4, 0.3, 0.0, 0.3, 0.5, 0.0]])


# --- canny ------------------------------------------------------------------

def test_canny_diagonal_edges_are_thin():
    """OpenCV 5.1.0 and scikit-image 0.26.0 also mark 2 pixels in each row here."""
    yy, xx = np.mgrid[0:40, 0:40]
    falling = canny((xx + yy >= 40).astype(float))
    rising = canny((xx >= yy).astype(float))
    for i in range(10, 30):
        assert np.flatnonzero(falling[i]).tolist() == [39 - i, 40 - i]
        assert np.flatnonzero(rising[i]).tolist() == [i - 1, i]


def test_canny_marks_one_pixel_when_two_neighbours_tie():
    yy, xx = np.mgrid[0:40, 0:40]
    assert np.all(canny((xx >= 20).astype(float))[1:-1].sum(axis=1) == 1)


@pytest.mark.parametrize("slope", [0.25, 1.0])
def test_canny_joins_weak_edges_through_a_diagonal_step(slope):
    """The contrast of an edge falls from 1 to 0.3. All of it is above the low
    threshold and connected to the strong end, so all of it stays. An edge with a
    low slope is one pixel thick, and only a diagonal step joins its rows."""
    yy, xx = np.mgrid[0:60, 0:60]
    image = np.where(yy >= 0.5 + slope * xx, np.linspace(1.0, 0.3, 60)[xx], 0.0)
    edges = canny(image, low=0.2, high=0.9)
    for j in range(5, 50):
        i = round(slope * j)
        assert edges[max(0, i - 2):i + 4, j].any(), j


# --- denoisers --------------------------------------------------------------

def bilateral_by_loops(image, spatial_sigma, range_sigma, radius):
    H, W = image.shape
    out = np.empty((H, W))
    for y in range(H):
        for x in range(W):
            total = weight = 0.0
            for j in range(max(0, y - radius), min(H, y + radius + 1)):
                for i in range(max(0, x - radius), min(W, x + radius + 1)):
                    w = np.exp(-((j - y) ** 2 + (i - x) ** 2) / (2 * spatial_sigma ** 2)
                               - (image[j, i] - image[y, x]) ** 2 / (2 * range_sigma ** 2))
                    total += w * image[j, i]
                    weight += w
            out[y, x] = total / weight
    return out


def non_local_means_by_loops(image, patch, search, h):
    H, W = image.shape
    padded = np.pad(image, patch, mode="reflect")
    side = 2 * patch + 1
    out = np.empty((H, W))
    for y in range(H):
        for x in range(W):
            mine = padded[y:y + side, x:x + side]
            total = weight = 0.0
            for j in range(max(0, y - search), min(H, y + search + 1)):
                for i in range(max(0, x - search), min(W, x + search + 1)):
                    other = padded[j:j + side, i:i + side]
                    w = np.exp(-np.mean((mine - other) ** 2) / h ** 2)
                    total += w * image[j, i]
                    weight += w
            out[y, x] = total / weight
    return out


def diffusion_by_loops(image, n_iter, kappa, gamma):
    H, W = image.shape
    u = image.copy()
    for _ in range(n_iter):
        new = u.copy()
        for y in range(H):
            for x in range(W):
                for j, i in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= j < H and 0 <= i < W:
                        d = u[j, i] - u[y, x]
                        new[y, x] += gamma * np.exp(-(d / kappa) ** 2) * d
        u = new
    return u


@pytest.mark.parametrize("radius", [1, 3, 9])
def test_bilateral_equals_plain_loops(radius):
    assert np.allclose(bilateral_filter(IMAGE, 1.5, 0.4, radius),
                       bilateral_by_loops(IMAGE, 1.5, 0.4, radius), atol=1e-12)


@pytest.mark.parametrize("patch, search", [(0, 2), (1, 2), (2, 9)])
def test_non_local_means_equals_plain_loops(patch, search):
    assert np.allclose(non_local_means(IMAGE, patch, search, 0.4),
                       non_local_means_by_loops(IMAGE, patch, search, 0.4), atol=1e-12)


def test_anisotropic_diffusion_equals_plain_loops():
    assert np.allclose(anisotropic_diffusion(IMAGE, 7, 0.5, 0.2),
                       diffusion_by_loops(IMAGE, 7, 0.5, 0.2), atol=1e-12)


def test_anisotropic_diffusion_keeps_the_mean():
    """Heat moves between pixels and none crosses the border. With a large ``kappa``
    the diffusion is linear and ends at the mean of the image."""
    out = anisotropic_diffusion(IMAGE, 2000, 1e3, 0.2)
    assert np.allclose(out, IMAGE.mean(), atol=1e-6)


@pytest.mark.parametrize("denoise", [
    lambda im: bilateral_filter(im, 2.0, 5.0, 3),
    lambda im: non_local_means(im, 1, 3, 5.0),
    lambda im: anisotropic_diffusion(im, 3, 5.0, 0.2)],
    ids=["bilateral", "non_local_means", "anisotropic_diffusion"])
def test_a_bright_side_does_not_reach_the_opposite_border(denoise):
    image = np.zeros((20, 20))
    image[:, 15:] = 1.0
    assert np.all(denoise(image)[:, 0] == 0.0)
    assert np.all(denoise(image.T)[0] == 0.0)


def test_total_variation_equals_scikit_image():
    """``denoise_tv_chambolle(IMAGE, 0.1, eps=1e-14, max_num_iter=200000)`` of
    scikit-image 0.26.0, which has the same energy."""
    expected = [[0.403327, 0.233601, 0.333745, 0.333745, 0.689703, 0.700746],
                [0.408885, 0.439627, 0.333745, 0.417223, 0.688347, 0.688347],
                [0.643201, 0.643201, 0.317176, 0.590861, 0.688347, 0.688347],
                [0.643201, 0.327823, 0.405285, 0.663835, 0.688347, 0.697001],
                [0.366016, 0.315594, 0.251195, 0.399573, 0.399955, 0.2]]
    out = total_variation_denoise(IMAGE, weight=0.1, n_iter=5000)
    assert np.allclose(out, expected, atol=2e-6)


def test_total_variation_of_a_step_moves_both_sides_by_weight_over_width():
    """For two flat sides ``0.5 * (a x^2 + b y^2) + w (1 - x - y)`` for each row has
    its minimum at ``x = w / a`` and ``y = w / b``."""
    image = np.zeros((6, 14))
    image[:, 4:] = 1.0
    out = total_variation_denoise(image, weight=0.2, n_iter=3000)
    assert np.allclose(out[:, :4], 0.2 / 4, atol=1e-6)
    assert np.allclose(out[:, 4:], 1 - 0.2 / 10, atol=1e-6)


def test_total_variation_reaches_the_minimum_with_the_default_steps():
    """A convex energy lies above its dual value: the best smooth descent of
    scipy bounds the minimum from above."""
    from scipy.optimize import minimize
    noisy = np.zeros((16, 16))
    noisy[:, 8:] = 1.0
    noisy += np.random.RandomState(0).randn(16, 16) * 0.2

    def energy(u, eps=0.0):
        u = u.reshape(16, 16)
        gx = np.diff(u, axis=1, append=u[:, -1:])
        gy = np.diff(u, axis=0, append=u[-1:])
        return (0.5 * np.sum((u - noisy) ** 2)
                + 0.1 * np.sum(np.sqrt(gx ** 2 + gy ** 2 + eps)))

    def smooth_gradient(u, eps):
        u = u.reshape(16, 16)
        gx = np.diff(u, axis=1, append=u[:, -1:])
        gy = np.diff(u, axis=0, append=u[-1:])
        norm = np.sqrt(gx ** 2 + gy ** 2 + eps)
        px, py = gx / norm, gy / norm
        div = np.diff(px, axis=1, prepend=0) + np.diff(py, axis=0, prepend=0)
        return ((u - noisy) - 0.1 * div).ravel()

    best = minimize(energy, noisy.ravel(), args=(1e-8,), jac=smooth_gradient,
                    method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 20000})
    assert energy(total_variation_denoise(noisy, weight=0.1)) < energy(best.x) * 1.001


def test_total_variation_of_weight_zero_is_the_image():
    assert np.array_equal(total_variation_denoise(IMAGE, weight=0.0), IMAGE)


# --- segmentation -----------------------------------------------------------

def test_mean_shift_gives_one_segment_on_a_constant_image():
    assert np.unique(MeanShiftSegmentation().fit_predict(np.zeros((16, 16)))).size == 1


def test_mean_shift_finds_flat_regions_wider_than_the_bandwidth():
    image = np.zeros((16, 16))
    image[:, 6:] = 1.0
    image[10:, 6:] = 2.0
    noisy = image + np.random.RandomState(0).randn(16, 16) * 0.02
    labels = MeanShiftSegmentation(spatial_radius=3.0, color_radius=0.3).fit_predict(noisy)
    assert np.unique(labels).size == 3
    for value in range(3):
        assert np.unique(labels[image == value]).size == 1


@pytest.mark.parametrize("radius", [1.02, 1.05, 1.1])
def test_mean_shift_joins_neighbours_just_inside_the_bandwidth(radius):
    labels = MeanShiftSegmentation(spatial_radius=radius).fit_predict(np.zeros((12, 12)))
    assert np.unique(labels).size == 1


@pytest.mark.parametrize("seed", range(6))
def test_mean_shift_equals_plain_loops(seed):
    """Each pixel climbs to the mean of its neighbours. Pixels whose modes are closer
    than the bandwidth get one label, by flood fill."""
    image = np.random.RandomState(seed).rand(8, 8)
    pixels = np.array([(y / 2.0, x / 2.0, image[y, x] / 0.3)
                       for y in range(8) for x in range(8)])
    modes = []
    for point in pixels:
        for _ in range(20):
            point = pixels[np.linalg.norm(pixels - point, axis=1) < 1].mean(axis=0)
        modes.append(point)
    modes = np.array(modes)
    segment = np.full(64, -1)
    for start in range(64):
        stack = [start] if segment[start] < 0 else []
        while stack:
            k = stack.pop()
            if segment[k] < 0:
                segment[k] = start
                stack.extend(np.flatnonzero(np.linalg.norm(modes - modes[k], axis=1) < 1))
    labels = MeanShiftSegmentation().fit_predict(image).ravel()
    assert np.array_equal(labels[:, None] == labels, segment[:, None] == segment)


def test_watershed_shares_flat_ground_by_distance():
    seeds = [(1, 1), (7, 2), (4, 7)]
    markers = np.zeros((9, 9), int)
    for k, (y, x) in enumerate(seeds, start=1):
        markers[y, x] = k
    yy, xx = np.mgrid[0:9, 0:9]
    steps = np.array([abs(yy - y) + abs(xx - x) for y, x in seeds])
    first, second = np.sort(steps, axis=0)[:2]
    clear = first < second                         # a tie may go to either marker
    labels = watershed(np.zeros((9, 9)), markers)
    assert np.array_equal(labels[clear], steps.argmin(axis=0)[clear] + 1)


def test_watershed_meets_on_the_ridge():
    """The ridge is near the first marker, and distance alone would put the border in
    the middle."""
    image = np.zeros((3, 12))
    image[:, 2] = 9.0
    markers = np.zeros((3, 12), int)
    markers[1, 0], markers[1, 11] = 1, 2
    labels = watershed(image, markers)
    assert np.all(labels[:, :2] == 1) and np.all(labels[:, 3:] == 2)


def test_active_contour_balloon_moves_along_the_normal():
    """With no image force and no stiffness, each of ``n_iter`` steps moves a point of
    a regular polygon by ``gamma * balloon`` along the radius."""
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = np.column_stack([40 + 15 * np.sin(t), 40 + 15 * np.cos(t)])
    flat = np.zeros((80, 80))
    for init in (circle, circle[::-1]):            # both directions of travel
        for balloon, radius in ((0.5, 20.0), (-0.5, 10.0)):
            snake = active_contour(flat, init, alpha=0.0, beta=0.0, gamma=0.1,
                                   balloon=balloon, n_iter=100)
            assert np.allclose(np.hypot(*(snake - 40).T), radius, atol=1e-5)


def test_active_contour_balloon_uses_the_normal_of_a_long_shape():
    """The long sides of a rectangle move straight out, also far from its centre."""
    top = np.column_stack([np.full(31, 35.0), np.arange(25.0, 56.0)])
    bottom = np.column_stack([np.full(31, 45.0), np.arange(55.0, 24.0, -1)])
    snake = active_contour(np.zeros((80, 80)), np.vstack([top, bottom]), alpha=0.0,
                           beta=0.0, gamma=0.1, balloon=0.5, n_iter=20)
    assert np.allclose(snake[10:21], top[10:21] - [1.0, 0.0], atol=1e-9)
    assert np.allclose(snake[41:52], bottom[10:21] + [1.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("compactness", [10.0, 0.5, 0.1])
def test_slic_labels_are_connected(compactness):
    image = np.random.RandomState(0).rand(48, 48)
    labels = slic(image, n_segments=49, compactness=compactness)
    found = np.unique(labels)
    assert np.array_equal(found, np.arange(found.size))
    assert np.bincount(labels.ravel()).min() >= 7 * 7 / 4      # a quarter of a grid cell
    assert all(ndi.label(labels == k)[1] == 1 for k in found)


def test_slic_gives_the_grid_when_position_decides():
    """49 segments on 49 x 49 pixels are 49 squares of 7 x 7 pixels."""
    labels = slic(np.zeros((49, 49)), n_segments=49)
    assert np.array_equal(np.bincount(labels.ravel()), np.full(49, 49))


@pytest.mark.parametrize("shape, n_segments", [((5, 300), 3), ((10, 200), 8), ((5, 300), 20),
                                               ((300, 5), 3)])
def test_slic_gives_the_asked_count_on_a_narrow_image(shape, n_segments):
    """scikit-image 0.26.0 gives the same counts."""
    assert np.unique(slic(np.zeros(shape), n_segments)).size == n_segments


def test_slic_centres_are_the_means_of_their_pixels():
    """On a flat image k-means ends when each pixel is nearest to the mean of its own
    segment. The grid of 25 centres does not fit 49 pixels, so they must move."""
    labels = slic(np.zeros((49, 49)), n_segments=30, n_iter=50).ravel()
    pixels = np.argwhere(np.ones((49, 49)))
    means = np.array([pixels[labels == k].mean(axis=0) for k in range(labels.max() + 1)])
    squared = ((pixels[:, None] - means) ** 2).sum(axis=2)
    assert np.all(squared[np.arange(49 * 49), labels] <= squared.min(axis=1) + 1e-9)


def test_slic_separates_colours_of_equal_grey():
    """The two halves differ in colour and have the same mean over the channels."""
    image = np.zeros((40, 40, 3))
    image[:, :17, 0] = 1.0
    image[:, 17:, 1] = 1.0
    labels = slic(image, n_segments=16, compactness=0.1)
    assert not set(labels[:, :17].ravel()) & set(labels[:, 17:].ravel())


def test_slic_default_follows_an_image_from_0_to_1():
    """The step lies inside a column of grid cells, which must not cross it."""
    image = np.zeros((40, 40))
    image[:, 17:] = 1.0
    labels = slic(image, n_segments=16)
    assert not set(labels[:, :17].ravel()) & set(labels[:, 17:].ravel())


@pytest.mark.parametrize("shape, n_segments", [((10, 200), 2), ((5, 300), 3), ((300, 5), 3)])
def test_slic_of_an_image_narrower_than_the_grid(shape, n_segments):
    """A step at 0.4 of the long side separates the labels."""
    long = np.arange(max(shape)) >= 0.4 * max(shape)
    image = np.broadcast_to(long if shape[1] > shape[0] else long[:, None], shape)
    labels = slic(image, n_segments)
    assert not set(labels[image]) & set(labels[~image])


def test_slic_colour_distance_is_euclidean():
    """Three equal channels make each colour distance sqrt(3) times the grey one."""
    grey = np.random.RandomState(0).rand(30, 30)
    colour = np.repeat(grey[:, :, None], 3, axis=2)
    assert np.array_equal(slic(colour, 25, compactness=0.5 * np.sqrt(3)),
                          slic(grey, 25, compactness=0.5))
