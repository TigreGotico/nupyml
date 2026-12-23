"""Box losses, SSIM and the spatial transformer against independent values.

The expected values are the formulas of the papers in plain Python, closed forms,
``scipy.ndimage``, one number of scikit-image 0.26.0, finite differences for the
gradients, and training that must reach a known answer.
"""
import math

import numpy as np
import pytest
import scipy.ndimage as ndi

from nupyml.autograd import Tensor, gradcheck
from nupyml.nn import BoxRegressionLoss, BoxRegressionLoss2, SpatialTransformer, SSIMLoss

MODES = ["iou", "giou", "diou", "ciou", "eiou", "siou"]
PRED = np.array([[0.0, 0.0, 4.0, 3.0],       # overlap
                 [1.0, 1.0, 9.0, 8.0],       # contains its target
                 [0.0, 0.0, 2.0, 5.0],       # disjoint, another shape
                 [2.0, 1.0, 5.0, 2.5]])      # inside its target
TARGET = np.array([[1.0, 1.0, 6.0, 5.0],
                   [3.0, 2.0, 5.0, 7.0],
                   [7.0, 6.0, 12.0, 8.0],
                   [0.5, 0.0, 6.0, 7.0]])


# --- box losses -------------------------------------------------------------

def box_loss_by_formula(mode, p, t):
    pw, ph, tw, th = p[2] - p[0], p[3] - p[1], t[2] - t[0], t[3] - t[1]
    inter = (max(0.0, min(p[2], t[2]) - max(p[0], t[0]))
             * max(0.0, min(p[3], t[3]) - max(p[1], t[1])))
    union = pw * ph + tw * th - inter
    iou = inter / union
    cw = max(p[2], t[2]) - min(p[0], t[0])
    ch = max(p[3], t[3]) - min(p[1], t[1])
    dx = (p[0] + p[2]) / 2 - (t[0] + t[2]) / 2
    dy = (p[1] + p[3]) / 2 - (t[1] + t[3]) / 2
    centre = (dx * dx + dy * dy) / (cw * cw + ch * ch)
    if mode == "iou":
        return 1 - iou
    if mode == "giou":
        return 1 - iou + (cw * ch - union) / (cw * ch)
    if mode == "diou":
        return 1 - iou + centre
    if mode == "ciou":
        v = 4 / math.pi ** 2 * (math.atan(tw / th) - math.atan(pw / ph)) ** 2
        return 1 - iou + centre + v / (1 - iou + v) * v
    if mode == "eiou":
        return 1 - iou + centre + ((pw - tw) / cw) ** 2 + ((ph - th) / ch) ** 2
    # SIoU: angle, distance and shape cost with theta = 4 (Gevorgyan, 2022)
    alpha = math.asin(abs(dy) / math.hypot(dx, dy))
    gamma = 2 - (1 - 2 * math.sin(alpha - math.pi / 4) ** 2)
    distance = sum(1 - math.exp(-gamma * r ** 2) for r in (dx / cw, dy / ch))
    shape = sum((1 - math.exp(-abs(a - b) / max(a, b))) ** 4
                for a, b in ((pw, tw), (ph, th)))
    return 1 - iou + (distance + shape) / 2


@pytest.mark.parametrize("mode", MODES)
def test_box_loss_equals_the_formula(mode):
    expected = np.mean([box_loss_by_formula(mode, p, t) for p, t in zip(PRED, TARGET)])
    for loss in (BoxRegressionLoss(mode), BoxRegressionLoss2(mode)):
        assert float(loss(PRED, TARGET).data) == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("mode", MODES)
def test_box_loss_gradient(mode):
    pred, target = Tensor(PRED, requires_grad=True), Tensor(TARGET, requires_grad=True)
    assert gradcheck(BoxRegressionLoss(mode), [pred, target])


def test_siou_counts_a_wrong_shape():
    """Two boxes with one centre: only the overlap and the shape cost are left."""
    loss = BoxRegressionLoss2("siou")([[0.0, 0.0, 4.0, 2.0]], [[1.0, 0.0, 3.0, 2.0]])
    assert float(loss.data) == pytest.approx(0.5 + (1 - math.exp(-0.5)) ** 4 / 2, abs=1e-7)


def trained_box(mode, start):
    """The box after 600 steps from ``start`` towards the target (5, 4, 9, 9)."""
    from nupyml.nn import Adam, Parameter
    box = Parameter(np.array([start]))
    target = np.array([[5.0, 4.0, 9.0, 9.0]])
    loss = BoxRegressionLoss(mode)
    optimizer = Adam([box], lr=0.1)
    for step in range(600):
        optimizer.lr = 0.1 * (1 - step / 600)
        optimizer.zero_grad()
        loss(box, target).backward()
        optimizer.step()
    return box.data


@pytest.mark.parametrize("mode", MODES[1:])
def test_box_loss_trains_a_disjoint_box_onto_its_target(mode):
    assert np.allclose(trained_box(mode, [0.0, 0.0, 3.0, 2.0]), [[5.0, 4.0, 9.0, 9.0]],
                       atol=0.1)


@pytest.mark.parametrize("mode", ["eiou", "siou"])
@pytest.mark.parametrize("start", [[4.0, 3.0, 4.0, 6.0], [7.0, 3.0, 5.0, 6.0],
                                   [6.0, 7.0, 4.0, 5.0], [2.0, 2.0, 2.0, 2.0]],
                         ids=["no width", "negative width", "both negative", "a point"])
def test_box_loss_opens_a_box_without_area(mode, start):
    assert np.allclose(trained_box(mode, start), [[5.0, 4.0, 9.0, 9.0]], atol=0.1)


# --- SSIM -------------------------------------------------------------------

def image_pair():
    y, x = np.mgrid[:16, :20]
    a = (np.sin(x / 3) * np.cos(y / 4) + 1) / 2
    return a, np.clip(0.8 * a + 0.1 + 0.1 * np.sin(x * y), 0, 1)


def test_ssim_equals_scikit_image():
    """``structural_similarity(a, b, gaussian_weights=True, sigma=1.5,
    use_sample_covariance=False, data_range=1.0)`` is 0.8219737333555197."""
    a, b = image_pair()
    assert float(SSIMLoss()(a, b).data) == pytest.approx(1 - 0.8219737333555197, abs=1e-9)


def test_ssim_of_a_batch_is_the_mean_over_the_images():
    a, b = image_pair()
    single = [float(SSIMLoss()(p, q).data) for p, q in ((a, b), (b, 1 - a), (a, a))]
    batch = SSIMLoss()(np.stack([a, b, a])[:, None], np.stack([b, 1 - a, a])[:, None])
    assert float(batch.data) == pytest.approx(np.mean(single), abs=1e-12)
    assert single[2] == pytest.approx(0.0, abs=1e-12)


def test_ssim_of_flat_images_is_the_luminance_term():
    loss = SSIMLoss()(np.full((5, 14), 0.4), np.full((5, 14), 0.6))
    c1 = 0.01 ** 2
    assert float(loss.data) == pytest.approx(
        1 - (2 * 0.4 * 0.6 + c1) / (0.4 ** 2 + 0.6 ** 2 + c1), abs=1e-9)


@pytest.mark.parametrize("other", [(28, 24), (11, 11), (1, 24, 28)])
def test_ssim_refuses_images_of_other_shapes(other):
    with pytest.raises(ValueError, match="one shape"):
        SSIMLoss()(np.zeros((24, 28)), np.zeros(other))


def test_ssim_gradient():
    a, b = image_pair()
    assert gradcheck(SSIMLoss(), [Tensor(a[:12, :12], requires_grad=True),
                                  Tensor(b[:12, :12], requires_grad=True)])


# --- spatial transformer ----------------------------------------------------

THETA = np.array([[[0.8, -0.3, 0.13], [0.25, 0.9, -0.21]],
                  [[1.3, 0.1, -0.4], [-0.2, 0.7, 0.35]]])


def test_transform_equals_scipy_interpolation():
    images = np.random.RandomState(0).rand(2, 6, 9)
    out = SpatialTransformer(6, 9, rng=0).transform(images, THETA)
    y, x = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 9), indexing="ij")
    for k in range(2):
        sx = THETA[k, 0, 0] * x + THETA[k, 0, 1] * y + THETA[k, 0, 2]
        sy = THETA[k, 1, 0] * x + THETA[k, 1, 1] * y + THETA[k, 1, 2]
        # two zeros around the image: the values fall to 0 within one pixel outside it
        expected = ndi.map_coordinates(np.pad(images[k], 2),
                                       [(sy + 1) * 2.5 + 2, (sx + 1) * 4 + 2],
                                       order=1, mode="constant")
        assert np.allclose(out[k], expected, atol=1e-12)


def test_spatial_transformer_gradient():
    layer = SpatialTransformer(4, 5, rng=0)
    layer.loc.bias.data[...] = THETA[0].ravel()
    images = Tensor(np.random.RandomState(1).rand(2, 4, 5), requires_grad=True)
    weights = np.random.RandomState(2).rand(2, 4, 5)
    assert np.array_equal(layer(images).data, layer.transform(images.data))
    assert gradcheck(lambda *_: layer(images) * weights,
                     [images, layer.loc.weight, layer.loc.bias])


def test_spatial_transformer_learns_to_centre_a_spot():
    """Each image has one spot at a random place. The layer must learn the shift
    that brings it to the centre, from the image error alone."""
    from nupyml.nn import Adam
    y, x = np.mgrid[:12, :12]

    def spot(cy, cx):
        return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 8.0)

    images = np.stack([spot(*c) for c in np.random.RandomState(0).uniform(3.5, 7.5, (32, 2))])
    centred = spot(5.5, 5.5)
    layer = SpatialTransformer(12, 12, rng=0)
    optimizer = Adam(layer.parameters(), lr=0.003)
    losses = []
    for _ in range(300):
        optimizer.zero_grad()
        loss = ((layer(images) - centred) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.data))
    assert losses[-1] < 0.1 * losses[0]
