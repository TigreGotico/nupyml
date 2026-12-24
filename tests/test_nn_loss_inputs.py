"""Shapes and parameters that gave the image losses and others a finite wrong value."""
import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.image import total_variation_denoise


def _data():
    r = np.random.default_rng(0)
    pred = r.uniform(size=(3, 6, 7))
    mask = np.zeros((3, 6, 7))
    mask[0, 1:4, 2:5] = 1
    mask[2, 3:6, 0:2] = 1
    return pred, mask


def _contour(p, y):
    """Chen et al. (2019), one image, pixel by pixel."""
    total = sum(np.sqrt((p[i + 1, j] - p[i, j]) ** 2 + (p[i, j + 1] - p[i, j]) ** 2 + 1e-8)
                for i in range(p.shape[0] - 1) for j in range(p.shape[1] - 1))
    return total + sum(v * (t - 1) ** 2 + (1 - v) * t ** 2 for v, t in zip(p.ravel(), y.ravel()))


@pytest.mark.parametrize("lead", [(3,), (3, 1), (1, 3), (1, 3, 1)])
def test_active_contour_reads_the_image_from_the_last_two_axes(lead):
    pred, mask = _data()
    want = sum(_contour(p, y) for p, y in zip(pred, mask))
    got = nn.ActiveContourLoss()(Tensor(pred.reshape(*lead, 6, 7)), mask.reshape(*lead, 6, 7))
    assert got.item() == pytest.approx(want, rel=1e-9)


def test_active_contour_takes_one_image():
    pred, mask = _data()
    got = nn.ActiveContourLoss()(Tensor(pred[0]), mask[0])
    assert got.item() == pytest.approx(_contour(pred[0], mask[0]), rel=1e-9)


@pytest.mark.parametrize("shape", [(8,), (3, 1, 8), (2, 8, 1)])
def test_active_contour_refuses_an_input_without_a_contour(shape):
    with pytest.raises(ValueError, match="2 x 2"):
        nn.ActiveContourLoss()(Tensor(np.full(shape, 0.5)), np.zeros(shape))


def _signed_distance(mask):
    if mask.all() or not mask.any():
        return np.zeros(mask.shape)
    at = np.indices(mask.shape).reshape(2, -1).T
    flat = mask.ravel()
    far = np.linalg.norm(at[:, None] - at[None], axis=2)
    out = np.where(flat, -far[:, ~flat].min(axis=1), far[:, flat].min(axis=1))
    return out.reshape(mask.shape)


@pytest.mark.parametrize("lead", [(3,), (3, 1)])
def test_boundary_loss_measures_the_distance_inside_each_image(lead):
    pred, mask = _data()
    want = np.mean([pred[i] * _signed_distance(mask[i].astype(bool)) for i in range(3)])
    got = nn.BoundaryLoss()(Tensor(pred.reshape(*lead, 6, 7)), mask.reshape(*lead, 6, 7))
    assert got.item() == pytest.approx(want, rel=1e-9)


def _overlap(p, y):
    """True positives, false positives and false negatives, pixel by pixel."""
    pairs = list(zip(p.ravel(), y.ravel()))
    return (sum(v * t for v, t in pairs), sum(v * (1 - t) for v, t in pairs),
            sum((1 - v) * t for v, t in pairs))


def _dice(p, y):
    tp, fp, fn = _overlap(p, y)
    return 1 - (2 * tp + 1) / (2 * tp + fp + fn + 1)


def _iou(p, y):
    tp, fp, fn = _overlap(p, y)
    return 1 - (tp + 1) / (tp + fp + fn + 1)


def _tversky(p, y):
    tp, fp, fn = _overlap(p, y)
    return 1 - (2 * tp + 1) / (2 * tp + 0.6 * fp + 1.4 * fn + 1)


def _focal_tversky(p, y):
    tp, fp, fn = _overlap(1 / (1 + np.exp(-p)), y)
    return (1 - (tp + 1e-6) / (tp + 0.3 * fp + 0.7 * fn + 1e-6)) ** 1.33


SEGMENTATION = {
    nn.DiceLoss: _dice, nn.IoULoss: _iou, nn.TverskyLoss: _tversky,
    nn.FocalTverskyLoss: _focal_tversky,
    nn.ActiveContourLoss: lambda p, y: sum(_contour(a, b) for a, b in zip(p, y)),
    nn.BoundaryLoss: lambda p, y: np.mean([a * _signed_distance(b > 0) for a, b in zip(p, y)]),
}


@pytest.mark.parametrize("loss", SEGMENTATION)
@pytest.mark.parametrize("lead,target", [
    ((3,), (6, 7)), ((3,), (1, 6, 7)), ((3, 1), (6, 7)), ((3, 1), (3, 1, 6, 7)),
    ((1,), (6, 7)), ((), (1, 6, 7)), ((), (6, 7))])
def test_a_segmentation_loss_takes_a_target_that_broadcasts_to_the_prediction(
        loss, lead, target):
    pred, mask = _data()
    images = pred if 3 in lead else pred[:1]
    masks = mask if 3 in target else np.repeat(mask[:1], len(images), axis=0)
    given = mask if 3 in target else mask[0]
    got = loss()(Tensor(images.reshape(*lead, 6, 7)), given.reshape(target))
    assert got.item() == pytest.approx(SEGMENTATION[loss](images, masks), rel=1e-9)


@pytest.mark.parametrize("loss", SEGMENTATION)
@pytest.mark.parametrize("target", [(3, 6, 7), (2, 1, 6, 7), (7, 6)])
def test_a_segmentation_loss_refuses_a_target_that_does_not_fit(loss, target):
    pred = Tensor(_data()[0][:, None])
    with pytest.raises(ValueError) as error:
        loss()(pred, np.zeros(target))
    assert "(3, 1, 6, 7)" in str(error.value) and str(target) in str(error.value)


@pytest.mark.parametrize("shape", [(2, 1, 8, 9), (2, 8, 9), (8,)])
def test_total_variation_denoise_refuses_what_is_not_one_image(shape):
    with pytest.raises(ValueError, match="one image"):
        total_variation_denoise(np.zeros(shape))


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_total_variation_denoise_takes_a_colour_image(channels):
    image = np.random.default_rng(0).uniform(size=(8, 9, channels))
    np.testing.assert_array_equal(total_variation_denoise(image),
                                  total_variation_denoise(image.mean(axis=2)))


@pytest.mark.parametrize("margin", [np.nan, np.inf, -np.inf])
def test_warp_refuses_a_margin_that_is_not_finite(margin):
    with pytest.raises(ValueError, match="margin"):
        nn.WARPLoss(margin=margin)


@pytest.mark.parametrize("shape", [(6, 1), (4,), (6, 3)])
def test_warp_refuses_a_target_that_does_not_fit_the_scores(shape):
    scores = Tensor(np.random.default_rng(0).normal(size=(6, 4)))
    with pytest.raises(ValueError, match="one label per row"):
        nn.WARPLoss(rng=0)(scores, np.ones(shape, int))


@pytest.mark.parametrize("ratio", [np.nan, -0.1, 1.5, np.inf])
def test_masked_autoencoder_refuses_a_ratio_outside_0_to_1(ratio):
    with pytest.raises(ValueError, match="mask_ratio"):
        nn.MaskedAutoEncoder(4, mask_ratio=ratio)


@pytest.mark.parametrize("ratio", [0.0, 1.0])
def test_masked_autoencoder_takes_the_ends_of_the_range(ratio):
    x = np.random.default_rng(0).uniform(size=(3, 4))
    assert np.isfinite(nn.MaskedAutoEncoder(4, mask_ratio=ratio, rng=0).loss(x).item())
