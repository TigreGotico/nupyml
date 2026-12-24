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


@pytest.mark.parametrize("loss", [nn.DiceLoss, nn.TverskyLoss, nn.IoULoss, nn.FocalTverskyLoss,
                                  nn.ActiveContourLoss, nn.BoundaryLoss])
def test_segmentation_losses_refuse_shapes_that_would_broadcast(loss):
    pred, mask = _data()
    with pytest.raises(ValueError, match="one shape"):
        loss()(Tensor(pred[:, None]), mask)


@pytest.mark.parametrize("shape", [(2, 1, 8, 9), (2, 8, 9), (8,)])
def test_total_variation_denoise_refuses_what_is_not_one_image(shape):
    with pytest.raises(ValueError, match="one image"):
        total_variation_denoise(np.zeros(shape))


@pytest.mark.parametrize("margin", [np.nan, np.inf, -np.inf])
def test_warp_refuses_a_margin_that_is_not_finite(margin):
    with pytest.raises(ValueError, match="margin"):
        nn.WARPLoss(margin=margin)


@pytest.mark.parametrize("ratio", [np.nan, -0.1, 1.5, np.inf])
def test_masked_autoencoder_refuses_a_ratio_outside_0_to_1(ratio):
    with pytest.raises(ValueError, match="mask_ratio"):
        nn.MaskedAutoEncoder(4, mask_ratio=ratio)


@pytest.mark.parametrize("ratio", [0.0, 1.0])
def test_masked_autoencoder_takes_the_ends_of_the_range(ratio):
    x = np.random.default_rng(0).uniform(size=(3, 4))
    assert np.isfinite(nn.MaskedAutoEncoder(4, mask_ratio=ratio, rng=0).loss(x).item())
