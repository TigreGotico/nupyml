"""Losses and activations where a power, an exponential or a product leaves the float range."""
from decimal import Decimal, localcontext

import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor

INF = np.inf


def value_and_slopes(f, x, *rest):
    x = Tensor(np.array(x, float), requires_grad=True)
    out = f(x, *rest)
    out.sum().backward()
    return out.data, x.grad


def tweedie(z, y, p):
    """The loss of one sample and its slope in ``z``, with 50 digits and any exponent."""
    with localcontext() as context:
        context.prec = 50
        z, y, p = Decimal(z), Decimal(y), Decimal(p)
        first, second = y * ((1 - p) * z).exp(), ((2 - p) * z).exp()
        return (float(2 * (second / (2 - p) - first / (1 - p))), float(2 * (second - first)))


@pytest.mark.parametrize("p", [1.5, 1.25])
@pytest.mark.parametrize("z, y", [
    (0.3, 0.0), (-1.2, 2.5), (4.0, 1.0), (-700.0, 0.0), (-746.0, 0.0), (-746.0, 1.0),
    (-3000.0, 0.0), (720.0, 1.0), (900.0, 0.0)])
def test_tweedie_against_decimal(z, y, p):
    value, slope = value_and_slopes(nn.TweedieLoss(p), [z], np.array([y]))
    expected = tweedie(z, y, p)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose([value, slope[0]], expected, rtol=1e-12)


def test_tweedie_slope_of_a_target_of_zero():
    target = Tensor(np.zeros(1), requires_grad=True)
    nn.TweedieLoss(1.5)(Tensor(np.array([0.6])), target).backward()
    assert target.grad[0] == pytest.approx(4 * np.exp(-0.3), rel=1e-12)


@pytest.mark.parametrize("q", [0.7, 0.3, 1.0])
def test_generalized_cross_entropy_against_the_formula(q):
    logits, target = np.random.RandomState(0).normal(size=(6, 3)) * 3, np.array([0, 1, 2, 2, 1, 0])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    true = p[np.arange(6), target]
    value, slope = value_and_slopes(nn.GeneralizedCrossEntropy(q), logits, target)
    assert value == pytest.approx(((1 - true ** q) / q).mean(), rel=1e-12)
    np.testing.assert_allclose(slope, -(true ** q)[:, None] * (np.eye(3)[target] - p) / 6,
                               rtol=1e-11)
    # a true class with a probability that is 0 as a float, but whose power is not
    value, slope = value_and_slopes(nn.GeneralizedCrossEntropy(q), [[1000.0, 0.0]], [1])
    assert value == pytest.approx(1 / q, rel=1e-12)
    np.testing.assert_allclose(slope, [[np.exp(-1000 * q), -np.exp(-1000 * q)]], rtol=1e-11)


def test_multi_similarity_against_the_formula():
    s, positive = np.array([0.9, 0.2, 0.7, -0.4, 0.55]), np.array([1, 1, 0, 0, 0])
    near, far = np.exp(-2 * (s[:2] - 0.5)), np.exp(50 * (s[2:] - 0.5))
    value, slope = value_and_slopes(nn.MultiSimilarityLoss(), s, positive)
    assert value.shape == ()
    assert value == pytest.approx(np.log(1 + near.sum()) / 2 + np.log(1 + far.sum()) / 50,
                                  rel=1e-12)
    np.testing.assert_allclose(slope, [*-near / (1 + near.sum()), *far / (1 + far.sum())],
                               rtol=1e-12)
    # one pair of a kind: the 1 in the logarithm does not count for a large exponent
    value, slope = value_and_slopes(nn.MultiSimilarityLoss(), [-800.0, 900.0], [1, 0])
    assert value == pytest.approx(800.5 + 899.5, rel=1e-12)
    np.testing.assert_allclose(slope, [-1, 1], rtol=1e-12)
    # no pair of a kind: its term is 0
    for kind, sign, scale in ((1, -1, 2), (0, 1, 50)):
        value, _ = value_and_slopes(nn.MultiSimilarityLoss(), [0.6], [kind])
        assert value == pytest.approx(np.log1p(np.exp(sign * scale * 0.1)) / scale, rel=1e-12)
