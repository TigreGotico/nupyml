"""J10: losses v4 -- soft-DTW, evidential, seesaw, RankNet, boundary.

Soft-DTW ranks a warped copy below an unrelated series and is differentiable;
the evidential loss is lower for a correct high-evidence prediction and reports
high uncertainty when evidence is scarce; RankNet scores a correctly-ordered batch
below a mis-ordered one; the boundary loss rewards predicting inside the object.
"""
import numpy as np
import pytest
from scipy.special import logsumexp

from nupyml.autograd import Tensor, gradcheck
from nupyml.nn import (soft_dtw, EvidentialLoss, SeesawLoss, RankNetLoss,
                       BoundaryLoss)


def test_soft_dtw_ranks_warp_below_unrelated_and_backprops():
    a = np.sin(np.linspace(0, 3, 15))
    warp = np.sin(np.linspace(0.3, 3.3, 15))          # same shape, shifted
    other = np.cos(np.linspace(0, 3, 15)) * 3
    d_warp = float(soft_dtw(a, warp, gamma=0.5).data)
    d_other = float(soft_dtw(a, other, gamma=0.5).data)
    assert d_warp < d_other                            # warping tolerated
    t = Tensor(a, requires_grad=True)
    soft_dtw(t, Tensor(other), gamma=0.5).backward()
    assert t.grad is not None and np.all(np.isfinite(t.grad))


def test_evidential_loss_and_uncertainty():
    ev = EvidentialLoss(3)
    correct = np.array([[10., 0, 0]])
    wrong = np.array([[0., 0, 10]])
    assert ev(Tensor(correct), [0]).data < ev(Tensor(wrong), [0]).data
    # scarce evidence -> high vacuity; abundant evidence -> low
    assert ev.uncertainty(np.array([[0.1, 0, 0.1]]))[0] > 0.8
    assert ev.uncertainty(np.array([[20., 0, 0]]))[0] < 0.2
    t = Tensor(correct, requires_grad=True)
    ev(t, [0]).backward()
    assert t.grad is not None


def _alignment_costs(x, y, i=0, j=0):
    """The cost of each warping path from (i, j) to the end."""
    here = (x[i] - y[j]) ** 2
    if i == len(x) - 1 and j == len(y) - 1:
        return [here]
    return [here + rest for a, b in [(1, 0), (0, 1), (1, 1)]
            if i + a < len(x) and j + b < len(y)
            for rest in _alignment_costs(x, y, i + a, j + b)]


@pytest.mark.parametrize("scale, gamma", [(1.0, 1.0), (1.0, 0.01), (40.0, 1.0), (1e4, 1.0), (1e6, 1.0)])
def test_soft_dtw_is_the_soft_minimum_over_all_paths(scale, gamma):
    x, y = scale * np.array([0.0, 1.0, 0.5]), scale * np.array([2.0, 3.0, 2.0, 4.0])
    costs = np.array(_alignment_costs(x, y))
    expected = -gamma * logsumexp(-costs / gamma)
    a, b = Tensor(x, requires_grad=True), Tensor(y, requires_grad=True)
    out = soft_dtw(a, b, gamma=gamma)
    assert out.item() == pytest.approx(expected, rel=1e-12)
    out.backward()
    assert np.isfinite(a.grad).all() and np.isfinite(b.grad).all()
    if scale == gamma == 1:
        gradcheck(lambda a, b: soft_dtw(a, b), [a, b])


@pytest.mark.parametrize("p, q", [(0.8, 2.0), (0.8, 0.0), (0.0, 1.5)])
def test_seesaw_loss_by_the_equations_of_the_paper(p, q):
    counts, target = np.array([500, 40, 3]), np.array([0, 1, 2, 0])
    z = np.array([[2.0, 1.0, 3.0], [1.5, 0.2, -1.0], [0.1, 0.3, 0.2], [4.0, 1.0, 0.0]])
    seen, prob = counts + 1.0, np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    losses, slope = [], np.zeros_like(z)
    for n, i in enumerate(target):
        factor = [1.0 if j == i else min(1, seen[j] / seen[i]) ** p
                  * max(1, prob[n, j] / prob[n, i]) ** q for j in range(3)]
        share = factor * np.exp(z[n]) / (factor * np.exp(z[n])).sum()
        losses.append(-np.log(share[i]))
        slope[n] = (share - np.eye(3)[i]) / len(z)
    logits = Tensor(z, requires_grad=True)
    loss = SeesawLoss(counts, p=p, q=q)(logits, target)
    loss.backward()
    assert loss.item() == pytest.approx(np.mean(losses), rel=1e-12)
    np.testing.assert_allclose(logits.grad, slope, rtol=1e-9, atol=1e-12)


def test_seesaw_loss_defaults():
    loss = SeesawLoss([5, 5])
    assert (loss.p, loss.q) == (0.8, 2.0)          # the values of the paper
    del loss.q                                     # an object saved without the parameter
    assert loss(np.array([[0.0, 1.0]]), [0]).item() == pytest.approx(np.log(1 + np.e))


def test_seesaw_loss_runs_and_backprops():
    ss = SeesawLoss(class_counts=[1000, 10])
    logits = Tensor(np.array([[2.0, 1.0]]), requires_grad=True)
    loss = ss(logits, [1])                             # a rare-class sample
    assert loss.data > 0
    loss.backward()
    assert logits.grad is not None


def test_ranknet_orders_pairs():
    rn = RankNetLoss()
    good = rn(Tensor(np.array([3., 4., 5.])),
              Tensor(np.array([1., 2., 3.])), [1, 1, 1])
    bad = rn(Tensor(np.array([1., 2., 3.])),
             Tensor(np.array([3., 4., 5.])), [1, 1, 1])
    assert good.data < bad.data                        # correct order -> lower loss
    t = Tensor(np.array([1., 2., 3.]), requires_grad=True)
    rn(t, Tensor(np.array([3., 4., 5.])), [1, 1, 1]).backward()
    assert t.grad is not None


def test_boundary_loss_rewards_predicting_inside():
    mask = np.zeros((20, 20)); mask[5:15, 5:15] = 1
    bl = BoundaryLoss()
    inside = float(bl(Tensor(mask), mask).data)        # predict the object
    outside = float(bl(Tensor(1 - mask), mask).data)   # predict the background
    assert inside < outside
    t = Tensor(mask.astype(float), requires_grad=True)
    bl(t, mask).backward()
    assert t.grad is not None
