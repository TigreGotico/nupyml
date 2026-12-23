"""CTCLoss against the sum over all paths, and against values from PyTorch."""
import itertools

import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.autograd.functional import log_softmax


def spell(path, blank):
    """Merge the runs of a path, then remove the blanks."""
    return [k for k, _ in itertools.groupby(path) if k != blank]


def all_paths(logits, target, blank=0):
    """The loss and the gradient for the logits, by a sum over all K**T paths."""
    T, K = logits.shape
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    total, used = 0.0, np.zeros((T, K))
    for path in itertools.product(range(K), repeat=T):
        if spell(path, blank) == list(target):
            weight = np.prod(p[np.arange(T), path])
            total += weight
            used[np.arange(T), path] += weight
    if total == 0:
        return np.inf, np.full((T, K), np.nan)
    # d log(sum of products of softmax) / d logit
    return -np.log(total), p - used / total


def ctc(logits, targets, seed=None, input_lengths=None, target_lengths=None, **options):
    x = Tensor(logits, requires_grad=True)
    loss = nn.CTCLoss(**options)(log_softmax(x), targets, input_lengths, target_lengths)
    loss.backward(seed)
    return loss.data, x.grad


TARGETS = [[], [1], [1, 1], [1, 2], [2, 1, 2], [2, 2, 1]]


@pytest.mark.parametrize("blank", [0, 2])
@pytest.mark.parametrize("T", [1, 3, 5])
def test_none_gives_the_loss_and_gradient_of_each_sequence(T, blank):
    targets = [[(k + blank) % 3 for k in t] for t in TARGETS]
    logits = np.random.RandomState(T).normal(size=(T, len(targets), 3))
    seed = np.arange(1.0, len(targets) + 1)
    loss, grad = ctc(logits, targets, seed, blank=blank, reduction="none")
    for i, target in enumerate(targets):
        value, slope = all_paths(logits[:, i], target, blank)
        np.testing.assert_allclose(loss[i], value, rtol=1e-12)
        np.testing.assert_allclose(grad[:, i], seed[i] * slope, atol=1e-12)


@pytest.mark.parametrize("reduction, share", [("sum", 1.0), ("mean", 1 / 3)])
def test_the_reductions(reduction, share):
    logits = np.random.RandomState(0).normal(size=(4, 3, 3))
    targets = [[1], [1, 2], [2, 2]]
    loss, grad = ctc(logits, targets, reduction=reduction)
    expected = [all_paths(logits[:, i], t) for i, t in enumerate(targets)]
    assert loss == pytest.approx(share * sum(value for value, _ in expected), rel=1e-12)
    np.testing.assert_allclose(grad, share * np.stack([g for _, g in expected], axis=1),
                               atol=1e-12)


def test_an_impossible_target_has_an_infinite_loss():
    logits = np.random.RandomState(0).normal(size=(2, 2, 3))
    # "1 1" needs a blank between the labels, so two frames are too few
    loss, grad = ctc(logits, [[1, 1], [1, 2]], reduction="sum")
    assert loss == np.inf
    assert np.isnan(grad[:, 0]).all() and np.isfinite(grad[:, 1]).all()


@pytest.mark.parametrize("reduction, share", [("sum", 1.0), ("mean", 0.5)])
def test_zero_infinity_drops_the_impossible_sequence_only(reduction, share):
    logits = np.random.RandomState(0).normal(size=(2, 2, 3))
    loss, grad = ctc(logits, [[1, 1], [1, 2]], reduction=reduction, zero_infinity=True)
    value, slope = all_paths(logits[:, 1], [1, 2])
    assert loss == pytest.approx(share * value, rel=1e-12)
    assert not grad[:, 0].any()
    np.testing.assert_allclose(grad[:, 1], share * slope, atol=1e-12)


@pytest.mark.parametrize("zero_infinity", [False, True])
def test_nan_input_gives_nan(zero_infinity):
    # as torch.nn.functional.ctc_loss: zero_infinity replaces an infinite loss only
    logits = np.random.RandomState(0).normal(size=(3, 2, 3))
    logits[1, 0, 0] = np.nan
    loss, grad = ctc(logits, [[1], [1]], seed=np.ones(2), reduction="none",
                     zero_infinity=zero_infinity)
    assert np.isnan(loss[0]) and np.isnan(grad[:, 0]).all()
    value, slope = all_paths(logits[:, 1], [1])
    assert loss[1] == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(grad[:, 1], slope, atol=1e-12)


def test_the_lengths_cut_the_padding():
    logits = np.random.RandomState(1).normal(size=(5, 3, 3))
    padded, lengths, frames = np.array([[1, 2, 1], [2, 0, 0], [0, 0, 0]]), [3, 1, 0], [5, 4, 0]
    loss, grad = ctc(logits, padded, np.ones(3), frames, lengths, reduction="none")
    for i in range(2):
        value, slope = all_paths(logits[:frames[i], i], padded[i, :lengths[i]])
        assert loss[i] == pytest.approx(value, rel=1e-12)
        np.testing.assert_allclose(grad[:frames[i], i], slope, atol=1e-12)
        assert not grad[frames[i]:, i].any()
    assert loss[2] == 0                       # no frame spells the empty target


def test_no_frame_cannot_spell_a_label():
    logits = np.zeros((2, 1, 3))
    assert ctc(logits, [[1]], input_lengths=[0])[0] == np.inf


def test_values_of_pytorch():
    # torch 2.15: ctc_loss(x.log_softmax(-1), targets, [4, 3], lengths, reduction="none"),
    # then backward with the weights 1 and 2. The gradient is the one of the first frame.
    x = np.sin(np.arange(24.0)).reshape(4, 2, 3)
    loss, grad = ctc(x, [[1, 2, 0], [2, 2, 0]], [1.0, 2.0], [4, 3], [2, 2], reduction="none")
    np.testing.assert_allclose(loss, [1.3780015248256345, 4.217415939049282], rtol=1e-12)
    np.testing.assert_allclose(
        grad[0], [[-0.010035136921594127, -0.4178218141581335, 0.42785695107972765],
                  [1.1492459465953568, 0.468220249739364, -1.6174661963347208]], atol=1e-12)


def test_an_object_saved_without_zero_infinity_works():
    loss = nn.CTCLoss()
    del loss.__dict__["zero_infinity"]
    assert loss(np.log(np.full((2, 1, 2), 0.5)), [[1]]).item() == pytest.approx(-np.log(0.75))
