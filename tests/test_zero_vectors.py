"""A vector of zeros must not give NaN gradients where the code divides by a length.

The root of the squared length has an infinite slope at 0. Zeros occur in practice: a
blank input with zero biases, a layer whose ReLUs are all off, a constant feature.
"""
import numpy as np
import pytest

from nupyml.autograd import Tensor, functional, gradcheck
from nupyml.meta import MatchingNetwork
from nupyml.nn import (BYOL, AngularLoss, ArcFaceLoss, BarlowTwins, CapsuleLayer, CosFaceLoss,
                       InfoNCELoss, NeuralTuringMachine, ProxyAnchorLoss, SimSiam, SupConLoss)

LABELS = np.array([0, 0, 1, 1])


def rows(seed=0, d=5):
    return np.random.RandomState(seed).randn(4, d)


def with_zeros(seed=0):
    X = rows(seed)
    X[0] = 0
    return X


def memory_network(x):
    """A blank step first: with zero biases, its key is 0."""
    outputs = NeuralTuringMachine(4, 3, 5, 6, rng=0)([x * 0, x])
    return sum((o ** 2).sum() for o in outputs)


def matching_network(x):
    votes = MatchingNetwork()._attention_logits(x, Tensor(rows(1)), np.eye(2)[LABELS])
    return (votes * Tensor(rows(2, 2))).sum()


CASES = {
    "NeuralTuringMachine": memory_network,
    "MatchingNetwork": matching_network,
    "InfoNCELoss": lambda x: InfoNCELoss(0.5)(x, Tensor(rows(1))),
    "AngularLoss": lambda x: AngularLoss()(x, Tensor(rows(1)), Tensor(rows(2))),
    "CosFaceLoss": lambda x: CosFaceLoss(5, 2, rng=0)(x, LABELS),
    "ArcFaceLoss": lambda x: ArcFaceLoss(5, 2, rng=0)(x, LABELS),
    "SupConLoss": lambda x: SupConLoss(0.5)(x, LABELS),
    "ProxyAnchorLoss": lambda x: ProxyAnchorLoss(2, 5, alpha=2.0, rng=0)(x, LABELS),
    "BarlowTwins": lambda x: BarlowTwins(5, hidden=(6,), embed_dim=4, rng=0).loss(x, x * x),
    # these three hold a part of the graph constant, so gradcheck does not apply
    "CapsuleLayer": lambda x: (CapsuleLayer(1, 5, 2, 3, rng=0)(x.reshape(4, 1, 5)) ** 2).sum(),
    "SimSiam": lambda x: SimSiam(5, 6, 4, rng=0).loss(x, x * 2),
    "BYOL": lambda x: BYOL(5, hidden=(6,), embed_dim=4, proj_dim=3, rng=0).loss(x, x * 2),
}


@pytest.mark.parametrize("name", CASES)
def test_a_row_of_zeros_has_a_finite_gradient(name):
    x = Tensor(with_zeros(), requires_grad=True)
    CASES[name](x).backward()
    assert np.isfinite(x.grad).all()
    assert abs(x.grad).max() < 100


@pytest.mark.parametrize("name, loss", [
    ("InfoNCELoss", lambda x: InfoNCELoss(0.5)(Tensor(rows(1)), x)),
    ("AngularLoss positive", lambda x: AngularLoss()(Tensor(rows(1)), x, Tensor(rows(2)))),
    ("AngularLoss negative", lambda x: AngularLoss()(Tensor(rows(1)), Tensor(rows(2)), x)),
    ("MatchingNetwork support", lambda x: MatchingNetwork()._attention_logits(
        Tensor(rows(1)), x, np.eye(2)[LABELS]).sum()),
    ("NeuralTuringMachine memory", lambda x: NeuralTuringMachine(4, 5, 5, 6, rng=0)._address(
        x.reshape(1, 4, 5), Tensor(rows(1)[:1]))[0, 1]),
])
def test_a_row_of_zeros_in_the_other_argument(name, loss):
    x = Tensor(with_zeros(), requires_grad=True)
    loss(x).backward()
    assert np.isfinite(x.grad).all()
    assert abs(x.grad).max() < 100


@pytest.mark.parametrize("make", [lambda: CosFaceLoss(5, 2, rng=0), lambda: ArcFaceLoss(5, 2, rng=0)])
def test_a_class_weight_of_zeros_has_a_finite_gradient(make):
    model = make()
    model.weight.data[:, 0] = 0
    model(Tensor(rows()), LABELS).backward()
    assert np.isfinite(model.weight.grad).all()


def test_a_proxy_of_zeros_has_a_finite_gradient():
    model = ProxyAnchorLoss(2, 5, alpha=2.0, rng=0)
    model.proxies.data[0] = 0
    model(Tensor(rows()), LABELS).backward()
    assert np.isfinite(model.proxies.grad).all()


@pytest.mark.parametrize("views", [(np.ones((4, 5)), rows()), (rows(), np.ones((4, 5)))])
def test_a_constant_feature_has_a_finite_gradient(views):
    model = BarlowTwins(5, hidden=(6,), embed_dim=4, rng=0)
    model.loss(*map(Tensor, views)).backward()
    assert all(np.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("name", list(CASES)[:9])
def test_the_gradient_away_from_zero_is_the_slope(name):
    assert gradcheck(CASES[name], [Tensor(rows(), requires_grad=True)])


def test_the_gradient_at_zero_is_the_incoming_gradient():
    incoming = rows(3)
    x = Tensor(with_zeros(), requires_grad=True)
    (functional.normalize(x) * Tensor(incoming)).sum().backward()
    assert x.grad[0] == pytest.approx(incoming[0])


def test_info_nce_at_a_zero_anchor():
    """All cosines are 0 there, so the softmax is uniform and the gradient has a formula."""
    positives = rows(1)
    x = Tensor(with_zeros(), requires_grad=True)
    InfoNCELoss(0.5)(x, Tensor(positives)).backward()
    unit = positives / np.linalg.norm(positives, axis=1, keepdims=True)
    assert x.grad[0] == pytest.approx((unit.mean(axis=0) - unit[0]) / 0.5 / 4)


@pytest.mark.parametrize("size", [1.0, 1e-3, 1e-6])
def test_the_gradient_near_zero_is_the_slope(size):
    X = rows(3)
    X[0] *= size
    weights, others = Tensor(rows(4, 2)), Tensor(rows(5)[:2])

    def weighted(x):
        return (functional.pairwise_cosine(x, others) * weights).sum()

    assert gradcheck(weighted, [Tensor(X, requires_grad=True)], eps=1e-5 * size, rtol=1e-3)


def test_pairwise_cosine_equals_numpy():
    a, b = with_zeros(), np.random.RandomState(1).randn(2, 3, 5)
    got = functional.pairwise_cosine(Tensor(np.stack([a, 2 * a])), Tensor(b)).data
    for batch in range(2):
        for i in range(4):
            for j in range(3):
                length = np.linalg.norm(a[i]) * np.linalg.norm(b[batch, j])
                expected = a[i] @ b[batch, j] / length if i else 0
                assert got[batch, i, j] == pytest.approx(expected, abs=1e-7)


def test_normalize_keeps_float32():
    x = Tensor(with_zeros().astype(np.float32))
    assert functional.normalize(x, axis=0).dtype == np.float32


def test_sup_con_compares_the_directions_of_the_rows():
    """The loss is the mean, over anchors and their positives, of -log(softmax)."""
    X, terms = rows(6) * [[1], [10], [.1], [3]], []
    unit = X / np.linalg.norm(X, axis=1, keepdims=True)
    for a in range(4):
        others = [i for i in range(4) if i != a]
        scores = {i: np.exp(unit[a] @ unit[i] / 0.5) for i in others}
        positives = [i for i in others if LABELS[i] == LABELS[a]]
        terms.append(np.mean([-np.log(scores[i] / sum(scores.values())) for i in positives]))
    loss = SupConLoss(0.5)(Tensor(X), LABELS)
    assert float(loss.data) == pytest.approx(np.mean(terms))
