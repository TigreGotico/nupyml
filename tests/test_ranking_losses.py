"""GE2E, WARP and WSABIE, permutation invariant and LDAM losses."""
import itertools

import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck
from nupyml.utils.estimator_checks import check_estimator


def cosine(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def ge2e_by_loops(e, w, b, method):
    """Equations (5) to (10) of the paper, one utterance at a time."""
    n, m, _ = e.shape
    unit = e / np.linalg.norm(e, axis=-1, keepdims=True)
    losses = []
    for j, i in itertools.product(range(n), range(m)):
        centroids = [unit[k].mean(0) if k != j else
                     np.mean([unit[j, u] for u in range(m) if u != i], axis=0)
                     for k in range(n)]
        S = np.array([w * cosine(unit[j, i], c) + b for c in centroids])
        if method == "softmax":
            losses.append(-S[j] + np.log(np.exp(S).sum()))
        else:
            p = 1 / (1 + np.exp(-S))
            losses.append(1 - p[j] + max(p[k] for k in range(n) if k != j))
    return np.mean(losses)


@pytest.mark.parametrize("method", ["softmax", "contrast"])
def test_ge2e_matches_the_loops(method):
    e = np.random.RandomState(0).normal(size=(3, 4, 5))
    loss = nn.GE2ELoss(method=method)
    assert loss(Tensor(e)).item() == pytest.approx(ge2e_by_loops(e, 10, -5, method))
    assert gradcheck(lambda x, w, b: loss(x), [Tensor(e, requires_grad=True), loss.w, loss.b],
                     rtol=1e-3, atol=1e-5)
    assert set(loss.state_dict()) == {"w", "b"}
    with pytest.raises(ValueError):
        loss(Tensor(e[:, :1]))


def test_ge2e_is_low_for_separate_speakers():
    e = np.repeat(np.eye(3)[:, None], 4, axis=1)
    e += np.random.RandomState(0).normal(scale=1e-3, size=e.shape)
    assert nn.GE2ELoss()(Tensor(e)).item() < 1e-3
    assert nn.GE2ELoss()(Tensor(e.reshape(2, 6, 3))).item() > 0.3


def warp_expectation(scores, positive, margin):
    """Enumerate the number of draws: the law of the sampler of the paper."""
    wrong = [s for i, s in enumerate(scores) if i != positive]
    n = len(wrong)
    violating = [margin - scores[positive] + s for s in wrong if margin - scores[positive] + s > 0]
    p = len(violating) / n
    return sum((1 - p) ** (t - 1) * p * sum(1 / k for k in range(1, n // t + 1))
               * np.mean(violating) for t in range(1, n + 1)) if violating else 0.0


def test_warp_loss_has_the_expectation_of_the_sampler():
    scores = np.array([0.5, 1.0, -2.0, 0.0, 2.0, -3.0, -1.0, 0.2])
    loss = nn.WARPLoss(margin=1.0, rng=0)
    draws = [loss(Tensor(np.tile(scores, (500, 1))), np.zeros(500, int)).item()
             for _ in range(20)]
    assert np.mean(draws) == pytest.approx(warp_expectation(scores, 0, 1.0), rel=0.02)


def test_warp_loss_values_and_gradient():
    # one wrong label: rank 1, weight 1, plain hinge
    scores = Tensor(np.array([[1.0, 0.5]]), requires_grad=True)
    value = nn.WARPLoss(rng=0)(scores, [0])
    assert value.item() == pytest.approx(0.5)
    value.backward()
    assert scores.grad.tolist() == [[-1, 1]]
    # no violation: no loss and a zero gradient
    scores = Tensor(np.array([[5.0, 0.0, 0.0]]), requires_grad=True)
    value = nn.WARPLoss(rng=0)(scores, [0])
    value.backward()
    assert value.item() == 0 and not scores.grad.any()
    # two positives of four, both wrong labels violate: one draw, rank 2, weight 1.5
    both = nn.WARPLoss(rng=0)(Tensor(np.zeros((1, 4))), np.array([[1, 1, 0, 0]]))
    assert both.item() == pytest.approx(1.5)
    assert nn.WARPLoss(rng=0)(Tensor(np.zeros((1, 2))), np.array([[1, 1]])).item() == 0
    x = np.random.RandomState(0).normal(size=(4, 6))
    assert gradcheck(lambda s: nn.WARPLoss(rng=1)(s, [0, 1, 2, 3]), [Tensor(x, requires_grad=True)])


@pytest.mark.parametrize("seed", range(3))
def test_permutation_invariant_loss_matches_enumeration(seed):
    rng = np.random.RandomState(seed)
    est, true = rng.normal(size=(4, 3, 7)), rng.normal(size=(4, 3, 7))
    loss = nn.PermutationInvariantLoss()
    best = [min(itertools.permutations(range(3)),
                key=lambda p: ((est[b] - true[b][list(p)]) ** 2).mean()) for b in range(4)]
    expected = np.mean([((est[b] - true[b][list(best[b])]) ** 2).mean() for b in range(4)])
    assert loss(Tensor(est), true).item() == pytest.approx(expected)
    assert loss.last_permutation_.tolist() == [list(p) for p in best]
    assert gradcheck(lambda e: loss(e, true), [Tensor(est, requires_grad=True)])


def test_permutation_invariant_loss_with_another_pair_loss():
    true = np.array([[[1.0, 2.0], [30.0, 40.0]]])
    loss = nn.PermutationInvariantLoss(lambda e, t: (e - t).abs())
    assert loss(Tensor(true[:, ::-1].copy()), true).item() == 0
    assert loss.last_permutation_.tolist() == [[1, 0]]
    scalar = nn.PermutationInvariantLoss()
    assert scalar(Tensor(np.array([[2.0, 0.0]])), np.array([[0.0, 2.0]])).item() == 0
    with pytest.raises(ValueError):
        scalar(Tensor(np.zeros((1, 2))), np.zeros((1, 3)))


def test_ldam_loss_matches_torch():
    """Values of ``torch.nn.functional.cross_entropy`` (torch 2.16.0) on the shifted logits."""
    x = np.random.RandomState(0).normal(size=(5, 3))
    y = [0, 1, 2, 2, 0]
    loss = nn.LDAMLoss([100, 10, 2])
    assert loss.margins[2] == pytest.approx(0.5) and loss.margins[0] == pytest.approx(0.5 / 50 ** 0.25)
    logits = Tensor(x, requires_grad=True)
    value = loss(logits, y)
    assert value.item() == pytest.approx(1.0741359005977356)
    value.backward()
    np.testing.assert_allclose(logits.grad, [
        [-0.09240695, 0.03319805, 0.0592089], [0.13048001, -0.13570289, 0.00522288],
        [0.12953893, 0.04305747, -0.17259641], [0.05733388, 0.04391855, -0.10125243],
        [-0.12049693, 0.05062589, 0.06987104]], atol=1e-8)
    weighted = nn.LDAMLoss([100, 10, 2], scale=30, weight=[0.2, 1.0, 3.0])
    assert weighted(Tensor(x), y).item() == pytest.approx(21.76120631075884)
    assert gradcheck(lambda a: loss(a, y), [Tensor(x, requires_grad=True)])
    with pytest.raises(ValueError):
        nn.LDAMLoss([3, 0])


def ring(seed=0, n=240, k=6):
    """``k`` labels around the origin, which a dot product can separate."""
    rng = np.random.RandomState(seed)
    y = rng.randint(k, size=n)
    angles = 2 * np.pi * y / k
    X = 3 * np.column_stack([np.cos(angles), np.sin(angles)]) + rng.normal(scale=0.4, size=(n, 2))
    return X, y


def test_wsabie_learns_and_keeps_the_norm_bound():
    X, y = ring()
    model = nn.WSABIEClassifier(n_components=8, max_iter=20, max_norm=2.0, random_state=0)
    model.fit(X, np.array(list("abcdef"))[y])
    assert model.score(X, np.array(list("abcdef"))[y]) > 0.95
    assert np.linalg.norm(model.projection_, axis=0).max() <= 2 + 1e-9
    assert np.linalg.norm(model.label_embeddings_, axis=1).max() <= 2 + 1e-9
    assert model.decision_function(X).shape == (240, 6)
    again = nn.WSABIEClassifier(n_components=8, max_iter=20, max_norm=2.0, random_state=0)
    np.testing.assert_array_equal(again.fit(X, y).projection_, model.projection_)


def test_wsabie_save_and_load(tmp_path):
    import nupyml
    X, y = ring()
    model = nn.WSABIEClassifier(n_components=4, max_iter=2, random_state=0).fit(X, y)
    nupyml.save(model, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(loaded.decision_function(X), model.decision_function(X))


def test_wsabie_estimator_contract():
    check_estimator(nn.WSABIEClassifier(random_state=0, max_iter=10))
    X, y = ring(k=2)
    model = nn.WSABIEClassifier(random_state=0).fit(X, y)
    assert model.decision_function(X).shape == (240,) and model.score(X, y) > 0.95
    assert nn.WSABIEClassifier().fit(X, np.zeros(240)).predict(X[:2]).tolist() == [0, 0]


def test_wsabie_step_is_the_gradient_of_the_hinge():
    """One epoch on two labels against steps by the tape on the same hinge."""
    X, y = np.array([[1.0, 2.0, -1.0], [-0.5, 1.0, 3.0]]), [0, 1]
    d, rate, margin = 4, 0.1, 50.0
    rng = np.random.RandomState(0)
    V = Tensor(rng.normal(0, 1 / np.sqrt(d), (d, 3)), requires_grad=True)
    W = Tensor(rng.normal(0, 1 / np.sqrt(d), (2, d)), requires_grad=True)
    for i in rng.permutation(2):
        V.zero_grad(), W.zero_grad()
        scores = W @ (V @ X[i])
        (margin - scores[int(i)] + scores[1 - int(i)]).backward()
        V.data -= rate * V.grad
        W.data -= rate * W.grad
    model = nn.WSABIEClassifier(n_components=d, margin=margin, learning_rate=rate,
                                max_norm=1e6, max_iter=1, random_state=0).fit(X, y)
    np.testing.assert_allclose(model.projection_, V.data)
    np.testing.assert_allclose(model.label_embeddings_, W.data)


def test_warp_loss_is_a_mean_over_all_labels():
    """Row 0 violates with rank 1, hinge 1 - 0 + 5; row 1 has no violation."""
    scores = Tensor(np.array([[0.0, 5.0], [10.0, 0.0]]))
    assert nn.WARPLoss(rng=0)(scores, np.array([0, 0])).item() == pytest.approx(3.0)


def test_ge2e_keeps_w_positive():
    x = Tensor(np.random.RandomState(0).normal(size=(3, 4, 5)))
    below, floor = nn.GE2ELoss(init_w=-7.0), nn.GE2ELoss(init_w=1e-6)
    assert below(x).item() == floor(x).item()


def test_wsabie_bounds_the_feature_vectors():
    X, y = ring()
    model = nn.WSABIEClassifier(n_components=8, max_iter=2, max_norm=0.1,
                                random_state=0).fit(X, y)
    assert np.linalg.norm(model.projection_, axis=0).max() <= 0.1 + 1e-9


def test_wsabie_rank_weight_with_three_labels():
    """A large margin makes the first draw violate: rank 2, weight 1 + 1/2.

    The draw picks one of two wrong labels in each of three steps, so the fit
    equals one of the 8 runs by the tape.
    """
    X = np.array([[1.0, 2.0, -1.0], [-0.5, 1.0, 3.0], [2.0, -1.0, 0.5]])
    d, rate, margin = 4, 0.1, 50.0
    model = nn.WSABIEClassifier(n_components=d, margin=margin, learning_rate=rate,
                                max_norm=1e6, max_iter=1, random_state=0).fit(X, [0, 1, 2])
    runs = []
    for negatives in itertools.product(range(2), repeat=3):
        rng = np.random.RandomState(0)
        V = Tensor(rng.normal(0, 1 / np.sqrt(d), (d, 3)), requires_grad=True)
        W = Tensor(rng.normal(0, 1 / np.sqrt(d), (3, d)), requires_grad=True)
        order = rng.permutation(3)
        for i, pick in zip(order, negatives):
            i = int(i)
            j = [label for label in range(3) if label != i][pick]
            V.zero_grad(), W.zero_grad()
            scores = W @ (V @ X[i])
            (margin - scores[i] + scores[j]).backward()
            V.data -= 1.5 * rate * V.grad
            W.data -= 1.5 * rate * W.grad
        runs.append(np.abs(model.label_embeddings_ - W.data).max())
    assert min(runs) < 1e-10
