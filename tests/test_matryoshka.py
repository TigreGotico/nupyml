"""Matryoshka loss and encoder against closed forms and plain numpy loops."""
import numpy as np
import pytest
from scipy.special import logsumexp

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck

DIMS = (2, 4, 8)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def info_nce(a, p, tau):
    sim = unit(a) @ unit(p).T / tau
    return -np.mean(np.diag(sim) - logsumexp(sim, axis=1))


def data(seed=0, n=5, d=8):
    rng = np.random.RandomState(seed)
    return rng.randn(n, d), rng.randn(n, d), rng.randn(n, d)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_equal_vectors_give_the_sum_of_weights_times_log_n(n):
    # All similarities are equal, so each size gives the loss log(n).
    x = np.tile(np.arange(1.0, 9.0), (n, 1))
    loss = nn.MatryoshkaLoss(nn.InfoNCELoss(0.5), DIMS, weights=[1.0, 2.0, 4.0])
    assert loss(x, x).item() == pytest.approx(7.0 * np.log(n), abs=1e-9)


def test_equal_triplets_give_the_sum_of_weights_times_margin():
    x = np.ones((3, 8))
    loss = nn.MatryoshkaLoss(nn.TripletLoss(margin=0.3), DIMS, weights=[3, 0, 1])
    assert loss(x, x, x).item() == pytest.approx(1.2)


@pytest.mark.parametrize("weights", [None, [0.5, 2.0, 1.5]])
def test_info_nce_equals_a_numpy_sum_over_prefixes(weights):
    a, p, _ = data()
    c = [1, 1, 1] if weights is None else weights
    want = sum(w * info_nce(a[:, :m], p[:, :m], 0.2) for m, w in zip(DIMS, c))
    got = nn.MatryoshkaLoss(nn.InfoNCELoss(0.2), DIMS, weights)(a, p)
    assert got.item() == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("normalize", [False, True])
def test_triplet_normalises_each_prefix_on_request(normalize):
    a, p, n = data(1)
    want = 0.0
    for m in DIMS:
        x, y, z = a[:, :m], p[:, :m], n[:, :m]
        if normalize:
            x, y, z = unit(x), unit(y), unit(z)
        d = ((x - y) ** 2).sum(1) - ((x - z) ** 2).sum(1) + 1.0
        want += np.maximum(d, 0).mean()
    got = nn.MatryoshkaLoss(nn.TripletLoss(1.0), DIMS, normalize=normalize)(a, p, n)
    assert got.item() == pytest.approx(want, rel=1e-9)


def test_target_goes_to_the_loss_uncut():
    z, _, _ = data(2, n=6)
    labels = np.array([0, 0, 1, 1, 2, 2])
    want = 0.0
    for m in DIMS:
        sim = unit(z[:, :m]) @ unit(z[:, :m]).T / 0.5
        for i in range(6):
            others = [k for k in range(6) if k != i]
            partner = i ^ 1
            want -= (sim[i, partner] - logsumexp(sim[i, others])) / 6
    got = nn.MatryoshkaLoss(nn.SupConLoss(0.5), DIMS)(z, target=labels)
    assert got.item() == pytest.approx(want, rel=1e-9)


def test_three_dimensional_embeddings_are_cut_on_the_last_axis():
    rng = np.random.RandomState(3)
    a, b = rng.randn(2, 3, 8), rng.randn(2, 3, 8)
    got = nn.MatryoshkaLoss(nn.MSELoss(), [3])(a, b)
    assert got.item() == pytest.approx(np.mean((a[..., :3] - b[..., :3]) ** 2))


def test_gradient_matches_finite_differences():
    a, p, _ = data(4, n=3, d=4)
    loss = nn.MatryoshkaLoss(nn.InfoNCELoss(0.5), (1, 2, 4), [1.0, 0.5, 2.0],
                             normalize=True)
    assert gradcheck(lambda x, y: loss(x, y), [Tensor(a, requires_grad=True),
                                             Tensor(p, requires_grad=True)])


def test_values_after_the_largest_size_get_no_gradient():
    a, p, _ = data(5)
    x = Tensor(a, requires_grad=True)
    nn.MatryoshkaLoss(nn.InfoNCELoss(), [2, 4])(x, p).backward()
    assert np.all(x.grad[:, 4:] == 0)
    assert np.all(np.abs(x.grad[:, :4]).sum(axis=0) > 0)


def test_float32_stays_float32():
    a, p, _ = data()
    a, p = a.astype(np.float32), p.astype(np.float32)
    loss = nn.MatryoshkaLoss(nn.InfoNCELoss(), DIMS, normalize=True)
    assert loss(a, p).data.dtype == np.float32
    enc = nn.MatryoshkaEncoder(nn.Linear(8, 6, rng=0).astype(np.float32), 3)
    assert enc(a).data.dtype == np.float32


@pytest.mark.parametrize("kwargs", [
    {"dims": []}, {"dims": [0]}, {"dims": [-2]}, {"dims": [2.0]}, {"dims": [True]},
    {"dims": [2, 2]}, {"dims": [2], "weights": [1, 1]}, {"dims": [2], "weights": [-1]},
    {"dims": [2], "weights": [np.nan]},
])
def test_bad_settings_raise(kwargs):
    with pytest.raises(ValueError):
        nn.MatryoshkaLoss(nn.InfoNCELoss(), **kwargs)


@pytest.mark.parametrize("args, match", [
    ((), "at least one"),
    ((np.ones(8), np.ones(8)), "shape"),
    ((np.ones((0, 8)), np.ones((0, 8))), "non-empty"),
    ((np.ones((2, 8)), np.ones((2, 9))), "one d"),
    ((np.ones((2, 4)), np.ones((2, 4))), "exceed"),
    ((np.full((2, 8), np.nan), np.ones((2, 8))), "NaN"),
    ((np.ones((2, 8)), np.full((2, 8), np.inf)), "NaN"),
])
def test_bad_embeddings_raise(args, match):
    with pytest.raises(ValueError, match=match):
        nn.MatryoshkaLoss(nn.InfoNCELoss(), DIMS)(*args)


def test_zero_vectors_give_a_finite_loss_and_gradient():
    x = Tensor(np.zeros((3, 8)), requires_grad=True)
    value = nn.MatryoshkaLoss(nn.InfoNCELoss(), DIMS)(x, x)
    value.backward()
    assert value.item() == pytest.approx(3 * np.log(3))
    assert np.isfinite(x.grad).all()


@pytest.mark.parametrize("normalize", [True, False])
def test_encoder_keeps_the_first_values(normalize):
    linear = nn.Linear(5, 8, rng=0)
    x = np.random.RandomState(6).randn(4, 5)
    want = (x @ linear.weight.data + linear.bias.data)[:, :3]
    if normalize:
        want = unit(want)
    got = nn.MatryoshkaEncoder(linear, 3, normalize=normalize)(x)
    np.testing.assert_allclose(got.data, want, rtol=1e-9)


@pytest.mark.parametrize("dim", [0, -1, 1.5, True])
def test_encoder_rejects_a_bad_dim(dim):
    with pytest.raises(ValueError, match="positive integer"):
        nn.MatryoshkaEncoder(nn.Linear(2, 2, rng=0), dim)


def test_encoder_rejects_a_short_or_nan_output():
    with pytest.raises(ValueError, match="exceeds"):
        nn.MatryoshkaEncoder(nn.Linear(2, 3, rng=0), 4)(np.ones((1, 2)))
    with pytest.raises(ValueError, match="NaN"):
        nn.MatryoshkaEncoder(nn.Linear(2, 3, rng=0), 2)(np.full((1, 2), np.nan))


def test_save_load_and_seed(tmp_path):
    def build(seed):
        return nn.MatryoshkaEncoder(nn.Linear(5, 8, rng=seed), 4)

    x = np.random.RandomState(7).randn(3, 5)
    model = build(0)
    assert np.array_equal(model(x).data, build(0)(x).data)
    assert not np.array_equal(model(x).data, build(1)(x).data)
    path = tmp_path / "encoder.npz"
    model.save(path)
    other = build(1)
    other.load(path)
    assert np.array_equal(other(x).data, model(x).data)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_short_prefixes_are_better_than_after_training_at_full_size_only(seed):
    rng = np.random.RandomState(seed)
    hidden = rng.randn(32, 6)
    a, p = hidden + 0.05 * rng.randn(32, 6), hidden + 0.05 * rng.randn(32, 6)

    def errors(dims):
        encoder = nn.Sequential(nn.Linear(6, 16, rng=seed), nn.Tanh(),
                                nn.Linear(16, 8, rng=seed + 1))
        net = nn.SiameseNetwork(encoder)
        loss = nn.MatryoshkaLoss(nn.InfoNCELoss(0.2), dims)
        opt = nn.Adam(net.parameters(), lr=0.02)
        for _ in range(150):
            opt.zero_grad()
            loss(*net(a, p)).backward()
            opt.step()
        return [info_nce(encoder(Tensor(a)).data[:, :m], encoder(Tensor(p)).data[:, :m], 0.2)
                for m in (2, 4)]

    plain, nested = errors([8]), errors(DIMS)
    assert nested[0] < plain[0]
    assert nested[1] < 0.95 * plain[1]
