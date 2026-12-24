"""FastGRNN against equations 6 and 7 of Kusupati et al. (2018), written in numpy."""
import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, gradcheck


def logistic(a):
    return 1.0 / (1.0 + np.exp(-a))


def paper_states(x, h0, W, U, b_z, b_h, zeta, nu):
    """Equation 6 as printed: column vectors, one sequence, one step at a time."""
    h, out = h0, []
    for x_t in x:
        z = logistic(W @ x_t + U @ h + b_z)
        cand = np.tanh(W @ x_t + U @ h + b_h)
        h = (logistic(zeta) * (1 - z) + logistic(nu)) * cand + z * h
        out.append(h)
    return np.array(out)


def randomise(layer, seed):
    r = np.random.RandomState(seed)
    for p in layer.parameters():
        p.data = r.normal(size=p.data.shape)
    return layer


def column_weights(cell):
    """``W`` and ``U`` in the layout of the paper, ``(hidden, input)``."""
    W = cell.W.data if cell.w_rank is None else cell.W1.data @ cell.W2.data
    U = cell.U.data if cell.u_rank is None else cell.U1.data @ cell.U2.data
    return W.T, U.T


def expected(layer, x, h0):
    c = layer.cell
    W, U = column_weights(c)
    return np.array([paper_states(seq, state, W, U, c.b_z.data, c.b_h.data,
                                  c.zeta.data, c.nu.data) for seq, state in zip(x, h0)])


@pytest.mark.parametrize("ranks", [(None, None), (2, None), (None, 2), (1, 3)])
def test_states_match_the_equations_of_the_paper(ranks):
    layer = randomise(nn.FastGRNN(3, 4, *ranks, rng=0), 1)
    r = np.random.RandomState(2)
    x, h0 = r.normal(size=(2, 6, 3)), r.normal(size=(2, 4))
    out, final = layer(Tensor(x), h0=Tensor(h0))
    want = expected(layer, x, h0)
    np.testing.assert_allclose(out.data, want, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(final.data, want[:, -1], rtol=1e-12, atol=1e-14)
    out0, _ = layer(x)
    np.testing.assert_allclose(out0.data, expected(layer, x, np.zeros((2, 4))), rtol=1e-12,
                               atol=1e-14)


def test_cell_by_hand():
    cell = nn.FastGRNNCell(1, 1, rng=0)
    for p, value in ((cell.W, [[2.0]]), (cell.U, [[-1.0]]), (cell.b_z, [0.0]),
                     (cell.b_h, [0.5]), (cell.zeta, [0.0]), (cell.nu, [0.0])):
        p.data = np.array(value)
    # W x + U h = 2 * 0.5 - 1 * 1 = 0, so z = 1/2 and the candidate is tanh(0.5).
    got = cell(Tensor([[0.5]]), Tensor([[1.0]])).data
    np.testing.assert_allclose(got, [[(0.5 * 0.5 + 0.5) * np.tanh(0.5) + 0.5 * 1.0]], rtol=1e-15)


def test_gate_limits():
    cell = randomise(nn.FastGRNNCell(2, 3, rng=0), 4)
    r = np.random.RandomState(5)
    x, h = r.normal(size=(4, 2)), r.normal(size=(4, 3))
    cell.zeta.data, cell.nu.data = np.array([50.0]), np.array([-50.0])
    # A closed gate (z = 1) copies the state.
    cell.b_z.data = np.full(3, 60.0)
    np.testing.assert_allclose(cell(x, h).data, h, rtol=1e-12)
    # An open gate (z = 0) with zeta = 1 and nu = 0 is the plain tanh RNN.
    cell.b_z.data = np.full(3, -60.0)
    np.testing.assert_allclose(cell(x, h).data,
                               np.tanh(x @ cell.W.data + h @ cell.U.data + cell.b_h.data),
                               rtol=1e-12)


def test_parameter_count_and_initial_values():
    D, H, rw, ru = 10, 20, 3, 4
    count = lambda m: sum(p.data.size for p in m.parameters())
    assert count(nn.FastGRNN(D, H, rng=0)) == D * H + H * H + 2 * H + 2
    assert count(nn.FastGRNN(D, H, rw, ru, rng=0)) == rw * (D + H) + 2 * ru * H + 2 * H + 2
    cell = nn.FastGRNNCell(200, 100, rng=0)
    np.testing.assert_array_equal(cell.b_z.data, np.ones(100))
    np.testing.assert_array_equal(cell.b_h.data, np.ones(100))
    assert cell.zeta.data.item() == 1.0 and cell.nu.data.item() == -4.0
    assert cell.W.data.std() == pytest.approx(0.1, rel=0.05)
    assert cell.U.data.std() == pytest.approx(0.1, rel=0.05)


@pytest.mark.parametrize("ranks", [(None, None), (2, 2)])
def test_gradcheck_inputs_and_every_parameter(ranks):
    layer = randomise(nn.FastGRNN(3, 4, *ranks, rng=0), 6)
    r = np.random.RandomState(7)
    x = Tensor(r.normal(size=(2, 4, 3)), requires_grad=True)
    h0 = Tensor(r.normal(size=(2, 4)), requires_grad=True)
    w = r.normal(size=(2, 4, 4))
    inputs = [x, h0, *layer.parameters()]
    assert gradcheck(lambda *_: (layer(x, h0=h0, lengths=[4, 2])[0] * w).sum(), inputs,
                     eps=1e-5, rtol=1e-4, atol=1e-7)


def test_lengths_and_reverse():
    layer = randomise(nn.FastGRNN(3, 4, rng=0), 8)
    x = np.random.RandomState(9).normal(size=(2, 5, 3))
    x[1, 2:] = np.nan  # padding is never read
    zero = np.zeros((1, 4))
    out, final = layer(x, lengths=[5, 2])
    np.testing.assert_allclose(out.data[1, :2], expected(layer, x[1:, :2], zero)[0], rtol=1e-12)
    np.testing.assert_array_equal(out.data[1, 2:], 0.0)
    np.testing.assert_allclose(final.data[1], out.data[1, 1], rtol=1e-15)
    back, last = layer(x, lengths=[5, 2], reverse=True)
    want = expected(layer, x[1:, 1::-1], zero)[0]
    np.testing.assert_allclose(back.data[1, :2], want[::-1], rtol=1e-12)
    np.testing.assert_allclose(last.data[1], want[-1], rtol=1e-12)


def test_one_step_one_sample_and_empty_batch():
    layer = nn.FastGRNN(3, 4, rng=0)
    x = np.ones((1, 1, 3))
    np.testing.assert_allclose(layer(x)[0].data[:, 0], layer.cell(x[:, 0]).data, rtol=1e-15)
    out, final = layer(np.zeros((0, 5, 3)))
    assert out.shape == (0, 5, 4) and final.shape == (0, 4)


@pytest.mark.parametrize("call, message", [
    (lambda m: m(np.zeros((2, 3))), "x must have shape"),
    (lambda m: m(3.0, h0=np.zeros((1, 4))), "x must have shape"),
    (lambda m: m(np.zeros((2, 0, 3))), "x must have shape"),
    (lambda m: m(np.zeros((2, 5, 2))), "x must have shape"),
    (lambda m: m(np.full((2, 5, 3), np.nan)), "NaN"),
    (lambda m: m(np.full((2, 5, 3), np.inf)), "NaN"),
    (lambda m: m(np.zeros((2, 5, 3)), h0=np.zeros((1, 4))), "h0 must have shape"),
    (lambda m: m(np.zeros((2, 5, 3)), h0=np.full((2, 4), np.nan)), "NaN"),
    (lambda m: m(np.zeros((2, 5, 3)), lengths=[6, 1]), "lengths"),
    (lambda m: m.cell(np.zeros((2, 5, 3))), "x must have shape"),
    (lambda m: m.cell(np.zeros((2, 2))), "x must have shape"),
    (lambda m: m.cell(np.zeros((2, 3)), np.zeros((2, 5))), "h must have shape"),
    (lambda m: m.cell(np.full((2, 3), np.nan)), "NaN"),
])
def test_bad_input_raises(call, message):
    with pytest.raises(ValueError, match=message):
        call(nn.FastGRNN(3, 4, rng=0))


@pytest.mark.parametrize("ranks", [{"w_rank": 0}, {"u_rank": -1}])
def test_bad_rank_raises(ranks):
    with pytest.raises(ValueError, match="at least 1"):
        nn.FastGRNN(3, 4, **ranks)


def test_float32_after_astype():
    layer = nn.FastGRNN(3, 4, w_rank=2, rng=0).astype(np.float32)
    x = Tensor(np.ones((2, 3, 3), dtype=np.float32), requires_grad=True)
    out, final = layer(x)
    assert out.data.dtype == final.data.dtype == np.float32
    out.sum().backward()
    assert x.grad.dtype == np.float32
    assert layer.cell(x[:, 0]).data.dtype == np.float32


def test_seed_and_save_load(tmp_path):
    x = np.random.RandomState(0).normal(size=(2, 4, 3))
    a = nn.FastGRNN(3, 4, 2, 2, rng=3)
    np.testing.assert_array_equal(a(x)[0].data, nn.FastGRNN(3, 4, 2, 2, rng=3)(x)[0].data)
    other = nn.FastGRNN(3, 4, 2, 2, rng=4)
    assert not np.array_equal(a(x)[0].data, other(x)[0].data)
    a.save(tmp_path / "w.npz")
    other.load(tmp_path / "w.npz")
    np.testing.assert_array_equal(other(x)[0].data, a(x)[0].data)


def test_learns_to_remember_the_first_step():
    """The label is the sign at step 1; the 14 later steps are zero."""
    r = np.random.RandomState(0)
    y = r.randint(2, size=64)
    x = np.zeros((64, 15, 1))
    x[:, 0, 0] = 2 * y - 1
    layer, head = nn.FastGRNN(1, 4, rng=0), nn.Linear(4, 2, rng=1)
    opt = nn.Adam([*layer.parameters(), *head.parameters()], lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(150):
        opt.zero_grad()
        loss_fn(head(layer(x)[1]), y).backward()
        opt.step()
    assert (head(layer(x)[1]).data.argmax(axis=1) == y).all()
