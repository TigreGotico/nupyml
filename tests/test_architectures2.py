"""H1: neural architectures v2 -- sets, graphs, efficient attention, ODE, SSM, KAN.

Each is held to its structural property: DeepSets/SetTransformer are permutation-
invariant and learn a set function; GIN distinguishes non-isomorphic graphs;
linear attention and Neural ODE train with flowing gradients; the state-space
model carries information across a long sequence; KAN's learnable splines fit a
nonlinearity a single linear layer cannot.
"""
import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor


def _fit(model, forward, target, params, steps=200, lr=0.01):
    opt = nn.Adam(params, lr=lr)
    first = None
    for i in range(steps):
        opt.zero_grad()
        loss = ((forward() - Tensor(target)) ** 2).mean()
        if i == 0:
            first = float(loss.data)
        loss.backward()
        opt.step()
    return first, float(loss.data)


# --- DeepSets / SetTransformer -------------------------------------------

def test_deepsets_learns_set_sum_and_is_permutation_invariant():
    rng = np.random.RandomState(0)
    X = rng.uniform(0, 1, (200, 5, 3))
    y = X.sum(axis=(1, 2))                             # a symmetric target
    ds = nn.DeepSets(3, hidden=32, out_dim=1, rng=0)
    first, last = _fit(ds, lambda: ds(X)[:, 0], y, ds.parameters(), steps=250)
    assert last < first and last < 0.05
    # shuffling a set's elements leaves the output unchanged
    Xp = X[:1].copy(); Xp[0] = X[0, [4, 3, 2, 1, 0]]
    assert np.allclose(ds(X[:1]).data, ds(Xp).data, atol=1e-5)


def test_set_transformer_is_permutation_invariant():
    rng = np.random.RandomState(0)
    st = nn.SetTransformer(3, embed_dim=16, out_dim=2, rng=0)
    X = rng.randn(1, 6, 3)
    Xp = X[:, [5, 0, 3, 1, 4, 2]]
    assert st(X).shape == (1, 2)
    assert np.allclose(st(X).data, st(Xp).data, atol=1e-5)


# --- GIN ------------------------------------------------------------------

def test_gin_distinguishes_non_isomorphic_graphs():
    X = np.ones((6, 4))                                # identical node features
    # graph A: a STAR (degrees 5,1,1,1,1,1); graph B: a 6-CYCLE (all degree 2).
    # Different degree sequences -> WL-distinguishable -> GIN must separate them.
    # (Two 2-regular graphs, e.g. triangles vs cycle, are WL-INDISTINGUISHABLE and
    #  GIN correctly cannot tell them apart -- so we don't test that.)
    Aa = np.zeros((6, 6))
    for j in range(1, 6):
        Aa[0, j] = Aa[j, 0] = 1
    Ab = np.zeros((6, 6))
    for i in range(6):
        Ab[i, (i + 1) % 6] = Ab[(i + 1) % 6, i] = 1
    # A draw whose ReLU units are all dead maps both graphs to zero.
    live = 0
    for seed in range(200):
        gin = nn.GIN(4, hidden=8, n_layers=2, rng=seed)
        ea = gin.graph_embedding(X, Aa).data
        eb = gin.graph_embedding(X, Ab).data
        if ea.any() or eb.any():
            live += 1
            assert not np.allclose(ea, eb), seed
    assert live == 199
    assert gin(X, Aa).shape == (6, 8)


# --- linear attention -----------------------------------------------------

def test_linear_attention_shape_and_gradient():
    la = nn.LinearAttention(16, rng=0)
    x = Tensor(np.random.RandomState(0).randn(2, 12, 16), requires_grad=True)
    out = la(x)
    assert out.shape == (2, 12, 16)
    out.sum().backward()
    assert x.grad is not None and np.all(np.isfinite(x.grad))


# --- Neural ODE -----------------------------------------------------------

def test_neural_ode_trains_a_mapping():
    rng = np.random.RandomState(0)
    X = rng.randn(150, 3)
    # a smooth target reachable by evolving the state; wrap ODE + linear head
    node = nn.NeuralODE(3, hidden=16, n_steps=5, rng=0)
    head = nn.Linear(3, 1, rng=0)
    y = np.tanh(X.sum(axis=1))
    params = node.parameters() + list(head.parameters())
    first, last = _fit(node, lambda: head(node(X))[:, 0], y, params, steps=200)
    assert last < first                                # it learns something


# --- state-space model ----------------------------------------------------

def test_state_space_model_has_long_range_memory():
    """Recall a value from 99 steps back: one pulse, then zeros. A model that
    returns 0, or that has no slow state, has an error of 1."""
    def pulses(seed):
        u = np.zeros((64, 100, 1))
        u[:, 0, 0] = np.random.RandomState(seed).randn(64)
        return u

    u, held_out = pulses(0), pulses(1)
    for seed in range(3):
        ssm = nn.StateSpaceModel(1, state_dim=16, out_dim=1, rng=seed)
        # the value of the pulse is the input at step 0 and the target at the end
        _fit(ssm, lambda: ssm(u)[:, -1, 0], u[:, 0, 0], ssm.parameters(),
             steps=60, lr=0.02)
        error = ((ssm(held_out).data[:, -1, 0] - held_out[:, 0, 0]) ** 2).mean()
        assert error < 0.1 * held_out[:, 0, 0].var()


def test_state_space_model_learns_a_short_memory_task_fast():
    u = np.random.RandomState(0).randn(200, 20, 1)
    held_out = np.random.RandomState(1).randn(200, 20, 1)
    for seed in range(3):
        ssm = nn.StateSpaceModel(1, state_dim=16, out_dim=1, rng=seed)
        _fit(ssm, lambda: ssm(u)[:, :, 0], u[:, :, 0], ssm.parameters(),
             steps=150, lr=0.02)
        error = ((ssm(held_out).data - held_out) ** 2).mean()
        assert error < 0.02 * held_out.var()


def test_state_space_model_layers_draw_different_weights():
    ssm = nn.StateSpaceModel(1, state_dim=16, out_dim=1, rng=0)
    # equal draws differ only by the Kaiming bound of each layer
    fast = slice(0, 12)
    assert not np.allclose(
        ssm.encode.weight.data.ravel()[fast] / np.sqrt(6 / 1),
        ssm.decode.weight.data.ravel()[fast] / np.sqrt(6 / 16))


# --- KAN ------------------------------------------------------------------

def test_kan_fits_a_nonlinearity_a_linear_layer_cannot():
    rng = np.random.RandomState(0)
    X = rng.uniform(-2, 2, (300, 1))
    y = np.sin(3 * X[:, 0])                            # a linear map cannot fit this
    kan = nn.KAN(1, 1, n_basis=10, rng=0)
    first, last = _fit(kan, lambda: kan(X)[:, 0], y, kan.parameters(),
                       steps=300, lr=0.05)
    assert last < 0.01                                 # learnable splines fit it
    # a single linear layer, by contrast, cannot
    lin = nn.Linear(1, 1, rng=0)
    _, lin_last = _fit(lin, lambda: lin(Tensor(X))[:, 0], y, list(lin.parameters()),
                       steps=300, lr=0.05)
    assert last < lin_last
