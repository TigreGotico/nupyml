"""The gradient reaches every parameter that the output depends on, against central differences."""
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import expit, softmax
from scipy.stats import norm

from nupyml import gnn, nn
from nupyml.autograd import Tensor, gradcheck

rng = np.random.RandomState(0)
X = rng.normal(size=(5, 4))
GRAPH = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 0, 1],
                  [0, 0, 0, 1, 0]])


def check(loss, model, *inputs):
    """gradcheck for the parameters of ``model`` and for ``inputs``."""
    inputs = [Tensor(x, requires_grad=True) for x in inputs]
    weights = np.random.RandomState(1).normal(size=np.shape(loss(*inputs).data))
    gradcheck(lambda *_: (loss(*inputs) * weights).sum(), [*model.parameters(), *inputs])


@pytest.mark.parametrize("n_flows, dim", [(1, 2), (4, 4), (3, 3)])
def test_neural_spline_flow(n_flows, dim):
    flow = nn.NeuralSplineFlow(dim, n_flows=n_flows, n_bins=3, hidden=4, rng=0)
    x = rng.normal(size=(5, dim)) * 0.8
    x[0] = 4.0                                # a point outside the range of the splines
    check(flow.log_prob, flow, x)


@pytest.mark.parametrize("condition", [0.0, 1.0, -3.5])
def test_neural_spline_flow_is_a_density_on_the_whole_line(condition):
    # one flow keeps the first coordinate, so the second one integrates to 1 for each value of it
    flow = nn.NeuralSplineFlow(2, n_flows=1, hidden=8, rng=0)
    grid = np.linspace(-10, 10, 100001)
    x = np.column_stack([np.full(len(grid), condition), grid])
    first = np.exp(-0.5 * condition ** 2) / np.sqrt(2 * np.pi)
    assert trapezoid(np.exp(flow.log_prob(x).data), grid) / first == pytest.approx(1, abs=1e-4)


def test_neural_spline_flow_is_the_identity_outside_the_splines():
    flow = nn.NeuralSplineFlow(2, n_flows=1, hidden=8, rng=0)
    x = np.array([[0.3, 3.5], [0.3, -20.0]])
    np.testing.assert_allclose(flow.log_prob(x).data,
                               -0.5 * (x ** 2).sum(axis=1) - np.log(2 * np.pi), rtol=1e-12)


def test_neural_spline_flow_is_finite_on_the_edge_of_the_splines():
    edge = np.array([[a, b] for a in range(-10, 11) for b in (-3, 3)], float)
    for seed in range(10):
        flow = nn.NeuralSplineFlow(2, n_flows=1, rng=seed, min_bin=0)
        assert np.isfinite(flow.log_prob(edge).data).all()


def test_neural_spline_flow_is_a_density_where_the_spline_is_flat():
    flow = nn.NeuralSplineFlow(2, n_flows=1, n_bins=3, hidden=2, rng=0, min_bin=0)
    for p in flow.parameters():
        p.data[...] = 0
    # the logits of the widths, then of the heights: the first bin is wide and almost flat
    flow.flows[0][1].bias.data[:6] = [0, -13, 0, -16, 0, 0]
    width, height = 1 / (2 + np.exp(-13)), np.exp(-16) / (2 + np.exp(-16))
    s, inner = height / width, np.log(2) + 1e-3          # the slope is 1 at -3

    def rise(t):            # the output above -3 by equation 4 of Durkan et al. (2019)
        u = (t + 3) / 6 / width
        return 6 * height * (s * u * u + u * (1 - u)) / (
            s + (1 + inner - 2 * s) * u * (1 - u))
    x, step = -1.5, 1e-4
    slope = (rise(x + step) - rise(x - step)) / (2 * step)
    inside = np.log(slope) - 0.5 * (rise(x) - 3) ** 2 - np.log(2 * np.pi)
    knot = -0.5 * 3 ** 2 - np.log(2 * np.pi)             # -3 stays -3 with the slope 1
    np.testing.assert_allclose(flow.log_prob([[0.0, x], [0.0, -3.0]]).data, [inside, knot],
                               rtol=1e-6)


def test_neural_spline_flow_far_from_zero():
    """An unscaled column gives extreme logits; the bins keep a size."""
    grid = np.linspace(-3, 3, 200001)
    flow = nn.NeuralSplineFlow(2, n_flows=1, rng=0)
    out = flow.log_prob(np.column_stack([np.full(len(grid), 1000.0), grid]))
    out.mean().backward()
    assert all(np.isfinite(p.grad).all() for p in flow.parameters())
    # the first coordinate stays 1000; without its part the integral is that of a normal
    second = np.exp(out.data + 0.5 * 1000.0 ** 2 + 0.5 * np.log(2 * np.pi))
    assert trapezoid(second, grid) == pytest.approx(norm.cdf(3) - norm.cdf(-3), abs=1e-3)


def test_neural_spline_flow_min_bin():
    flow = nn.NeuralSplineFlow(2, n_flows=1, n_bins=4, rng=0, min_bin=0.1)
    logits = Tensor(np.array([[0, 900, 0, 0, 900, 0, 0, 0, 0, 0, 0]], float))
    widths, heights, _ = flow._params(logits, 1, 0)
    np.testing.assert_allclose(widths.data, [[0.1, 0.7, 0.1, 0.1]], rtol=1e-12)
    np.testing.assert_allclose(heights.data, [[0.7, 0.1, 0.1, 0.1]], rtol=1e-12)
    with pytest.raises(ValueError, match="10 bins of at least 0.1 do not fit"):
        nn.NeuralSplineFlow(2, n_bins=10, min_bin=0.1)


def test_hyper_network():
    model = nn.HyperNetwork(3, 4, 2, hidden=5, rng=0)
    context, x = rng.normal(size=(6, 3)), rng.normal(size=(6, 4))
    a, b = model.ctx_hidden, model.out
    assert a.weight.shape == (3, 5) and b.weight.shape == (5, 8)
    weight = ((context @ a.weight.data + a.bias.data) @ b.weight.data + b.bias.data)
    np.testing.assert_allclose(model(context, x).data,
                               np.einsum("ni,nij->nj", x, weight.reshape(6, 4, 2)), rtol=1e-12)
    check(model, model, context, x)


def test_hyper_network_refuses_weights_of_the_old_form():
    model = nn.HyperNetwork(5, 4, 2, hidden=5, rng=0)     # here the shapes would fit
    old = {name.replace("out.", "gen."): value for name, value in model.state_dict().items()}
    with pytest.raises(KeyError, match="gen.weight"):
        model.load_state_dict(old)


def test_hyper_network_saved_with_one_layer_works():
    model = nn.HyperNetwork(3, 4, 2, rng=0)
    del model._two_layers
    model.gen = nn.Linear(3, 8, rng=0)
    context = rng.normal(size=(6, 3))
    np.testing.assert_allclose(model.generate_weight(context).data.reshape(6, 8),
                               context @ model.gen.weight.data + model.gen.bias.data, rtol=1e-12)


@pytest.mark.parametrize("with_edges", [False, True])
def test_graph_transformer(with_edges):
    model = nn.GraphTransformer(4, rng=0)
    graph = GRAPH.copy()
    graph[4] = 0                                   # node 4 has no neighbour
    E = rng.normal(size=(5, 5))
    q, k, v = (X @ m.weight.data + m.bias.data for m in (model.q, model.k, model.v))
    h = X.copy()
    for i in range(4):
        near = np.flatnonzero(graph[i])
        factors = [E[i, j] * model.edge.weight.data[0] + model.edge.bias.data if with_edges
                   else np.ones(4) for j in near]
        score = np.exp([(q[i] * k[j] * f).sum() / 2 for j, f in zip(near, factors)])
        h[i] += score @ v[near] / score.sum()
    expected = h + np.maximum(h @ model.ff.weight.data + model.ff.bias.data, 0)
    if not with_edges:
        np.testing.assert_allclose(model(X, graph).data, expected, rtol=1e-12)
        return
    np.testing.assert_allclose(model(X, graph, E).data, expected, rtol=1e-12)
    check(lambda x, e: model(x, graph, e), model, X, E)


def test_graph_transformer_saved_without_the_edge_layer_adds_the_edges():
    model = nn.GraphTransformer(4, rng=0)
    del model._edge_layer
    q, k, v = (X @ m.weight.data + m.bias.data for m in (model.q, model.k, model.v))
    E = rng.normal(size=(5, 5))
    h = X + softmax(np.where(GRAPH > 0, q @ k.T / 2 + E, -np.inf), axis=1) @ v
    np.testing.assert_allclose(
        model(X, GRAPH, E).data,
        h + np.maximum(h @ model.ff.weight.data + model.ff.bias.data, 0), rtol=1e-12)


def test_transformer_decoder_layer_never_sees_the_future():
    layer = nn.TransformerDecoderLayer(8, 2, rng=0)
    x = rng.normal(size=(2, 5, 8))
    other = x.copy()
    other[:, 3:] += rng.normal(size=(2, 2, 8))
    seen = np.ones(5, bool)
    for mask in (None, seen, nn.causal_mask(5)):
        np.testing.assert_array_equal(layer(x, mask).data[:, :3], layer(other, mask).data[:, :3])
    np.testing.assert_array_equal(layer(x).data, layer(x, nn.causal_mask(5)).data)
    # padding at position 1: the later positions do not see it either
    seen[1] = False
    other = x.copy()
    other[:, 1] += rng.normal(size=(2, 8))
    np.testing.assert_array_equal(layer(x, seen).data[:, 2:], layer(other, seen).data[:, 2:])
    assert not np.allclose(layer(x).data[:, 2:], layer(other).data[:, 2:])


def test_transformer_decoder_layer_with_padding_at_the_start():
    layer = nn.TransformerDecoderLayer(8, 2, rng=0)
    x = rng.normal(size=(2, 5, 8))
    other = x.copy()
    other[:, 3:] += rng.normal(size=(2, 2, 8))
    seen = np.array([False, False, True, True, True])
    np.testing.assert_array_equal(layer(x, seen).data[:, :3], layer(other, seen).data[:, :3])
    # the real positions do not see the padding
    other = x.copy()
    other[:, :2] += rng.normal(size=(2, 2, 8))
    np.testing.assert_array_equal(layer(x, seen).data[:, 2:], layer(other, seen).data[:, 2:])


def test_energy_based_model_sampling_leaves_the_gradients_alone():
    model = nn.EnergyBasedModel(2, hidden=6, rng=0)
    data = X[:, :2]
    loss = model.loss(data, rng=0)
    assert all(p.grad is None for p in model.parameters())
    loss.backward()
    first = [p.grad for p in model.parameters()]
    model.sample(4, rng=0)
    assert all(p.grad is g for p, g in zip(model.parameters(), first))
    # the same loss with the negative samples as plain data
    r = np.random.RandomState(0)
    negative = model.sample(5, rng=r, init=data + 0.1 * r.randn(5, 2))
    model.zero_grad()
    a, b = model.energy(data), model.energy(negative)
    (a.mean() - b.mean() + (a ** 2).mean() + (b ** 2).mean()).backward()
    for p, g in zip(model.parameters(), first):
        np.testing.assert_allclose(p.grad, g, rtol=1e-12)


def test_glow():
    flow = nn.Glow(4, n_flows=2, hidden=5, rng=0)
    check(flow.log_prob, flow, X)


def test_conditional_neural_process():
    cnp = nn.ConditionalNeuralProcess(1, 1, hidden=5, r_dim=3, rng=0)
    context = X[:, :1], X[:, 1:2]
    check(lambda cx, cy, tx: cnp.loss(cx, cy, tx, X[:3, 3:]), cnp, *context, X[:3, 2:3])


@pytest.mark.parametrize("noise", ["gaussian", "masking"])
def test_denoising_auto_encoder_passes_the_gradient_to_its_input(noise):
    model = nn.DenoisingAutoEncoder(4, 2, hidden=(5,), noise=noise, rng=0)

    def loss(x):
        model._rng = np.random.RandomState(3)          # the same noise in each call
        return model(x)
    check(loss, model, X)


@pytest.mark.parametrize("model", [gnn.GAT(4, 3, 2, rng=0), gnn.GraphSAGE(4, 3, 2, rng=0)],
                         ids=["GAT", "GraphSAGE"])
def test_graph_layers(model):
    check(lambda x: model(x, GRAPH), model, X)


def test_graph_attention_by_hand():
    layer = gnn.layers.GATLayer(1, 1, rng=0)
    for linear, value in [(layer.W, 1.0), (layer.a_src, 1.0), (layer.a_dst, 2.0)]:
        linear.weight.data[...] = value
    # node 0 has the scores 1 + 2 = 3 for itself and 1 - 4 = -3, times the slope 0.2, for node 1
    a, b = np.exp(3), np.exp(-0.6)
    # node 1 has -2 - 4 = -6, times 0.2, for itself and -2 + 2 = 0 for node 0
    c, d = 1.0, np.exp(-1.2)
    out = layer(np.array([[1.0], [-2.0]]), np.array([[0, 1], [1, 0]])).data
    np.testing.assert_allclose(out, [[(a - 2 * b) / (a + b)], [(c - 2 * d) / (c + d)]], rtol=1e-12)


@pytest.mark.parametrize("model", [gnn.GAT, gnn.GraphSAGE])
def test_graph_layers_keep_float32(model):
    model = model(4, 3, 2, rng=0).astype(np.float32)
    x = Tensor(X.astype(np.float32), requires_grad=True)
    out = model(x, GRAPH)
    out.sum().backward()
    assert out.dtype == x.grad.dtype == np.float32
    assert all(p.grad.dtype == np.float32 for p in model.parameters())


def test_graph_sage_averages_a_sample_of_the_neighbours():
    layer = gnn.layers.GraphSAGELayer(2, 2, n_sample=2, rng=0)
    layer.linear.weight.data[...] = np.vstack([np.zeros((2, 2)), np.eye(2)])
    x = np.arange(8.0).reshape(4, 2) ** 2
    star = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    out = layer(x, star).data
    pairs = [(x[i] + x[j]) / 2 for i, j in [(1, 2), (1, 3), (2, 3)]]
    assert any(np.allclose(out[0], pair) for pair in pairs)
    np.testing.assert_allclose(out[1:], [x[0], x[0], [0, 0]])


@pytest.mark.parametrize("softplus", [nn.Softplus(), lambda z: nn.BCEWithLogitsLoss()(z, 0.0)])
def test_softplus_at_zero_and_far_from_it(softplus):
    for value in (-800.0, -2.0, 0.0, 3.0, 800.0):
        z = Tensor(np.array([value]), requires_grad=True)
        out = softplus(z).sum()
        out.backward()
        assert out.item() == pytest.approx(np.logaddexp(0, value), rel=1e-14)
        assert z.grad[0] == pytest.approx(expit(value), rel=1e-14)


def test_losses_with_a_softplus_do_not_overflow():
    def value_and_gradients(loss, *inputs):
        inputs = [Tensor(np.array(x, float), requires_grad=True) for x in inputs]
        out = loss(*inputs).sum()
        out.backward()
        return out.item(), [x.grad for x in inputs]

    assert value_and_gradients(nn.Mish(), [800.0]) == (800.0, [1.0])
    value, (a, b) = value_and_gradients(lambda a, b: nn.RankNetLoss()(a, b, [0.0]), [900.0], [100.0])
    assert (value, a, b) == (800.0, 1.0, -1.0)
    # one pair each: gamma ((s_n + m)(s_n - m) - (1 + m - s_p)(s_p - 1 + m))
    value, _ = value_and_gradients(nn.CircleLoss(margin=0.25, gamma=256.0), [-0.9], [0.9])
    assert value == pytest.approx(256 * (1.15 * 0.65 + 2.15 * 1.65), rel=1e-12)
    # 4 tan^2 (a + p) n - 2 (1 + tan^2) a p, for unit vectors with a p = 0 and (a + p) n = sqrt 2
    value, _ = value_and_gradients(nn.AngularLoss(89.0), [[1, 0]], [[0, 1]], [[1, 1]])
    assert value == pytest.approx(4 * np.tan(np.radians(89)) ** 2 * np.sqrt(2), rel=1e-10)
    vgae = nn.VGAE(2, rng=0)
    loss = vgae.loss(60 * np.array([[1.0, 0], [0, 1], [1, 1]]), np.ones((3, 3)))
    loss.backward()
    assert np.isfinite(loss.item())
    assert all(np.isfinite(p.grad).all() for p in vgae.parameters())
