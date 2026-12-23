"""The gradient reaches every parameter that the output depends on, against central differences."""
import numpy as np
import pytest
from scipy.integrate import trapezoid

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
        assert np.isfinite(nn.NeuralSplineFlow(2, n_flows=1, rng=seed).log_prob(edge).data).all()


def test_neural_spline_flow_is_a_density_where_the_spline_is_flat():
    flow = nn.NeuralSplineFlow(2, n_flows=1, n_bins=3, hidden=2, rng=0)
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
