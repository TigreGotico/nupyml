"""Graph convolutions against the dense spectral filter and plain loops."""
import numpy as np
import pytest

from nupyml.autograd import Tensor, gradcheck
from nupyml.gnn import APPNP, SGC, ChebConv, RGCNLayer


def graph(n=7, seed=0):
    rng = np.random.RandomState(seed)
    A = np.triu(rng.rand(n, n) < 0.4, 1).astype(float)
    A[:, -1] = 0                                    # one isolated node
    return A + A.T, rng.normal(size=(n, 3))


def filtered(L, X, response):
    """``U diag(response(eigenvalues)) U.T X``."""
    values, U = np.linalg.eigh(L)
    return U @ (response(values)[:, None] * (U.T @ X))


def renormalised_laplacian(A):
    A = A + np.eye(len(A))
    d = 1 / np.sqrt(A.sum(1))
    return np.eye(len(A)) - A * np.outer(d, d)


def check(layer, X, A):
    x = Tensor(X, requires_grad=True)
    assert gradcheck(lambda *a: layer(a[0], A), [x] + layer.parameters(), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("k", [0, 1, 3])
def test_sgc_is_a_low_pass_spectral_filter(k):
    A, X = graph()
    layer = SGC(3, 2, k=k, rng=0)
    H = filtered(renormalised_laplacian(A), X, lambda lam: (1 - lam) ** k)
    expected = H @ layer.linear.weight.data + layer.linear.bias.data
    np.testing.assert_allclose(layer(X, A).data, expected, atol=1e-12)
    check(layer, X, A)


@pytest.mark.parametrize("order", [1, 2, 4])
@pytest.mark.parametrize("lambda_max", [None, 2.0])
def test_chebconv_matches_the_dense_filter(order, lambda_max):
    A, X = graph()
    layer = ChebConv(3, 2, order=order, lambda_max=lambda_max, rng=0)
    d = np.where(A.sum(1) > 0, 1 / np.sqrt(np.maximum(A.sum(1), 1)), 0)
    L = np.eye(len(A)) - A * np.outer(d, d)
    top = lambda_max or np.linalg.eigvalsh(L).max()
    expected = layer.bias.data.copy()
    for k in range(order):
        T_k = lambda lam, k=k: np.cos(k * np.arccos(np.clip(2 * lam / top - 1, -1, 1)))
        expected = expected + filtered(L, X, T_k) @ layer.weight.data[k]
    np.testing.assert_allclose(layer(X, A).data, expected, atol=1e-10)
    check(layer, X, A)


def test_chebconv_input():
    A, X = graph()
    A[0, 1] = 1 - A[1, 0]
    with pytest.raises(ValueError):
        ChebConv(3, 2, rng=0)(X, A)
    with pytest.raises(ValueError):
        ChebConv(3, 2, order=0)


def test_appnp_matches_the_propagation_sum_and_its_limit():
    A, X = graph()
    S = np.eye(len(A)) - renormalised_laplacian(A)
    layer = APPNP(3, 5, 2, k=4, alpha=0.2, rng=0)
    first, second = layer.first, layer.second
    H = np.maximum(X @ first.weight.data + first.bias.data, 0) @ second.weight.data \
        + second.bias.data
    power = [np.linalg.matrix_power(0.8 * S, i) for i in range(5)]
    expected = (0.2 * sum(power[:4]) + power[4]) @ H
    np.testing.assert_allclose(layer(X, A).data, expected, atol=1e-12)
    check(layer, X, A)
    layer.k = 300
    limit = 0.2 * np.linalg.solve(np.eye(len(A)) - 0.8 * S, H)
    np.testing.assert_allclose(layer(X, A).data, limit, atol=1e-10)


@pytest.mark.parametrize("n_bases", [None, 2])
def test_rgcn_matches_the_loops(n_bases):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(5, 3))
    A = (rng.rand(3, 5, 5) < 0.4).astype(float)
    A[:, 4] = 0                                     # node 4 receives no message
    layer = RGCNLayer(3, 2, 3, n_bases=n_bases, rng=0)
    V = layer.bases.data
    W = V if n_bases is None else [sum(layer.coefficients.data[r, b] * V[b] for b in range(2))
                                   for r in range(3)]
    expected = X @ layer.self_loop.weight.data + layer.self_loop.bias.data
    for r in range(3):
        for i in range(5):
            neighbours = [j for j in range(5) if A[r, i, j]]
            for j in neighbours:
                expected[i] += X[j] @ W[r] / len(neighbours)
    np.testing.assert_allclose(layer(X, A).data, expected, atol=1e-12)
    check(layer, X, A)
    with pytest.raises(ValueError):
        layer(X, A[:2])


def test_state_dict_eval_and_distinct_seeded_weights():
    A, X = graph()
    for make in (lambda s: SGC(3, 2, rng=s), lambda s: APPNP(3, 4, 2, rng=s),
                 lambda s: ChebConv(3, 2, rng=s),
                 lambda s: RGCNLayer(3, 2, 2, n_bases=2, rng=s)):
        source, target = make(0), make(1)
        adjacency = np.stack([A, A]) if isinstance(source, RGCNLayer) else A
        target.load_state_dict(source.state_dict())
        np.testing.assert_array_equal(target.eval()(X, adjacency).data,
                                      source(X, adjacency).data)
    cheb = ChebConv(3, 3, rng=0)
    assert not np.array_equal(cheb.weight.data[0], cheb.weight.data[1])
    appnp = APPNP(3, 3, 3, rng=0)
    assert not np.array_equal(appnp.first.weight.data, appnp.second.weight.data)


def test_chebconv_with_self_loops_only():
    """The Laplacian is 0, so ``L' = -I`` and ``T_k(L') = (-1)^k I``."""
    X = np.random.RandomState(0).normal(size=(2, 3))
    layer = ChebConv(3, 2, order=3, rng=0)
    W = layer.weight.data
    np.testing.assert_allclose(layer(X, np.eye(2)).data,
                               X @ (W[0] - W[1] + W[2]) + layer.bias.data)


def test_chebconv_computes_the_largest_eigenvalue():
    """A triangle has the eigenvalues 0, 1.5 and 1.5, so ``lambda_max`` is not 2."""
    A = 1 - np.eye(3)
    X = np.random.RandomState(0).normal(size=(3, 3))
    layer = ChebConv(3, 2, order=2, rng=0)
    scaled = 2 * (np.eye(3) - A / 2) / 1.5 - np.eye(3)
    W = layer.weight.data
    np.testing.assert_allclose(layer(X, A).data,
                               X @ W[0] + scaled @ X @ W[1] + layer.bias.data)
