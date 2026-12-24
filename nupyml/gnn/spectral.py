"""More graph convolutions: polynomial filters, propagation and relations.

As in ``layers``, a graph is a feature matrix ``X`` of shape
``(n_nodes, n_features)`` and a dense adjacency matrix.
"""
import numpy as np

from ..autograd import Tensor
from ..nn import Linear, Module, Parameter, init
from ..utils import _check_count, check_random_state
from .layers import normalize_adjacency


class SGC(Module):
    """Simple graph convolution: ``S**k @ X @ W`` with no non-linearity between.

    ``S`` is the normalised adjacency of GCN. The propagation has no parameters,
    so it can be computed once and any linear classifier trained on it. Use it
    as a fast baseline for node classification.

    Wu, F., Souza, A., Zhang, T., Fifty, C., Yu, T. and Weinberger, K. (2019),
    "Simplifying graph convolutional networks".
    """

    def __init__(self, in_features, out_features, k=2, rng=None):
        _check_count(k, "k", minimum=0)
        super().__init__()
        self.k = k
        self.linear = Linear(in_features, out_features, rng=rng)

    def forward(self, X, A):
        h = Tensor._wrap(X)
        S = Tensor(normalize_adjacency(A), dtype=h.dtype)
        for _ in range(self.k):
            h = S @ h
        return self.linear(h)


class APPNP(Module):
    """Predict from each node alone, then spread the predictions by PageRank.

    A two-layer net gives ``H``; then ``k`` steps of
    ``Z = (1 - alpha) * S @ Z + alpha * H`` spread it. The teleport share
    ``alpha`` keeps each node near its own prediction, so many steps do not
    smooth all nodes to one value. The dropout of the paper is left out.

    Gasteiger (Klicpera), J., Bojchevski, A. and Guennemann, S. (2019), "Predict
    then propagate: graph neural networks meet personalized PageRank".
    """

    def __init__(self, in_features, hidden, n_classes, k=10, alpha=0.1, rng=None):
        _check_count(k, "k", minimum=0)
        super().__init__()
        rng = check_random_state(rng)
        self.k = k
        self.alpha = alpha
        self.first = Linear(in_features, hidden, rng=rng)
        self.second = Linear(hidden, n_classes, rng=rng)

    def forward(self, X, A):
        local = self.second(self.first(X).relu())
        S = Tensor(normalize_adjacency(A), dtype=local.dtype)
        z = local
        for _ in range(self.k):
            z = (S @ z) * (1 - self.alpha) + local * self.alpha
        return z


class ChebConv(Module):
    """A spectral filter as a Chebyshev polynomial of the graph Laplacian.

    The output is ``sum_k T_k(L') @ X @ W_k`` for ``k < order``, where
    ``L' = 2 L / lambda_max - I`` and ``L`` is the normalised Laplacian. The
    recurrence of ``T_k`` needs no eigenvectors, and the filter reaches
    ``order - 1`` hops. ``A`` must be symmetric. ``lambda_max=None`` computes the
    largest eigenvalue; 2 is its upper bound.

    Defferrard, M., Bresson, X. and Vandergheynst, P. (2016), "Convolutional
    neural networks on graphs with fast localized spectral filtering".
    """

    def __init__(self, in_features, out_features, order=3, lambda_max=None, rng=None):
        super().__init__()
        if order < 1:
            raise ValueError("order must be at least 1")
        rng = check_random_state(rng)
        self.lambda_max = lambda_max
        self.weight = Parameter(np.stack([init.kaiming_uniform((in_features, out_features), rng)
                                          for _ in range(order)]))
        self.bias = Parameter(np.zeros(out_features))

    def scaled_laplacian(self, A):
        A = np.asarray(A, float)
        if not np.allclose(A, A.T):
            raise ValueError("ChebConv needs a symmetric adjacency matrix")
        degree = A.sum(axis=1)
        d = np.where(degree > 0, 1 / np.sqrt(np.maximum(degree, 1e-12)), 0.0)
        laplacian = np.eye(len(A)) - d[:, None] * A * d[None, :]
        # the Laplacian is 0 when each node has a self loop only
        largest = self.lambda_max or max(np.linalg.eigvalsh(laplacian)[-1], 1e-12)
        return 2 * laplacian / largest - np.eye(len(A))

    def forward(self, X, A):
        previous = Tensor._wrap(X)
        L = Tensor(self.scaled_laplacian(A), dtype=previous.dtype)
        out = previous @ self.weight[0] + self.bias
        for k in range(1, len(self.weight.data)):
            current = L @ previous if k == 1 else (L @ previous) * 2.0 - older
            out = out + current @ self.weight[k]
            older, previous = previous, current
        return out


class RGCNLayer(Module):
    """A graph convolution with one weight matrix for each type of edge.

    ``h_i' = W_0 h_i + sum_r sum_{j in N_r(i)} W_r h_j / |N_r(i)|``. ``A`` has
    shape ``(n_relations, n, n)``; ``A[r, i, j] != 0`` sends node ``j`` to node
    ``i``. Add the transposed matrices as further relations to pass messages
    both ways. With ``n_bases``, each ``W_r`` is a combination of that many
    shared matrices, which limits the parameters for rare relations.

    Schlichtkrull, M., Kipf, T., Bloem, P., van den Berg, R., Titov, I. and
    Welling, M. (2018), "Modeling relational data with graph convolutional
    networks".
    """

    def __init__(self, in_features, out_features, n_relations, n_bases=None, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        self.self_loop = Linear(in_features, out_features, rng=rng)
        n_matrices = n_relations if n_bases is None else n_bases
        self.bases = Parameter(np.stack([init.kaiming_uniform((in_features, out_features), rng)
                                         for _ in range(n_matrices)]))
        self.coefficients = None
        if n_bases is not None:
            self.coefficients = Parameter(rng.normal(0, 1 / np.sqrt(n_bases),
                                                     (n_relations, n_bases)))
        self.n_relations = n_relations

    def relation_weights(self):
        if self.coefficients is None:
            return self.bases
        n_bases, n_in, n_out = self.bases.shape
        flat = self.coefficients @ self.bases.reshape(n_bases, -1)
        return flat.reshape(self.n_relations, n_in, n_out)

    def forward(self, X, A):
        A = np.asarray(A, float)
        if A.shape[0] != self.n_relations:
            raise ValueError(f"A has {A.shape[0]} relations, the layer has {self.n_relations}")
        A = (A != 0).astype(float)
        normalised = A / np.maximum(A.sum(axis=2, keepdims=True), 1)
        X = Tensor._wrap(X)
        messages = (Tensor(normalised, dtype=X.dtype) @ X) @ self.relation_weights()
        return self.self_loop(X) + messages.sum(axis=0)


__all__ = ["SGC", "APPNP", "ChebConv", "RGCNLayer"]
