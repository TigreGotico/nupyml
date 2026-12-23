"""Attention over a GRAPH, with edge features (Dwivedi & Bresson, 2020)."""
import numpy as np
from ..autograd import Tensor
from ..autograd import functional as F
from ..utils import check_random_state
from .module import Module, Parameter
from .layers import Linear


class GraphTransformer(Module):
    """Attention over a GRAPH, with edge features (Dwivedi & Bresson, 2020).

    A GNN aggregates from fixed neighbours with fixed weights; a transformer attends
    globally but ignores structure. The graph transformer merges them: each node
    attends to its NEIGHBOURS (masked by the adjacency), the attention score is
    modulated by the EDGE feature between them, and the usual residual + feed-forward
    follow. So it learns which neighbours matter, conditioned on how they are
    connected -- the backbone of modern molecular and graph-property models.
    ``forward(X, A, E)`` takes node features, adjacency, and an ``(n, n)`` matrix with
    one feature for each edge. A linear layer turns that feature into ``dim`` factors,
    one for each term of the product of query and key. Without ``E`` the score is the
    plain product. A node without neighbours gets no message.
    """

    _edge_layer = False         # for objects saved when E was added to the score

    def __init__(self, dim, rng=None):
        super().__init__()
        self._edge_layer = True
        r = check_random_state(rng)
        self.q = Linear(dim, dim, rng=r)
        self.k = Linear(dim, dim, rng=r)
        self.v = Linear(dim, dim, rng=r)
        self.edge = Linear(1, dim, rng=r)
        self.ff = Linear(dim, dim, rng=r)
        self.dim = dim

    def forward(self, X, A, E=None):
        X = Tensor._wrap(X)
        n = X.shape[0]
        A = np.asarray(A, float)
        Q, K, V = self.q(X), self.k(X), self.v(X)
        if E is None or not self._edge_layer:
            scores = Q @ K.transpose()                   # (n, n)
        else:
            factors = self.edge(Tensor._wrap(E).reshape(n, n, 1))
            scores = (Q.reshape(n, 1, -1) * K.reshape(1, n, -1) * factors).sum(axis=2)
        scores = scores * (1.0 / np.sqrt(self.dim))
        if E is not None and not self._edge_layer:
            scores = scores + Tensor._wrap(E)
        mask = np.where(A > 0, 0.0, -1e9)                # attend only to neighbours
        attn = F.softmax(scores + Tensor(mask, dtype=scores.dtype), axis=1) * (A > 0)
        out = attn @ V
        out = X + out                                    # residual
        return out + self.ff(out).relu()


__all__ = ["GraphTransformer"]
