"""Matryoshka representation learning (Kusupati et al., 2022)."""
import numpy as np

from ..autograd import Tensor
from ..autograd import functional as F
from .module import Module


def _is_size(value):
    return (isinstance(value, (int, np.integer)) and not isinstance(value, bool)
            and value > 0)


class MatryoshkaLoss(Module):
    """Apply an embedding loss to the first ``m`` values of each vector, for each ``m``.

    Kusupati et al. (2022), "Matryoshka Representation Learning". The result is
    ``sum_m c_m * loss(first m values)``, so a vector that is cut to a size in
    ``dims`` is still a trained vector. Use it when one encoder must serve
    indexes or devices with different vector sizes.

    ``loss`` is a module that takes embeddings, for example ``InfoNCELoss`` or
    ``TripletLoss``. Each positional argument of the call is an embedding array
    of shape ``(..., d)`` and is cut. ``target`` (labels) is passed to ``loss``
    unchanged. ``weights`` are the ``c_m``; the default is 1 for each size, as
    in the paper. Put ``d`` in ``dims``: values after the largest size get no
    gradient. Set ``normalize=True`` to give each cut vector the length 1 when
    ``loss`` does not do that itself and the encoder is used with unit vectors.

    Deviation from the paper: its supervised form (equation 1) trains one linear
    classifier for each size (MRL) or shares one (MRL-E). This class has no
    classifiers; it applies the same sum to a loss of embeddings, which is the
    paper's form for contrastive learning.
    """

    def __init__(self, loss, dims, weights=None, normalize=False):
        super().__init__()
        dims = tuple(dims)
        if not dims or not all(_is_size(m) for m in dims) or len(set(dims)) != len(dims):
            raise ValueError(f"dims must be different positive integers, got {dims}")
        weights = (1.0,) * len(dims) if weights is None else tuple(float(c) for c in weights)
        if len(weights) != len(dims):
            raise ValueError(f"weights has {len(weights)} values for {len(dims)} dims")
        if not all(np.isfinite(c) and c >= 0 for c in weights):
            raise ValueError(f"weights must be finite and not negative, got {weights}")
        self.loss = loss
        self.dims = dims
        self.weights = weights
        self.normalize = normalize

    def forward(self, *embeddings, target=None):
        if not embeddings:
            raise ValueError("give at least one array of embeddings")
        embeddings = [Tensor._wrap(e) for e in embeddings]
        shapes = [e.shape for e in embeddings]
        if any(len(s) < 2 or 0 in s for s in shapes) or len({s[-1] for s in shapes}) != 1:
            raise ValueError("embeddings must be non-empty arrays of shape (..., d) "
                             f"with one d, got shapes {shapes}")
        if max(self.dims) > shapes[0][-1]:
            raise ValueError(f"dims {self.dims} exceed the embedding size {shapes[0][-1]}")
        if not all(np.isfinite(e.data).all() for e in embeddings):
            raise ValueError("embeddings contain NaN or infinity")
        total = None
        for m, weight in zip(self.dims, self.weights):
            cut = [e[..., :m] for e in embeddings]
            if self.normalize:
                cut = [F.normalize(e) for e in cut]
            value = self.loss(*cut) if target is None else self.loss(*cut, target)
            total = value * weight if total is None else total + value * weight
        return total


class MatryoshkaEncoder(Module):
    """Run an encoder and keep the first ``dim`` values of each embedding.

    Use it at inference with an encoder that was trained with ``MatryoshkaLoss``
    (Kusupati et al., 2022), to get shorter vectors without new training. With
    ``normalize=True`` each cut vector gets the length 1, so that a dot product
    is a cosine. An encoder trained with a different loss gives no such promise
    for its first values.
    """

    def __init__(self, encoder, dim, normalize=True):
        super().__init__()
        if not _is_size(dim):
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        self.encoder = encoder
        self.dim = dim
        self.normalize = normalize

    def forward(self, x):
        z = self.encoder(Tensor._wrap(x))
        if z.ndim < 1 or z.shape[-1] < self.dim:
            raise ValueError(f"dim={self.dim} exceeds the encoder output shape {z.shape}")
        z = z[..., :self.dim]
        if not np.isfinite(z.data).all():
            raise ValueError("embeddings contain NaN or infinity")
        return F.normalize(z) if self.normalize else z


__all__ = ["MatryoshkaLoss", "MatryoshkaEncoder"]
