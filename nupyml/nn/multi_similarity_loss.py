"""Weight pairs by their similarity RELATIVE to the other pairs (Wang, 2019)."""
import numpy as np
from ..autograd import Tensor
from ..autograd.tensor import _array
from .circle_loss import _logsumexp
from .module import Module


class MultiSimilarityLoss(Module):
    """Weight pairs by their similarity RELATIVE to the other pairs (Wang, 2019).

    A pair is informative not in absolute terms but compared to its neighbours: a
    negative that is more similar than most other negatives is the one worth
    pushing. The gradient of this loss weights each pair by its own similarity and
    by its similarity relative to the other pairs of the same anchor (equation 15
    of the paper). The mining step of the paper is not included.

    ``sims`` holds cosine similarities: one row for each anchor, or a vector for one
    anchor. ``is_positive`` has the same shape and is true where a pair has equal
    labels. The loss is the mean over the anchors. Leave out the pair of a sample
    with itself.
    """

    def __init__(self, alpha=2.0, beta=50.0, base=0.5):
        super().__init__()
        self.alpha, self.beta, self.base = alpha, beta, base

    def forward(self, sims, is_positive):
        sims = Tensor._wrap(sims)
        pos = _array(is_positive, bool)
        if pos.shape != sims.shape:
            raise ValueError(f"is_positive has shape {pos.shape}, but sims has shape {sims.shape}")
        sims, pos = sims.reshape(-1, sims.shape[-1]), pos.reshape(-1, sims.shape[-1])
        zero = Tensor(np.zeros((len(pos), 1), sims.dtype))  # its exponential is the 1 of the sum
        away = Tensor(np.full(pos.shape, -np.inf, sims.dtype))
        far = Tensor.where(pos, -self.alpha * (sims - self.base), away)
        near = Tensor.where(pos, away, self.beta * (sims - self.base))
        far, near = (_logsumexp(Tensor.concatenate([zero, x], axis=1), 1) for x in (far, near))
        return (far / self.alpha + near / self.beta).mean()


__all__ = ["MultiSimilarityLoss"]
