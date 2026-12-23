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
    pushing. Multi-similarity mines pairs on that relative criterion and then
    soft-weights them, capturing self-similarity, positive-relative and
    negative-relative signals in one loss -- which is why it tops many retrieval
    benchmarks. Takes a matrix of cosine similarities and the binary label of each
    pair.
    """

    def __init__(self, alpha=2.0, beta=50.0, base=0.5):
        super().__init__()
        self.alpha, self.beta, self.base = alpha, beta, base

    def forward(self, sims, is_positive):
        sims = Tensor._wrap(sims)
        pos = _array(is_positive, bool)
        sp = sims[np.where(pos)[0]]
        sn = sims[np.where(~pos)[0]]
        zero = Tensor(np.zeros(1, sims.dtype))              # its exponential is the 1 of the sum
        far = Tensor.concatenate([zero, -self.alpha * (sp - self.base).reshape(-1)])
        near = Tensor.concatenate([zero, self.beta * (sn - self.base).reshape(-1)])
        return (_logsumexp(far) / self.alpha + _logsumexp(near) / self.beta).sum()


__all__ = ["MultiSimilarityLoss"]
