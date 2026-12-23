"""Rebalance the punishment of negative classes for long-tailed data"""
import numpy as np
from ..autograd import Tensor
from ..autograd.tensor import _array
from ..autograd import functional as F
from .module import Module


class SeesawLoss(Module):
    """Rebalance the punishment of negative classes for long-tailed data
    (Wang et al., 2021).

    In a long-tailed dataset, a rare class is used as a NEGATIVE far more often than
    it appears as a positive, so its classifier is overwhelmed by suppressive
    gradients and never learns. Seesaw loss down-weights the negative gradient a
    frequent class exerts on a rarer one by a MITIGATION factor (the ratio of their
    cumulative sample counts), while a COMPENSATION factor keeps punishing genuine
    misclassifications -- balancing the two so tail classes survive training.
    ``class_counts`` are the seen sample counts per class. ``p`` is the exponent of
    the mitigation and ``q`` the exponent of the compensation, which is the ratio of
    the two probabilities where a wrong class is ahead of the true one. The gradient
    takes both factors as constants.
    """

    q = 0.0                     # for objects saved without the compensation

    def __init__(self, class_counts, p=0.8, q=2.0):
        super().__init__()
        self.counts = np.asarray(class_counts, float) + 1.0
        self.p = p
        self.q = q

    def forward(self, logits, target):
        logits = Tensor._wrap(logits)
        target = _array(target, np.int64)
        n, K = logits.shape
        true = np.arange(n), target
        # mitigation: a smaller logit for a class j that is LESS frequent than the true class
        log_counts = np.log(self.counts)
        mitigation = self.p * np.minimum(log_counts - log_counts[target][:, None], 0.0)
        # compensation: a larger logit for a class j that is MORE probable than the true class
        ahead = logits.data - logits.data[true][:, None]
        compensation = self.q * np.maximum(ahead, 0.0)
        logp = F.log_softmax(logits + Tensor(mitigation + compensation, dtype=logits.dtype), axis=1)
        return -logp[true].mean()


__all__ = ["SeesawLoss"]
