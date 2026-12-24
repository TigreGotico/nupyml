"""Losses for speaker verification, label ranking, source separation and rare classes."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..autograd import Tensor
from ..autograd import functional as F
from ..autograd.tensor import _array
from ..utils import check_random_state
from .module import Module, Parameter


class GE2ELoss(Module):
    """Generalised end-to-end loss for speaker verification.

    The input is ``(speakers, utterances, dim)``. Each utterance is compared,
    by ``w * cosine + b`` with learned ``w`` and ``b``, to the centroid of each
    speaker; its own centroid is computed without it. ``method="softmax"``
    takes the cross-entropy of the own speaker, ``"contrast"`` takes
    ``1 - sigmoid(own) + max sigmoid(other)``. The mean over utterances is
    returned, where the paper takes the sum.

    Wan, L., Wang, Q., Papir, A. and Moreno, I. L. (2018), "Generalized
    end-to-end loss for speaker verification".
    """

    def __init__(self, method="softmax", init_w=10.0, init_b=-5.0):
        super().__init__()
        if method not in ("softmax", "contrast"):
            raise ValueError("method must be 'softmax' or 'contrast'")
        self.method = method
        self.w = Parameter(np.array([float(init_w)]))
        self.b = Parameter(np.array([float(init_b)]))

    def similarity(self, embeddings):
        """``(speakers * utterances, speakers)`` matrix of scaled cosines."""
        e = Tensor._wrap(embeddings)
        n, m, d = e.shape
        if n < 2 or m < 2:
            raise ValueError("GE2E needs at least 2 speakers with 2 utterances each")
        e = _unit(e)
        total = e.sum(axis=1, keepdims=True)
        others = _unit(total.reshape(n, d))
        own = _unit((total - e) * (1.0 / (m - 1)))
        cosine = e.reshape(n * m, d) @ others.transpose()
        mine = np.repeat(np.arange(n), m)
        is_own = np.eye(n, dtype=bool)[mine]
        own_cosine = (e * own).sum(axis=-1).reshape(n * m, 1)
        cosine = Tensor.where(is_own, own_cosine, cosine)
        # the paper keeps w positive
        return self.w.clip(1e-6, np.inf) * cosine + self.b

    def forward(self, embeddings):
        S = self.similarity(embeddings)
        rows = np.arange(S.shape[0])
        mine = np.repeat(np.arange(S.shape[1]), S.shape[0] // S.shape[1])
        if self.method == "softmax":
            return -F.log_softmax(S, axis=1)[rows, mine].mean()
        p = S.sigmoid()
        wrong = Tensor.where(np.eye(S.shape[1], dtype=bool)[mine], 0.0, p)
        return (1.0 - p[rows, mine] + wrong.max(axis=1)).mean()


def _unit(x, eps=1e-12):
    return x / (x * x).sum(axis=-1, keepdims=True).clip(eps, np.inf) ** 0.5


def _harmonic(n):
    """``L(k) = 1 + 1/2 + ... + 1/k`` for ``k = 0 .. n``."""
    return np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, n + 1))])


def _sample_violator(scores, positive, negatives, margin, rng):
    """Draw negatives, with replacement, until one violates the margin.

    Returns the negative and the number of draws, or ``(None, len(negatives))``.
    """
    drawn = negatives[rng.randint(len(negatives), size=len(negatives))]
    violates = scores[drawn] > scores[positive] - margin
    if not violates.any():
        return None, len(negatives)
    first = int(violates.argmax())
    return int(drawn[first]), first + 1


class WARPLoss(Module):
    """Weighted approximate-rank pairwise loss, for ranking many labels.

    For each correct label it draws wrong labels until one scores within
    ``margin`` of it. The number of draws ``N`` estimates the rank of the
    correct label as ``(wrong labels) // N``, and the hinge of that pair gets
    the weight ``1 + 1/2 + ... + 1/rank``. Errors near the top of the ranking
    thus count more, at a low cost per step. ``target`` is one label per row,
    or a 0/1 matrix like ``scores``. The result is random; it is the mean over
    the correct labels.

    Weston, J., Bengio, S. and Usunier, N. (2010), "Large scale image
    annotation: learning to rank with joint word-image embeddings"; (2011),
    "WSABIE: scaling up to large vocabulary image annotation".
    """

    def __init__(self, margin=1.0, rng=None):
        super().__init__()
        if not np.isfinite(margin):
            raise ValueError(f"margin must be a finite number, got {margin!r}")
        self.margin = margin
        self.rng = check_random_state(rng)

    def forward(self, scores, target):
        target = _array(target)
        n, n_labels = scores.shape
        if target.ndim == 1:
            target = np.eye(n_labels, dtype=bool)[target.astype(np.int64)]
        if target.shape != scores.shape:
            raise ValueError("the target must be one label per row or a 0/1 matrix like the "
                             f"scores, got scores {scores.shape} and target {target.shape}")
        harmonic = _harmonic(n_labels)
        rows, positives, negatives, weights = [], [], [], []
        for i, row in enumerate(target.astype(bool)):
            wrong = np.flatnonzero(~row)
            for y in np.flatnonzero(row):
                if not len(wrong):
                    continue
                j, draws = _sample_violator(scores.data[i], y, wrong, self.margin, self.rng)
                if j is not None:
                    rows.append(i)
                    positives.append(y)
                    negatives.append(j)
                    weights.append(harmonic[len(wrong) // draws])
        n_pairs = max(1, int(target.sum()))
        if not rows:
            return (scores * 0.0).sum()
        hinge = scores[rows, negatives] - scores[rows, positives] + self.margin
        return (hinge * np.asarray(weights, dtype=scores.dtype)).sum() * (1.0 / n_pairs)


class PermutationInvariantLoss(Module):
    """Loss of the best one-to-one match of estimated and true sources.

    A source separation net has no fixed order of its outputs. This loss takes
    ``(batch, sources, ...)`` estimates and targets, computes the loss of each
    estimate with each target, and keeps the assignment with the smallest mean.
    ``pair_loss(estimates, targets)`` gets broadcast tensors and returns
    elementwise values; the default is the squared error. The assignment of the
    last call is in ``last_permutation_``: ``[b, i]`` is the target of estimate
    ``i``. The paper tries all orders; the Hungarian method finds the same
    minimum.

    Yu, D., Kolbaek, M., Tan, Z.-H. and Jensen, J. (2017), "Permutation
    invariant training of deep models for speaker-independent multi-talker
    speech separation". The loss over whole signals, as here, is from
    Kolbaek, M., Yu, D., Tan, Z.-H. and Jensen, J. (2017), "Multi-talker speech
    separation with utterance-level permutation invariant training of deep
    recurrent neural networks".
    """

    def __init__(self, pair_loss=None):
        super().__init__()
        self.pair_loss = pair_loss

    def forward(self, estimates, targets):
        estimates, targets = Tensor._wrap(estimates), Tensor._wrap(targets)
        if estimates.shape != targets.shape:
            raise ValueError("estimates and targets need the same shape")
        batch, sources = estimates.shape[:2]
        rest = estimates.shape[2:]
        e = estimates.reshape(batch, sources, 1, *rest)
        t = targets.reshape(batch, 1, sources, *rest)
        pairs = (e - t) ** 2 if self.pair_loss is None else self.pair_loss(e, t)
        if rest:
            pairs = pairs.mean(axis=tuple(range(3, pairs.ndim)))
        order = np.array([linear_sum_assignment(cost)[1] for cost in pairs.data])
        self.last_permutation_ = order
        return pairs[np.arange(batch)[:, None], np.arange(sources), order].mean()


class LDAMLoss(Module):
    """Cross-entropy with a larger margin for rare classes.

    The logit of the true class ``j`` is lowered by ``C / n_j**(1/4)``, where
    ``n_j`` is its number of training samples and ``C`` makes the largest margin
    ``max_margin``. ``scale`` multiplies the logits after the margin; use it (the
    authors use 30) when the logits are cosines. ``weight`` gives class weights,
    for the deferred re-weighting of the paper, and the mean is then weighted.

    Cao, K., Wei, C., Gaidon, A., Arechiga, N. and Ma, T. (2019), "Learning
    imbalanced datasets with label-distribution-aware margin loss".
    """

    def __init__(self, class_counts, max_margin=0.5, scale=1.0, weight=None):
        super().__init__()
        counts = np.asarray(class_counts, float)
        if not (counts > 0).all():
            raise ValueError("each class count must be positive")
        margins = counts ** -0.25
        self.margins = margins * (max_margin / margins.max())
        self.scale = scale
        self.weight = None if weight is None else np.asarray(weight, float)

    def forward(self, logits, target):
        target = _array(target, np.int64)
        rows = np.arange(len(target))
        margin = np.zeros(logits.shape, dtype=logits.dtype)
        margin[rows, target] = self.margins[target]
        picked = -F.log_softmax((logits - margin) * self.scale, axis=1)[rows, target]
        if self.weight is None:
            return picked.mean()
        w = self.weight[target].astype(logits.dtype)
        return (picked * w).sum() * (1.0 / w.sum())


__all__ = ["GE2ELoss", "WARPLoss", "PermutationInvariantLoss", "LDAMLoss"]
