"""Maximum-entropy Markov model (McCallum, Freitag and Pereira, 2000).

Each label is predicted from the features of its token and the previous
label::

    P(y_t | x_t, y_{t-1}) = softmax(emission_t + transitions[y_{t-1}])

Training sees the gold previous label, so it is one softmax regression over
tokens. Decoding uses Viterbi over the local log probabilities.

LABEL BIAS. Each step is normalised on its own, so a previous label with few
likely successors passes its probability on whatever the features say. The
observation is then nearly ignored. The CRF removes this with one
normaliser for the whole path (see ``LinearChainCRF``).
"""
import numpy as np
from scipy import sparse

from ..utils._index32 import narrow_indices
from ._base import ChainTagger, minimize_lbfgs, pack, unpack


class MEMM(ChainTagger):
    """A locally normalised chain, trained with L-BFGS on gold previous labels.

    ``l2`` penalises the weights and the transitions; bias and start are free.
    The sum of the token losses is minimised (see ``HashedLinearTagger``).
    ``end_`` is zero: this model has no end score. ``fit(X, y, sample_weight)``
    uses one weight per token.
    """

    _estimator_tags = {"input": "sequence"}

    local = True

    def __init__(self, l2=1.0, max_iter=100, tol=1e-5, n_features=None,
                 n_labels=None, random_state=None):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.n_features = n_features
        self.n_labels = n_labels
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        corpus = self._corpus(X, y, sample_weight, per_sentence=False)
        n_features, n_labels = self.n_features_, self.n_labels_
        A, labels, weight = corpus.A, corpus.labels, corpus.token_weight
        n_tokens = len(labels)
        rows = np.arange(n_tokens)
        is_first = np.zeros(n_tokens, dtype=bool)
        is_first[corpus.offsets] = True
        previous = labels[np.maximum(rows - 1, 0)]
        after = np.flatnonzero(~is_first)
        previous_label = narrow_indices(sparse.csr_array(
            (np.ones(len(after)), previous[after],
             np.concatenate(([0], np.cumsum(~is_first)))),
            shape=(n_tokens, n_labels)))
        A_t = A.T.tocsr()
        shapes = [(n_features, n_labels), (n_labels,), (n_labels, n_labels),
                  (n_labels,)]
        total = weight.sum()

        def objective(theta):
            weights, bias, transitions, start = unpack(theta, *shapes)
            scores = A @ weights + bias + previous_label @ transitions
            scores[is_first] += start
            scores -= scores.max(axis=1, keepdims=True)
            log_norm = np.log(np.exp(scores).sum(axis=1))
            loss = (weight * (log_norm - scores[rows, labels])).sum()
            d_scores = np.exp(scores - log_norm[:, None])
            d_scores *= weight[:, None]
            d_scores[rows, labels] -= weight
            penalty = 0.5 * self.l2 * ((weights ** 2).sum() + (transitions ** 2).sum())
            gradient = pack(A_t @ d_scores + self.l2 * weights,
                            d_scores.sum(axis=0),
                            previous_label.T @ d_scores + self.l2 * transitions,
                            d_scores[is_first].sum(axis=0))
            return (loss + penalty) / total, gradient / total

        result = minimize_lbfgs(objective, np.zeros(sum(map(np.prod, shapes))),
                                self.max_iter, self.tol)
        self.n_iter_ = result.nit
        (self.weights_, self.bias_, self.transitions_,
         self.start_) = unpack(result.x, *shapes)
        self.end_ = np.zeros(n_labels)
        return self


__all__ = ["MEMM"]
