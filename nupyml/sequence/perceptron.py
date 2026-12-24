"""Structured perceptron with weight averaging (Collins, 2002).

The CRF needs the expected feature counts, which is a sum over all label
paths. The structured perceptron replaces that sum with the one best path from
Viterbi: on a sentence that it gets wrong, it adds the features of the gold
path and subtracts those of the predicted path.

The last weights jump with the last sentences. The average of the weights
after every step is far more stable, and Collins gives a bound for it. The
average is kept without storing a sum of whole weight arrays: with ``c`` the
number of steps so far, ``W`` the weights and ``U`` the sum of ``c * d`` over
all updates ``d``, the average over ``n`` steps is ``W - U / n``.
"""
import numpy as np

from ..utils import _check_count, check_random_state
from ._base import ChainTagger, compact_rows
from . import _chain


class StructuredPerceptron(ChainTagger):
    """Averaged structured perceptron: one Viterbi and one update per sentence.

    ``fit(X, y, sample_weight)`` takes one weight per token; the mean weight
    of a sentence scales the update of that sentence. Each epoch visits the
    sentences in a new random order.
    """

    _estimator_tags = {"input": "sequence"}

    def __init__(self, max_iter=10, n_features=None, n_labels=None,
                 random_state=None):
        self.max_iter = max_iter
        self.n_features = n_features
        self.n_labels = n_labels
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        _check_count(self.max_iter, "max_iter")
        corpus = self._corpus(X, y, sample_weight, per_sentence=True)
        n_labels = self.n_labels_
        rng = check_random_state(self.random_state)
        params = [np.zeros((self.n_features_, n_labels)), np.zeros(n_labels),
                  np.zeros((n_labels, n_labels)), np.zeros(n_labels),
                  np.zeros(n_labels)]
        weights, bias, transitions, start, end = params
        weighted_updates = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(self.max_iter):
            for sentence in rng.permutation(len(corpus.lengths)):
                tokens = slice(corpus.offsets[sentence],
                               corpus.offsets[sentence] + corpus.lengths[sentence])
                A, columns = compact_rows(corpus.A[tokens])
                gold = corpus.labels[tokens]
                emissions = A @ weights[columns] + bias
                predicted = _chain.viterbi(emissions, [len(gold)], transitions,
                                           start, end)[0]
                if (predicted != gold).any():
                    scale = corpus.sentence_weight[sentence]
                    rows = np.arange(len(gold))
                    d_emit = np.zeros_like(emissions)
                    d_emit[rows, gold] += scale
                    d_emit[rows, predicted] -= scale
                    d_trans = np.zeros_like(transitions)
                    np.add.at(d_trans, (gold[:-1], gold[1:]), scale)
                    np.add.at(d_trans, (predicted[:-1], predicted[1:]), -scale)
                    d_start = np.zeros(n_labels)
                    d_start[gold[0]] += scale
                    d_start[predicted[0]] -= scale
                    d_end = np.zeros(n_labels)
                    d_end[gold[-1]] += scale
                    d_end[predicted[-1]] -= scale
                    d_weights = A.T @ d_emit
                    weights[columns] += d_weights
                    weighted_updates[0][columns] += step * d_weights
                    for i, delta in ((1, d_emit.sum(axis=0)), (2, d_trans),
                                     (3, d_start), (4, d_end)):
                        params[i] += delta
                        weighted_updates[i] += step * delta
                step += 1
        (self.weights_, self.bias_, self.transitions_, self.start_,
         self.end_) = (p - u / step for p, u in zip(params, weighted_updates))
        return self


__all__ = ["StructuredPerceptron"]
