"""A tagger without a chain: each token gets the label with the best score.

It is the baseline that the chain models must beat, and it is fast. The loss
is the multinomial logistic loss (full batch, L-BFGS), the perceptron loss
(Collins, 2002, without the chain) or the passive-aggressive loss PA-I
(Crammer et al., 2006). The two online losses visit the tokens in random order
and return the average of the weights, kept with the trick of the structured
perceptron: the average over ``n`` steps is ``W - U / n``.
"""
import numpy as np

from ..utils import check_random_state
from ._base import SequenceTagger, minimize_lbfgs, pack, unpack


class HashedLinearTagger(SequenceTagger):
    """A linear classifier of tokens over hashed, sparse or dense features.

    Parameters
    ----------
    loss : ``"logistic"``, ``"perceptron"`` or ``"passive_aggressive"``.
        The online losses run ``max_iter`` epochs over the tokens;
        passive-aggressive uses the step cap ``C = 1 / l2``.
    l2 : penalty ``0.5 * l2 * ||weights||^2`` of the logistic loss (the bias
        is free). The sum of the token losses is minimised, the same scale as
        scikit-learn with ``C = 1 / l2``.

    ``fit(X, y, sample_weight)`` uses one weight per token.
    """

    _estimator_tags = {"input": "sequence"}

    def __init__(self, loss="logistic", l2=1.0, max_iter=100, tol=1e-5,
                 n_features=None, n_labels=None, random_state=None):
        self.loss = loss
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.n_features = n_features
        self.n_labels = n_labels
        self.random_state = random_state

    def _fit_logistic(self, corpus):
        n_features, n_labels = self.n_features_, self.n_labels_
        A, labels, weight = corpus.A, corpus.labels, corpus.token_weight
        A_t = A.T.tocsr()
        rows = np.arange(len(labels))
        total = weight.sum()

        def objective(theta):
            weights, bias = unpack(theta, (n_features, n_labels), (n_labels,))
            scores = A @ weights + bias
            scores -= scores.max(axis=1, keepdims=True)
            log_norm = np.log(np.exp(scores).sum(axis=1))
            loss = (weight * (log_norm - scores[rows, labels])).sum()
            probability = np.exp(scores - log_norm[:, None])
            probability *= weight[:, None]
            probability[rows, labels] -= weight
            value = loss + 0.5 * self.l2 * (weights ** 2).sum()
            gradient = pack(A_t @ probability + self.l2 * weights,
                            probability.sum(axis=0))
            return value / total, gradient / total

        result = minimize_lbfgs(objective, np.zeros(n_features * n_labels + n_labels),
                                self.max_iter, self.tol)
        self.n_iter_ = result.nit
        return unpack(result.x, (n_features, n_labels), (n_labels,))

    def _fit_online(self, corpus):
        n_labels = self.n_labels_
        rng = check_random_state(self.random_state)
        A = corpus.A
        A.sum_duplicates()
        indptr, indices, data = A.indptr, A.indices, A.data
        weights = np.zeros((self.n_features_, n_labels))
        bias = np.zeros(n_labels)
        weighted_weights = np.zeros_like(weights)
        weighted_bias = np.zeros_like(bias)
        passive_aggressive = self.loss == "passive_aggressive"
        cap = 1.0 / self.l2 if passive_aggressive else None
        step = 0
        for _ in range(self.max_iter):
            for token in rng.permutation(len(corpus.labels)):
                lo, hi = indptr[token], indptr[token + 1]
                columns, values = indices[lo:hi], data[lo:hi]
                scores = values @ weights[columns] + bias
                gold = corpus.labels[token]
                scores_wrong = scores.copy()
                scores_wrong[gold] = -np.inf
                wrong = scores_wrong.argmax()
                gain = corpus.token_weight[token]
                if passive_aggressive:
                    shortfall = 1.0 - scores[gold] + scores[wrong]
                    if shortfall <= 0:
                        step += 1
                        continue
                    gain *= min(cap, shortfall / (2.0 * (values @ values + 1.0)))
                elif scores[wrong] < scores[gold]:
                    step += 1
                    continue
                for label, sign in ((gold, gain), (wrong, -gain)):
                    delta = sign * values
                    weights[columns, label] += delta
                    weighted_weights[columns, label] += step * delta
                    bias[label] += sign
                    weighted_bias[label] += step * sign
                step += 1
        self.n_iter_ = self.max_iter
        return weights - weighted_weights / step, bias - weighted_bias / step

    def fit(self, X, y, sample_weight=None):
        corpus = self._corpus(X, y, sample_weight, per_sentence=False)
        if self.loss == "logistic":
            self.weights_, self.bias_ = self._fit_logistic(corpus)
        elif self.loss in ("perceptron", "passive_aggressive"):
            self.weights_, self.bias_ = self._fit_online(corpus)
        else:
            raise ValueError(f"unknown loss {self.loss!r}")
        return self


__all__ = ["HashedLinearTagger"]
