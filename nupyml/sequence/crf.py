"""Linear-chain conditional random field (Lafferty, McCallum and Pereira, 2001).

A CRF scores a whole label path, so the labels of a sentence are decided
together. The score of a path is the sum of the emissions of its labels, the
transitions between neighbours, a start score and an end score. The model is
discriminative: it needs no model of the features, so any feature of the
sentence may enter the emissions. It is a logistic regression over paths.

The gradient of the log-likelihood is the observed minus the expected feature
counts. Forward-backward in ``_chain`` gives the expectations.
"""
import numpy as np

from ..utils import check_random_state
from ._base import (ChainTagger, compact_rows, minimize_lbfgs, pack, token_ranges,
                    unpack)
from . import _chain

ADAGRAD_EPSILON = 1e-8


def negative_log_likelihood(emissions, lengths, labels, token_weight,
                            sentence_weight, transitions, start, end):
    """Weighted negative log-likelihood and its gradient before the features.

    Returns ``(loss, d_emissions (N, K), d_transitions, d_start, d_end)``.
    """
    n_tokens, n_labels = emissions.shape
    first = np.cumsum(lengths) - lengths
    last = first + lengths - 1
    log_z, log_node, expected_edge = _chain.forward_backward(
        emissions, lengths, transitions, start, end, sentence_weight)
    node = np.exp(log_node)

    inner = np.ones(n_tokens, dtype=bool)
    inner[first] = False
    after = np.flatnonzero(inner)
    before_label, after_label = labels[after - 1], labels[after]
    pair_weight = token_weight[after]
    observed_edge = np.bincount(
        before_label * n_labels + after_label, pair_weight,
        minlength=n_labels ** 2).reshape(n_labels, n_labels)

    rows = np.arange(n_tokens)
    gold = ((token_weight * emissions[rows, labels]).sum()
            + (sentence_weight * (start[labels[first]] + end[labels[last]])).sum()
            + (pair_weight * transitions[before_label, after_label]).sum())
    loss = (sentence_weight * log_z).sum() - gold

    d_emissions = token_weight[:, None] * node
    d_emissions[rows, labels] -= token_weight
    d_start = (sentence_weight[:, None] * node[first]).sum(axis=0) - np.bincount(
        labels[first], sentence_weight, minlength=n_labels)
    d_end = (sentence_weight[:, None] * node[last]).sum(axis=0) - np.bincount(
        labels[last], sentence_weight, minlength=n_labels)
    return loss, d_emissions, expected_edge - observed_edge, d_start, d_end


class LinearChainCRF(ChainTagger):
    """A linear-chain CRF over sentences of feature rows.

    Parameters
    ----------
    solver : ``"lbfgs"`` (full batch, ``max_iter`` iterations) or ``"adagrad"``
        (mini-batches of ``batch_size`` sentences, ``max_iter`` epochs, step
        ``learning_rate``).
    l2 : penalty ``0.5 * l2 * ||params||^2`` on the weights and the
        transitions; bias, start and end are free. The objective is divided by
        the total sentence weight. AdaGrad reads only the weight rows of the
        features of a batch, and gives a row the penalty of the batches it
        missed when it next reads the row.
    n_features, n_labels : table size and label count; inferred when None.

    ``fit(X, y, sample_weight)`` takes one weight per token; the mean weight of
    a sentence is the weight of that sentence.
    """

    _estimator_tags = {"input": "sequence"}

    def __init__(self, solver="lbfgs", l2=1.0, max_iter=100, tol=1e-5,
                 batch_size=512, learning_rate=0.1, n_features=None,
                 n_labels=None, random_state=None):
        self.solver = solver
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_features = n_features
        self.n_labels = n_labels
        self.random_state = random_state

    def _objective(self, corpus):
        """The full-batch objective ``theta -> (value, gradient)``."""
        n_features, n_labels = self.n_features_, self.n_labels_
        shapes = [(n_features, n_labels), (n_labels,), (n_labels, n_labels),
                  (n_labels,), (n_labels,)]
        total = corpus.sentence_weight.sum()
        A_t = corpus.A.T.tocsr()

        def objective(theta):
            weights, bias, transitions, start, end = unpack(theta, *shapes)
            emissions = corpus.A @ weights + bias
            loss, d_emit, d_trans, d_start, d_end = negative_log_likelihood(
                emissions, corpus.lengths, corpus.labels, corpus.token_weight,
                corpus.sentence_weight, transitions, start, end)
            penalty = 0.5 * self.l2 * ((weights ** 2).sum() + (transitions ** 2).sum())
            gradient = pack(A_t @ d_emit + self.l2 * weights, d_emit.sum(axis=0),
                            d_trans + self.l2 * transitions, d_start, d_end)
            return (loss + penalty) / total, gradient / total

        return objective, shapes

    def _fit_adagrad(self, corpus):
        n_features, n_labels = self.n_features_, self.n_labels_
        rng = check_random_state(self.random_state)
        params = [np.zeros((n_features, n_labels)), np.zeros(n_labels),
                  np.zeros((n_labels, n_labels)), np.zeros(n_labels),
                  np.zeros(n_labels)]
        squares = [np.zeros_like(p) for p in params]
        weights, bias, transitions, start, end = params
        total = corpus.sentence_weight.sum()
        penalty = self.l2 / total
        sentences = np.arange(len(corpus.lengths))
        penalised_at = np.zeros(n_features, dtype=np.intp)
        step = 0
        previous = np.inf
        for epoch in range(self.max_iter):
            rng.shuffle(sentences)
            epoch_loss = 0.0
            for lo in range(0, len(sentences), self.batch_size):
                batch = sentences[lo:lo + self.batch_size]
                tokens = token_ranges(corpus.offsets, corpus.lengths, batch)
                A, columns = compact_rows(corpus.A[tokens])
                sentence_weight = corpus.sentence_weight[batch]
                step += 1
                loss, d_emit, d_trans, d_start, d_end = negative_log_likelihood(
                    A @ weights[columns] + bias, corpus.lengths[batch],
                    corpus.labels[tokens], corpus.token_weight[tokens],
                    sentence_weight, transitions, start, end)
                epoch_loss += loss
                # The batch stands for the corpus, so a sentence weight counts
                # against all sentences and not only those of its batch.
                scale = len(sentences) / (len(batch) * total)
                missed = (step - penalised_at[columns])[:, None]
                penalised_at[columns] = step
                grad = (A.T @ d_emit) * scale + penalty * missed * weights[columns]
                squares[0][columns] += grad ** 2
                weights[columns] -= self.learning_rate * grad / (
                    np.sqrt(squares[0][columns]) + ADAGRAD_EPSILON)
                for i, grad in ((1, d_emit.sum(axis=0) * scale),
                                (2, d_trans * scale + penalty * transitions),
                                (3, d_start * scale), (4, d_end * scale)):
                    squares[i] += grad ** 2
                    params[i] -= self.learning_rate * grad / (
                        np.sqrt(squares[i]) + ADAGRAD_EPSILON)
            epoch_loss /= total
            if abs(previous - epoch_loss) < self.tol * max(1.0, abs(epoch_loss)):
                break
            previous = epoch_loss
        self.n_iter_ = epoch + 1
        return params

    def fit(self, X, y, sample_weight=None):
        corpus = self._corpus(X, y, sample_weight, per_sentence=True)
        if self.solver == "lbfgs":
            objective, shapes = self._objective(corpus)
            result = minimize_lbfgs(objective, np.zeros(sum(map(np.prod, shapes))),
                                    self.max_iter, self.tol)
            params = unpack(result.x, *shapes)
            self.n_iter_ = result.nit
        elif self.solver == "adagrad":
            params = self._fit_adagrad(corpus)
        else:
            raise ValueError(f"unknown solver {self.solver!r}")
        (self.weights_, self.bias_, self.transitions_, self.start_,
         self.end_) = params
        return self


__all__ = ["LinearChainCRF"]
