"""Triangular-chain CRF (Jeong and Lee, "Triangular-chain Conditional Random
Fields", IEEE TASLP 16(7), 2008): one intent and one slot label per token,
scored together.

The model is a linear-chain CRF with one more variable, the intent ``z``, that
joins every slot label. Use it when the two tasks inform each other, as in
spoken language understanding: the words decide which intent fits, and the
intent decides which slots are probable or possible.

The score of an intent and a slot path is::

    intent_bias[z] + sum_t x_t . intent_weights[:, z]
    + sum_t (x_t . weights[:, y_t] + bias[y_t] + intent_label[z, y_t])
    + start[y_0] + sum_t transitions[y_{t-1}, y_t] + end[y_last]

and ``p(z, y | x)`` is its exponential over the sum of all intents and paths.
The sum and the best pair take one linear-chain pass for each intent.

This is the form of equation 5 of Xu and Sarikaya (2013), with linear features
in place of their convolutional network. The biases and the start and end
scores are not in that equation: they are those of ``LinearChainCRF``.
Differences from Jeong and Lee: the
emission weights of the labels and the transitions are shared by all intents
(the paper also has weights for each intent), the intent reads the same token
features as the slots, summed over the sentence, and training is L-BFGS from
zero over all intents. ``restrict_labels`` is the label restriction of Xu and
Sarikaya.
"""
import numpy as np
from scipy import sparse

from ..base import BaseEstimator, check_is_fitted
from ..utils._index32 import narrow_indices
from . import _chain
from ._base import (flatten, minimize_lbfgs, pack, refuse_empty_sentences,
                    token_weights, unpack)


def _sentence_matrix(X, n_features):
    """``flatten`` with the checks of the sentences."""
    if sparse.issparse(X):
        raise ValueError("X must be a list of sentences")
    if len(X) == 0:
        raise ValueError("X has no sentence")
    for i, sentence in enumerate(X):
        if getattr(sentence, "ndim", None) != 2:
            raise ValueError(f"sentence {i} must be a 2-D array, one row for "
                             "each token")
    refuse_empty_sentences([sentence.shape[0] for sentence in X])
    A, lengths = flatten(X, n_features)
    if not np.isfinite(A.data).all():
        raise ValueError("X holds a value that is NaN or infinite")
    return A, lengths


def _sum_by_sentence(lengths):
    """Matrix ``(S, N)`` that adds the token rows of each sentence."""
    n_tokens = int(lengths.sum())
    indptr = np.concatenate(([0], np.cumsum(lengths)))
    return narrow_indices(sparse.csr_array(
        (np.ones(n_tokens), np.arange(n_tokens), indptr),
        shape=(len(lengths), n_tokens)))


def _chains(emissions, intent_label, allowed, transitions, start, end):
    """The linear chain of each intent over the labels that it allows:
    ``(z, labels, (emissions, transitions, start, end))``."""
    for z, mask in enumerate(allowed):
        labels = np.flatnonzero(mask)
        yield z, labels, (emissions[:, labels] + intent_label[z, labels],
                          transitions[np.ix_(labels, labels)], start[labels],
                          end[labels])


def _joint_log_z(intent_scores, chains, lengths):
    """``log sum_y exp score(z, y)`` for each sentence and intent ``(S, Z)``."""
    log_z = intent_scores.copy()
    for z, _, (emit, transitions, start, end) in chains:
        log_z[:, z] += _chain.log_partition(emit, lengths, transitions, start, end)
    return log_z


class TriangularChainCRF(BaseEstimator):
    """A CRF that labels the intent of a sentence and the slot of each token.

    Parameters
    ----------
    l2 : penalty ``0.5 * l2 * ||params||^2`` on the two weight tables, the
        transitions and the intent-label scores; the biases, start and end are
        free. The objective is divided by the total sentence weight.
    max_iter, tol : limits of L-BFGS.
    restrict_labels : an intent can use only the slot labels that its training
        sentences have. When False, each intent can use each label.
    n_features, n_labels : table size and slot label count; inferred when None.

    ``fit(X, y, sample_weight)``: ``X`` is a list of sentences, in one of the
    forms of the other taggers. ``y`` holds one ``(intent, labels)`` pair for
    each sentence: an intent of any sortable type, and an int array with one
    slot label for each token. ``sample_weight`` is one array for each
    sentence, one weight for each token; the mean is the weight of the
    sentence, and a sentence of weight 0 is left out.

    Fitted: ``intents_``, ``weights_`` ``(n_features, n_labels)``, ``bias_``,
    ``intent_weights_`` ``(n_features, n_intents)``, ``intent_bias_``,
    ``intent_label_`` ``(n_intents, n_labels)``, ``allowed_labels_`` (bool, the
    same shape), ``transitions_`` (row = previous label), ``start_``, ``end_``,
    ``n_features_``, ``n_labels_``, ``n_iter_``.
    """

    _estimator_tags = {"input": "frames"}

    def __init__(self, l2=1.0, max_iter=100, tol=1e-5, restrict_labels=True,
                 n_features=None, n_labels=None):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.restrict_labels = restrict_labels
        self.n_features = n_features
        self.n_labels = n_labels

    def _training_set(self, X, y, sample_weight):
        A, lengths = _sentence_matrix(X, self.n_features)
        if len(y) != len(lengths):
            raise ValueError(f"X has {len(lengths)} sentences and y has {len(y)}")
        for i, (pair, length) in enumerate(zip(y, lengths)):
            if len(pair) != 2 or np.ndim(pair[0]) != 0 \
                    or np.shape(pair[1]) != (length,):
                raise ValueError(f"y[{i}] must be a pair of an intent and "
                                 f"{length} slot labels")
        labels = np.concatenate([np.asarray(pair[1]) for pair in y])
        if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0:
            raise ValueError("slot labels must be integers that are 0 or more")
        n_labels = self.n_labels or int(labels.max()) + 1
        if labels.max() >= n_labels:
            raise ValueError(f"a slot label is not below n_labels={n_labels}")
        if sample_weight is not None and (
                len(sample_weight) != len(lengths)
                or any(np.shape(w) != (n,) for w, n in zip(sample_weight, lengths))):
            raise ValueError("sample_weight must hold one array for each "
                             "sentence, with one weight for each token")
        token_weight = token_weights(sample_weight, len(labels))
        offsets = np.cumsum(lengths) - lengths
        weight = np.add.reduceat(token_weight, offsets) / lengths
        used = weight > 0
        names = [pair[0] for pair, keep in zip(y, used) if keep]
        if len({isinstance(name, str) for name in names}) > 1:
            raise ValueError("the intents mix strings with other types")
        intents = np.array(names)
        if intents.dtype.kind == "f" and not np.isfinite(intents).all():
            raise ValueError("an intent is NaN or infinite")
        keep = np.repeat(used, lengths)
        self.intents_, gold_intent = np.unique(intents, return_inverse=True)
        self.n_features_, self.n_labels_ = A.shape[1], n_labels
        return A[keep], lengths[used], labels[keep], gold_intent, weight[used]

    def _objective(self, A, lengths, labels, gold_intent, weight):
        """The full-batch objective ``theta -> (value, gradient)``."""
        n_features, n_labels = self.n_features_, self.n_labels_
        n_intents, n_tokens = len(self.intents_), len(labels)
        shapes = [(n_features, n_labels), (n_labels,),
                  (n_features, n_intents), (n_intents,),
                  (n_intents, n_labels), (n_labels, n_labels),
                  (n_labels,), (n_labels,)]
        sentence = np.repeat(np.arange(len(lengths)), lengths)
        first = np.cumsum(lengths) - lengths
        last = first + lengths - 1
        inner = np.ones(n_tokens, dtype=bool)
        inner[first] = False
        after = np.flatnonzero(inner)
        rows = np.arange(n_tokens)
        token_weight = weight[sentence]
        token_intent = gold_intent[sentence]

        # Observed feature counts do not depend on the parameters.
        gold = np.zeros((n_tokens, n_labels))
        gold[rows, labels] = token_weight
        gold_intents = np.zeros((len(lengths), n_intents))
        gold_intents[np.arange(len(lengths)), gold_intent] = weight
        F = _sum_by_sentence(lengths) @ A
        intent_label_count = np.zeros((n_intents, n_labels))
        np.add.at(intent_label_count, (token_intent, labels), token_weight)
        edge_count = np.zeros((n_labels, n_labels))
        np.add.at(edge_count, (labels[after - 1], labels[after]),
                  token_weight[after])
        observed = [A.T @ gold, gold.sum(axis=0), F.T @ gold_intents,
                    gold_intents.sum(axis=0), intent_label_count, edge_count,
                    gold[first].sum(axis=0), gold[last].sum(axis=0)]
        observed_flat = pack(*observed)
        penalised = pack(*[np.full(shape, float(len(shape) == 2))
                           for shape in shapes])
        total = weight.sum()

        def objective(theta):
            (weights, bias, intent_weights, intent_bias, intent_label,
             transitions, start, end) = unpack(theta, *shapes)
            emissions = A @ weights + bias
            intent_scores = F @ intent_weights + intent_bias
            chains = list(_chains(emissions, intent_label, self.allowed_labels_,
                                  transitions, start, end))
            joint = _joint_log_z(intent_scores, chains, lengths)
            log_z = _chain.logsumexp(joint, axis=1)
            posterior = weight[:, None] * np.exp(joint - log_z[:, None])

            node = np.zeros((n_tokens, n_labels))
            d_intent_label = np.zeros((n_intents, n_labels))
            d_transitions = np.zeros((n_labels, n_labels))
            d_start, d_end = np.zeros(n_labels), np.zeros(n_labels)
            for z, used, (emit, trans, start_z, end_z) in chains:
                _, log_node, edge = _chain.forward_backward(
                    emit, lengths, trans, start_z, end_z, posterior[:, z])
                share = posterior[sentence, z, None] * np.exp(log_node)
                node[:, used] += share
                d_intent_label[z, used] = share.sum(axis=0)
                d_transitions[np.ix_(used, used)] += edge
                d_start[used] += share[first].sum(axis=0)
                d_end[used] += share[last].sum(axis=0)

            expected = pack(A.T @ node, node.sum(axis=0), F.T @ posterior,
                            posterior.sum(axis=0), d_intent_label,
                            d_transitions, d_start, d_end)
            shrunk = penalised * theta
            loss = (weight @ log_z - observed_flat @ theta
                    + 0.5 * self.l2 * (shrunk @ theta))
            gradient = expected - observed_flat + self.l2 * shrunk
            return loss / total, gradient / total

        return objective, shapes

    def fit(self, X, y, sample_weight=None):
        A, lengths, labels, gold_intent, weight = self._training_set(
            X, y, sample_weight)
        n_intents = len(self.intents_)
        self.allowed_labels_ = np.full((n_intents, self.n_labels_),
                                       not self.restrict_labels)
        self.allowed_labels_[np.repeat(gold_intent, lengths), labels] = True
        objective, shapes = self._objective(A, lengths, labels, gold_intent,
                                            weight)
        result = minimize_lbfgs(
            objective, np.zeros(sum(int(np.prod(s)) for s in shapes)),
            self.max_iter, self.tol)
        (self.weights_, self.bias_, self.intent_weights_, self.intent_bias_,
         self.intent_label_, self.transitions_, self.start_,
         self.end_) = unpack(result.x, *shapes)
        self.n_iter_ = result.nit
        return self

    def _scores(self, X):
        """Intent scores ``(S, Z)``, the chain of each intent and the lengths."""
        check_is_fitted(self, "intents_")
        A, lengths = _sentence_matrix(X, self.n_features_)
        emissions = A @ self.weights_ + self.bias_
        intent_scores = (_sum_by_sentence(lengths) @ A) @ self.intent_weights_ \
            + self.intent_bias_
        chains = list(_chains(emissions, self.intent_label_,
                              self.allowed_labels_, self.transitions_,
                              self.start_, self.end_))
        return intent_scores, chains, lengths

    def predict(self, X):
        """The most probable ``(intent, labels)`` pair of each sentence, found
        in one search over all intents and paths."""
        intent_scores, chains, lengths = self._scores(X)
        cuts = np.cumsum(lengths)[:-1]
        first = np.concatenate(([0], cuts))
        total = intent_scores.copy()
        paths = []
        for z, used, (emit, transitions, start, end) in chains:
            path = np.concatenate(_chain.viterbi(emit, lengths, transitions,
                                                 start, end))
            score = emit[np.arange(len(path)), path]
            score[1:] += transitions[path[:-1], path[1:]]
            # The first token of a sentence has a start score, not a transition.
            score[first] = emit[first, path[first]] + start[path[first]]
            total[:, z] += np.add.reduceat(score, first) \
                + end[path[first + lengths - 1]]
            paths.append(np.split(used[path], cuts))
        best = total.argmax(axis=1)
        return [(self.intents_[z], paths[z][s]) for s, z in enumerate(best)]

    def predict_intent_proba(self, X):
        """``p(intent | sentence)``, summed over all slot paths: ``(S, Z)`` in
        the order of ``intents_``."""
        intent_scores, chains, lengths = self._scores(X)
        joint = _joint_log_z(intent_scores, chains, lengths)
        return np.exp(joint - _chain.logsumexp(joint, axis=1)[:, None])

    def predict_scores(self, X):
        """Log probability ``(T, n_labels)`` of each slot label at each token,
        summed over the intents; ``-inf`` for a label that no intent allows."""
        intent_scores, chains, lengths = self._scores(X)
        joint = _joint_log_z(intent_scores, chains, lengths)
        log_intent = joint - _chain.logsumexp(joint, axis=1)[:, None]
        sentence = np.repeat(np.arange(len(lengths)), lengths)
        by_intent = np.full((len(chains), len(sentence), self.n_labels_), -np.inf)
        for z, used, (emit, transitions, start, end) in chains:
            log_node = _chain.forward_backward(emit, lengths, transitions,
                                               start, end)[1]
            by_intent[z][:, used] = log_node + log_intent[sentence, z, None]
        return np.split(_chain.logsumexp(by_intent, axis=0),
                        np.cumsum(lengths)[:-1])

    def score(self, X, y):
        """Frame accuracy: the fraction of sentences with the right intent and
        the right label at every token."""
        return float(np.mean([
            intent == true_intent and np.array_equal(labels, true_labels)
            for (intent, labels), (true_intent, true_labels)
            in zip(self.predict(X), y, strict=True)]))


__all__ = ["TriangularChainCRF"]
