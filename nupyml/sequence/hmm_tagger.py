"""Generative bigram tagger: an HMM estimated from counts.

An HMM models how the words arise from the labels: ``P(y) P(x | y)``, with
each word depending only on its own label. Its parameters are counts, so it
trains in one pass and has no label bias. It cannot use overlapping features,
except in its model of unknown words.

A token is a row of ids. Column ``word_slot`` (0 by default) is the word id.
The other slots are ids that describe the word, for example hashed suffixes;
the model uses them only when the word id has not occurred in training.
"""
import numpy as np

from ..base import check_is_fitted
from ._base import ChainTagger, refuse_empty_sentences, token_weights

RARE_WORD_COUNT = 5


class HMMTagger(ChainTagger):
    """Bigram HMM tagger over id rows (the id form of the input only).

    Every probability is an add-``alpha`` estimate from the (weighted) counts.

    * Transition ``i -> j``: ``(count(i, j) + a) / (count(i, *) + a K)``;
      start and end the same way over the first and last labels.
    * A word id seen in training: ``log P(word | label)`` with
      ``(count(word, label) + a) / (count(label) + a V)``, where ``V`` is the
      number of distinct training word ids.
    * A word id not seen in training: ``log P(label)`` plus, for every other
      slot, ``log P(slot id | label)``. The slot counts come from the training
      tokens whose word id occurs at most 5 times, pooled over the slots, with
      ``V`` taken as the number of distinct slot ids of those tokens plus 1.

    The fitted tables are ``word_log_prob_ (n_features, K)``,
    ``slot_log_prob_ (n_features + 1, K)`` (the last row is any unseen id),
    ``prior_log_prob_ (K,)`` and ``seen_`` (word ids of training), besides
    ``transitions_``, ``start_`` and ``end_`` (log probabilities).
    """

    _estimator_tags = {"input": "sequence"}

    def __init__(self, alpha=1.0, n_features=None, n_labels=None, word_slot=0):
        self.alpha = alpha
        self.n_features = n_features
        self.n_labels = n_labels
        self.word_slot = word_slot

    @staticmethod
    def _ids(X):
        if not np.issubdtype(X[0].dtype, np.integer):
            raise TypeError("HMMTagger takes sentences of int id rows only")
        return np.concatenate(X), np.array([len(s) for s in X])

    def fit(self, X, y, sample_weight=None):
        ids, lengths = self._ids(X)
        refuse_empty_sentences(lengths)
        word_slot = self.word_slot
        if (isinstance(word_slot, bool) or not isinstance(word_slot, (int, np.integer))
                or not 0 <= word_slot < ids.shape[1]):
            raise ValueError("word_slot must be in [0, n_slots)")
        words = ids[:, word_slot]
        labels = np.concatenate(y).astype(np.intp)
        n_tokens = len(labels)
        weight = token_weights(sample_weight, n_tokens)
        self.n_features_ = self.n_features or int(ids.max()) + 1
        self.n_labels_ = n_labels = self.n_labels or int(labels.max()) + 1
        n_features, alpha = self.n_features_, self.alpha
        first = np.cumsum(lengths) - lengths
        last = first + lengths - 1
        if words.min() < 0 or words.max() >= n_features:
            raise ValueError(f"slot {word_slot} is the word id "
                             "and must be in [0, n_features)")

        inner = np.ones(n_tokens, dtype=bool)
        inner[first] = False
        after = np.flatnonzero(inner)

        def smooth(counts):
            counts = counts + alpha
            return np.log(counts / counts.sum(axis=-1, keepdims=True))

        pairs = np.bincount(labels[after - 1] * n_labels + labels[after],
                            weight[after], minlength=n_labels ** 2)
        self.transitions_ = smooth(pairs.reshape(n_labels, n_labels))
        self.start_ = smooth(np.bincount(labels[first], weight[first],
                                         minlength=n_labels))
        self.end_ = smooth(np.bincount(labels[last], weight[last],
                                       minlength=n_labels))

        occurrences = np.bincount(words, minlength=n_features)
        self.seen_ = np.flatnonzero(occurrences)
        label_total = np.bincount(labels, weight, minlength=n_labels)
        self.prior_log_prob_ = smooth(label_total)
        word_counts = np.bincount(words * n_labels + labels, weight,
                                  minlength=n_features * n_labels
                                  ).reshape(n_features, n_labels)
        denominator = label_total + alpha * len(self.seen_)
        self.word_log_prob_ = np.log((word_counts + alpha) / denominator)

        rare = occurrences[words] <= RARE_WORD_COUNT
        slots = np.delete(ids[rare], word_slot, axis=1)
        slot_labels = np.broadcast_to(labels[rare][:, None], slots.shape)
        slot_weight = np.broadcast_to(weight[rare][:, None], slots.shape)
        used = (slots >= 0) & (slots < n_features)
        slot_counts = np.bincount(
            slots[used] * n_labels + slot_labels[used], slot_weight[used],
            minlength=n_features * n_labels).reshape(n_features, n_labels)
        distinct = (slot_counts.sum(axis=1) > 0).sum() + 1
        denominator = slot_counts.sum(axis=0) + alpha * distinct
        self.slot_log_prob_ = np.log(
            np.vstack([slot_counts, np.zeros(n_labels)]) + alpha) - np.log(denominator)
        return self

    def _emit(self, X):
        check_is_fitted(self, "n_labels_")
        ids, lengths = self._ids(X)
        n_features = self.n_features_
        words = ids[:, self.word_slot]
        words = np.where((words >= 0) & (words < n_features), words, n_features)
        known = np.zeros(n_features + 1, dtype=bool)
        known[self.seen_] = True
        unknown_model = np.tile(self.prior_log_prob_, (len(ids), 1))
        for slot in range(ids.shape[1]):
            if slot == self.word_slot:
                continue
            column = ids[:, slot]
            usable = column >= 0
            column = np.where(column < n_features, column, n_features)
            unknown_model += np.where(usable[:, None], self.slot_log_prob_[column], 0.0)
        known_model = self.word_log_prob_[np.minimum(words, n_features - 1)]
        return np.where(known[words][:, None], known_model, unknown_model), lengths


__all__ = ["HMMTagger"]
