"""The interface shared by every sequence tagger, and the input conversion.

A sentence is a matrix with one row per token. It takes one of three forms,
and all sentences of one call use the same form:

* an int64 array ``(T, n_slots)`` of hashed feature ids, ``-1`` for an empty
  slot (an id that repeats in a row counts twice);
* a ``scipy.sparse`` array or matrix ``(T, n_features)``;
* a float array ``(T, n_features)``.

Every form becomes one CSR array over all tokens of the call, so emissions are
one sparse product. An integer array is always read as ids: give one-hot or
count rows as floats.
"""
from dataclasses import dataclass

import numpy as np
from scipy import optimize, sparse

from ..base import BaseEstimator, check_is_fitted
from ..utils import check_array
from ..utils._index32 import narrow_indices
from . import _chain


def _id_matrix(ids, n_features):
    """CSR array of a ``(N, n_slots)`` id matrix; ids outside the table drop."""
    keep = (ids >= 0) & (ids < n_features)
    indptr = np.concatenate(([0], np.cumsum(keep.sum(axis=1))))
    return narrow_indices(sparse.csr_array(
        (np.ones(indptr[-1]), ids[keep], indptr), shape=(len(ids), n_features)))


def flatten(X, n_features=None):
    """Turn a list of sentences into ``(csr array, lengths)``.

    ``n_features`` is the table size. When it is None, the id form takes
    ``max id + 1`` and the other forms take their column count.
    """
    if sparse.issparse(X) or any(sparse.issparse(s) for s in X):
        # a 1-D sparse row would otherwise pass as a sentence of n_features tokens
        for sentence in [X] if sparse.issparse(X) else X:
            check_array(sentence, dtype=None, accept_sparse=True,
                        force_all_finite=False)
    if sparse.issparse(X):      # each row is one token; a sparse array gives 1-D rows
        rows = sparse.csr_array(X)
        X = [rows[[i]] for i in range(rows.shape[0])]
    lengths = np.array([sentence.shape[0] for sentence in X])
    first = X[0]
    if sparse.issparse(first):
        # one matrix among the blocks would make vstack work with matrices
        A = sparse.vstack([sparse.csr_array(s) for s in X], format="csr")
    elif np.issubdtype(first.dtype, np.integer):
        ids = np.concatenate(X)
        if n_features is None:
            n_features = int(ids.max()) + 1
        return _id_matrix(ids, n_features), lengths
    else:
        A = sparse.csr_array(np.concatenate(X))
    if n_features is not None and A.shape[1] != n_features:
        raise ValueError(f"expected {n_features} features, got {A.shape[1]}")
    return A, lengths


def pack(*arrays):
    return np.concatenate([a.ravel() for a in arrays])


def unpack(theta, *shapes):
    """Split a parameter vector into arrays of the given shapes (views)."""
    parts, at = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        parts.append(theta[at:at + size].reshape(shape))
        at += size
    return parts


def minimize_lbfgs(objective, theta, max_iter, tol):
    """L-BFGS on ``objective(theta) -> (value, gradient)``."""
    return optimize.minimize(objective, theta, jac=True, method="L-BFGS-B",
                             options={"maxiter": max_iter, "gtol": tol,
                                      "ftol": 0.0})


def compact_rows(A):
    """Keep only the columns that ``A`` uses; returns ``(A_small, columns)``."""
    columns, small = np.unique(A.indices, return_inverse=True)
    return narrow_indices(sparse.csr_array(
        (A.data, small, A.indptr), shape=(A.shape[0], len(columns)))), columns


def token_ranges(offsets, lengths, sentences):
    """Token positions of the given sentences, in the given order."""
    sizes = lengths[sentences]
    shift = np.repeat(offsets[sentences] - np.cumsum(sizes) + sizes, sizes)
    return shift + np.arange(sizes.sum())


@dataclass
class Corpus:
    """A training set as flat arrays over all tokens."""
    A: sparse.csr_array
    lengths: np.ndarray
    offsets: np.ndarray
    labels: np.ndarray
    token_weight: np.ndarray
    sentence_weight: np.ndarray



def refuse_empty_sentences(lengths):
    empty = np.flatnonzero(np.asarray(lengths) == 0)
    if len(empty):
        raise ValueError(f"sentence {empty[0]} has no token; remove empty "
                         "sentences before fit")


def token_weights(sample_weight, n_tokens):
    """One weight for each token: 1 with no ``sample_weight``.

    A weight below 0 and weights that sum to 0 are refused.
    """
    if sample_weight is None:
        return np.ones(n_tokens)
    weight = np.concatenate(sample_weight).astype(float)
    if not (np.isfinite(weight).all() and (weight >= 0).all()):
        raise ValueError("each sample weight must be a finite number that is 0 or more")
    if weight.sum() == 0:
        raise ValueError("the sample weights sum to 0, so there is nothing to fit")
    return weight


class SequenceTagger(BaseEstimator):
    """A tagger over sentences of feature rows; this class has no chain.

    ``predict`` gives the arg-max label of each token. ``ChainTagger`` decodes
    whole sentences instead. Subclasses set ``weights_`` ``(n_features,
    n_labels)``, ``bias_``, ``n_features_`` and ``n_labels_`` in ``fit``.
    """

    def _corpus(self, X, y, sample_weight, per_sentence):
        """Flatten a training set and fix ``n_features_`` and ``n_labels_``.

        With ``per_sentence`` every token of a sentence gets the mean weight of
        the sentence.
        """
        A, lengths = flatten(X, self.n_features)
        refuse_empty_sentences(lengths)
        labels = np.concatenate(y).astype(np.intp)
        offsets = np.cumsum(lengths) - lengths
        token_weight = token_weights(sample_weight, len(labels))
        if per_sentence:
            sentence_weight = np.add.reduceat(token_weight, offsets) / lengths
            token_weight = np.repeat(sentence_weight, lengths)
        else:
            sentence_weight = np.add.reduceat(token_weight, offsets)
        self.n_features_ = A.shape[1]
        self.n_labels_ = self.n_labels or int(labels.max()) + 1
        return Corpus(A, lengths, offsets, labels, token_weight, sentence_weight)

    def _emit(self, X):
        """Emission scores of all tokens ``(N, K)`` and the sentence lengths."""
        check_is_fitted(self, "n_labels_")
        A, lengths = flatten(X, self.n_features_)
        return A @ self.weights_ + self.bias_, lengths

    def emissions(self, X):
        """Raw label scores of each token, before any transition."""
        scores, lengths = self._emit(X)
        return np.split(scores, np.cumsum(lengths)[:-1])

    def predict(self, X):
        """Best label of each token: a list of int arrays, one per sentence."""
        scores, lengths = self._emit(X)
        return self._decode(scores, lengths)

    def predict_scores(self, X):
        """Log probabilities ``(T, n_labels)`` of each sentence's tokens."""
        scores, lengths = self._emit(X)
        return np.split(self._log_scores(scores, lengths),
                        np.cumsum(lengths)[:-1])

    def score(self, X, y):
        """Token accuracy."""
        predicted = np.concatenate(self.predict(X))
        return float(np.mean(predicted == np.concatenate(y)))

    def _decode(self, scores, lengths):
        return np.split(scores.argmax(axis=1), np.cumsum(lengths)[:-1])

    def _log_scores(self, scores, lengths):
        return scores - _chain.logsumexp(scores, axis=1)[:, None]


class ChainTagger(SequenceTagger):
    """A tagger with ``transitions_`` (row = previous label), ``start_``, ``end_``."""

    local = False

    def _decode(self, scores, lengths):
        return _chain.viterbi(scores, lengths, self.transitions_, self.start_,
                              self.end_, self.local)

    def _log_scores(self, scores, lengths):
        return _chain.forward_backward(scores, lengths, self.transitions_,
                                       self.start_, self.end_,
                                       local=self.local)[1]
