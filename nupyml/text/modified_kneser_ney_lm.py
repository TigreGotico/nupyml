"""Modified Kneser-Ney smoothing: three discounts at each order (Chen & Goodman)."""
from collections import Counter

import numpy as np

from ..base import BaseEstimator

_START, _END, _UNKNOWN = "<s>", "</s>", "<unk>"


def _words(sequence, forbidden=(_START, _END)):
    """``sequence`` as a list, checked to hold words and none of the ``forbidden``."""
    if isinstance(sequence, str) or not np.iterable(sequence):
        raise ValueError(f"expected a sequence of words, got {sequence!r}")
    words = list(sequence)
    for word in words:
        if not isinstance(word, str):
            raise ValueError(f"a word must be a str, got {word!r}")
        if word in forbidden:
            raise ValueError(f"{word!r} is a reserved mark and cannot be a word here")
    return words


def _adjusted_counts(sentences, n):
    """The adjusted counts of the n-grams of each order, the order 1 first.

    An n-gram of order ``n``, or one that starts with the start mark, keeps the
    number of times it occurs. Each other n-gram has the number of different
    words that come before it.
    """
    counts = [Counter() for _ in range(n)]
    for words in sentences:
        sentence = (_START, *words, _END)
        for end in range(1, len(sentence)):          # the start mark is never predicted
            gram = sentence[max(0, end - n + 1):end + 1]
            counts[len(gram) - 1][gram] += 1
    for order in range(n - 1, 0, -1):
        counts[order - 1].update(gram[1:] for gram in counts[order])
    return counts


class ModifiedKneserNeyLM(BaseEstimator):
    """An n-gram language model with modified Kneser-Ney smoothing.

    Source: Chen & Goodman (1998), "An Empirical Study of Smoothing Techniques
    for Language Modeling", Harvard TR-10-98, section 3. It changes the smoothing
    of Kneser & Ney (1995), "Improved backing-off for m-gram language modeling".

    The model gives the probability of a word after the words before it. Use it
    to choose between candidate texts of a speech recogniser or a spelling
    corrector, or to find the language of a text. It keeps each n-gram in memory.

    At each order, a count of 1, of 2 and of 3 or more loses its own discount,
    computed from the number of n-grams with a count of 1 to 4. The mass that
    this frees goes to the next lower order, down to a uniform distribution over
    the vocabulary. The vocabulary is the training words, the end mark ``</s>``
    and ``<unk>``, which stands for each other word.

    The marks of a sentence follow Heafield et al. (2013), "Scalable modified
    Kneser-Ney language model estimation", and its program KenLM: one start
    mark ``<s>`` for each sentence, and the plain count for an n-gram that
    starts with it. There is no pruning.

    Differences: the report puts ``n - 1`` start marks before each sentence
    (its equation 3), and this class puts one. The report ends the recursion
    with a uniform distribution over a vocabulary that is set before the
    training, and this class uses the training words, ``</s>`` and ``<unk>``.
    The discounts of the report have no value when no n-gram of an order has a
    count of 1, 2 or 3, or when one is negative, which occurs in small texts.
    Such an order gets ``fallback_discounts``, as KenLM does with its option
    ``--discount_fallback``.

    KenLM computes its discounts with the plain count, not the adjusted count,
    of the last n-gram of each lower order in its sort order. This class uses
    the adjusted count of each n-gram, as the report does, so in a small text
    its discounts can differ from the discounts of KenLM.

    Parameters
    ----------
    n : int
        The order: a word depends on the ``n - 1`` words before it.
    fallback_discounts : tuple of 3 floats or None
        The discounts for a count of 1, 2 and 3 or more, with
        ``0 < D_k <= k``. ``None`` makes such a text an error.

    Attributes
    ----------
    vocab_ : set of str
    discounts_ : ndarray of shape (n, 4)
        Row ``k`` is for order ``k + 1``. Column ``c`` is the discount of an
        adjusted count of ``c``; the column 3 is also for larger counts.
    fallback_orders_ : list of int
        The orders that got ``fallback_discounts``.
    contexts_ : list of dict
        For each order, each context with the adjusted counts of the words that
        follow it, their total, and the weight of the next lower order.
    """

    _estimator_tags = {"input": "tokens"}

    def __init__(self, n=3, fallback_discounts=(0.5, 1.0, 1.5)):
        self.n = n
        self.fallback_discounts = fallback_discounts

    def fit(self, sequences):
        """Count the n-grams of ``sequences``, each a list of words."""
        if not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError(f"n must be an integer of at least 1, not {self.n!r}")
        fallback = self.fallback_discounts
        if fallback is not None and not (
                np.shape(fallback) == (3,)
                and all(0 < d <= k for k, d in enumerate(fallback, start=1))):
            raise ValueError("fallback_discounts must be None or (D1, D2, D3) with "
                             f"0 < Dk <= k, not {fallback!r}")
        sentences = [_words(s, (_START, _END, _UNKNOWN)) for s in sequences]
        if not sentences:
            raise ValueError("fit needs at least one sentence")

        self.vocab_ = {_END, _UNKNOWN}.union(*sentences)
        self.discounts_ = np.zeros((self.n, 4))
        self.fallback_orders_ = []
        self.contexts_ = []
        for order, counts in enumerate(_adjusted_counts(sentences, self.n)):
            self.discounts_[order, 1:] = self._discounts(counts, order + 1)
            self.contexts_.append(self._by_context(counts, self.discounts_[order]))
        return self

    def _discounts(self, counts, order):
        of_counts = Counter(counts.values())
        n = np.array([of_counts[c] for c in (1, 2, 3, 4)], dtype=float)
        if n[:3].all():
            y = n[0] / (n[0] + 2 * n[1])
            discounts = np.arange(1, 4) - np.arange(2, 5) * y * n[1:] / n[:3]
            if (discounts >= 0).all():
                return discounts
        if self.fallback_discounts is None:
            raise ValueError(
                f"the counts of order {order} give no discounts (n-grams with a count "
                f"of 1, 2, 3, 4: {n.astype(int).tolist()}); use more text, a lower n "
                "or fallback_discounts")
        self.fallback_orders_.append(order)
        return self.fallback_discounts

    @staticmethod
    def _by_context(counts, discounts):
        followers = {}
        for gram, count in counts.items():
            followers.setdefault(gram[:-1], {})[gram[-1]] = count
        table = {}
        for context, words in followers.items():
            total = sum(words.values())
            freed = sum(float(discounts[min(c, 3)]) for c in words.values())
            table[context] = (words, total, freed / total)
        return table

    def prob(self, word, context=()):
        """``P(word | context)``. ``context`` holds the words before ``word``.

        Start it with ``"<s>"`` at the start of a sentence. ``"</s>"`` asks for
        the end of the sentence. A word that is not in ``vocab_`` gets the
        probability of ``<unk>``, and the start mark gets zero.
        """
        if isinstance(context, str):
            raise ValueError(f"context must be a sequence of words, not {context!r}")
        if word == _START:
            return 0.0
        context = tuple(context)
        p = 1 / len(self.vocab_)
        for length in range(min(len(context), len(self.contexts_) - 1) + 1):
            entry = self.contexts_[length].get(context[len(context) - length:])
            if entry is None:                        # then no longer context is known
                break
            words, total, weight = entry
            count = words.get(word, 0)
            p = (count - self.discounts_[length, min(count, 3)]) / total + weight * p
        return float(p)

    def log_prob(self, sequence):
        """The natural logarithm of the probability of one sentence and its end."""
        sentence = [_START, *_words(sequence), _END]
        order = len(self.contexts_)
        return float(sum(np.log(self.prob(sentence[i], sentence[max(0, i - order + 1):i]))
                         for i in range(1, len(sentence))))

    def perplexity(self, sequences):
        """The perplexity for each word and end mark of ``sequences``."""
        sentences = [_words(s) for s in sequences]
        if not sentences:
            raise ValueError("perplexity needs at least one sentence")
        total = sum(self.log_prob(s) for s in sentences)
        return float(np.exp(-total / sum(len(s) + 1 for s in sentences)))


__all__ = ["ModifiedKneserNeyLM"]
