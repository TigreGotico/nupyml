"""The n-gram smoothing that counts CONTEXTS, not occurrences (Kneser & Ney)."""
import re
from collections import defaultdict, Counter
from functools import cached_property
import numpy as np
from ..base import BaseEstimator


def _tokenize(text):
    return _WORD.findall(text.lower())


_WORD = re.compile(r"[A-Za-z']+")


def kneser_ney_tables(counts, n):
    """The counts of each order of an ``n``-gram model, from the highest order down.

    ``counts`` maps each context of ``n - 1`` words to a Counter of the next word. A
    lower order counts CONTEXTS: how many different words come before the shorter
    n-gram. Each table is a pair: the counts, and their total for each context.
    """
    orders = [counts]
    for _ in range(n - 1):
        shorter = defaultdict(Counter)
        for context, followers in orders[-1].items():
            shorter[context[1:]].update(followers.keys())    # one for each new first word
        orders.append(dict(shorter))
    return [(order, {c: sum(f.values()) for c, f in order.items()}) for order in orders]


def kneser_ney_prob(word, context, tables, discount, base):
    """Interpolated Kneser-Ney (Chen & Goodman, 1999), from the lowest order up::

        P(w | h) = (max(c(h w) - D, 0) + D * N(h) * P(w | shorter h)) / c(h)

    ``N(h)`` is how many different words follow ``h``. ``base`` is the probability
    below the lowest order, for a word that no known word comes before.
    """
    p = base
    for order, (counts, totals) in enumerate(reversed(tables)):
        h = context[len(context) - order:]
        if h not in totals:                                  # nor is a longer context
            break
        followers = counts[h]
        if order == 0 and len(tables) > 1:                   # continuation probability
            p = followers[word] / totals[h] or base
        else:
            p = (max(followers[word] - discount, 0) + discount * len(followers) * p) / totals[h]
    return p


class KneserNeyLM(BaseEstimator):
    """The n-gram smoothing that counts CONTEXTS, not occurrences (Kneser & Ney).

    Add-one smoothing wastes probability uniformly; Kneser-Ney asks a sharper
    question. The unigram fallback is not "how often is 'Francisco'?" (often -- it
    always follows 'San') but "how many DIFFERENT words does it follow?" (almost
    none). That CONTINUATION probability is what should back off a rare bigram, and
    it is why Kneser-Ney is the strongest n-gram smoothing. Absolute discounting
    subtracts a fixed ``discount`` from each seen count and redistributes the freed
    mass by continuation probability. Interpolated bigram model here, with no marks
    for the start and the end of a sentence; ``topic.NGramLanguageModel`` has them,
    and takes any order.
    """

    def __init__(self, discount=0.75):
        self.discount = discount

    def fit(self, sentences):
        self.bigrams_ = defaultdict(Counter)
        self.unigrams_ = Counter()
        for sent in sentences:
            toks = sent if isinstance(sent, list) else _tokenize(sent)
            for w1, w2 in zip(toks, toks[1:]):
                self.bigrams_[w1][w2] += 1
            self.unigrams_.update(toks)
        self.vocab_ = set(self.unigrams_)
        self.__dict__.pop("_tables", None)                   # computed again on demand
        return self

    @cached_property
    def _tables(self):
        return kneser_ney_tables({(w1,): f for w1, f in self.bigrams_.items()}, 2)

    def prob(self, w1, w2):
        return kneser_ney_prob(w2, (w1,), self._tables, self.discount, base=1e-10)

    def perplexity(self, sentences):
        logp, n = 0.0, 0
        for sent in sentences:
            toks = sent if isinstance(sent, list) else _tokenize(sent)
            for w1, w2 in zip(toks, toks[1:]):
                logp += np.log(max(self.prob(w1, w2), 1e-12)); n += 1
        return float(np.exp(-logp / max(n, 1)))


__all__ = ["KneserNeyLM"]
