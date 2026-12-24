"""Summarise by the sentences where the frequent content words are close together."""
from collections import Counter

from ._words import tokenize


def luhn_scores(sentences, stop_words=(), min_count=2, max_gap=4, stemmer=None):
    """A score for each sentence from its clusters of significant words.

    Luhn, "The automatic creation of literature abstracts" (1958). A word is
    significant when the document has it at least ``min_count`` times and it is
    not a stop word. Significant words with at most ``max_gap`` other words between
    them form a cluster, which scores the square of their number over its length in
    words. A sentence has the score of its best cluster, or 0.

    Luhn joined word forms by their first letters; give ``stemmer``, a function of
    a word such as ``porter_stem`` or ``rslp_stem``, to join them. His upper
    frequency limit is the job of ``stop_words``.
    """
    stop_words = {w.lower() for w in stop_words}
    documents = []
    for sentence in sentences:
        words = tokenize(sentence)
        # None keeps the place of a stop word, which counts in the length
        documents.append([None if w in stop_words else stemmer(w) if stemmer else w
                          for w in words])
    counts = Counter(w for d in documents for w in d if w is not None)
    significant = {w for w, c in counts.items() if c >= min_count}

    scores = []
    for document in documents:
        places = [i for i, w in enumerate(document) if w in significant]
        best, first = 0.0, 0
        for k in range(len(places)):
            if k + 1 == len(places) or places[k + 1] - places[k] > max_gap + 1:
                size = k + 1 - first
                best = max(best, size ** 2 / (places[k] - places[first] + 1))
                first = k + 1
        scores.append(best)
    return scores


def luhn_summary(sentences, k=3, stop_words=(), min_count=2, max_gap=4,
                 stemmer=None):
    """The ``k`` best sentences by ``luhn_scores``, in the order of the document.

    Luhn (1958). Use it for a quick extract with no training and no similarity
    between sentences. Of equal scores, the earlier sentence is taken.
    """
    scores = luhn_scores(sentences, stop_words, min_count, max_gap, stemmer)
    best = sorted(range(len(sentences)), key=lambda i: -scores[i])[:k]
    return [sentences[i] for i in sorted(best)]


__all__ = ["luhn_scores", "luhn_summary"]
