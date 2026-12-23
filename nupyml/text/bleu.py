"""Modified n-gram PRECISION with a brevity penalty (Papineni, 2002)."""
from collections import defaultdict, Counter
import numpy as np
from ._words import tokenize


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


# the values that Chen and Cherry chose on their development set
_EPSILON, _K, _ALPHA = 0.1, 5, 5


def _smooth(matches, totals, method, length):
    """Precisions under smoothing ``method``; ``matches`` has one order more."""
    orders = len(totals)
    m = [float(x) for x in matches]
    if method == 1:
        m = [x or _EPSILON for x in m]
    elif method == 2:
        m = [m[0]] + [x + 1 for x in m[1:]]
        totals = totals[:1] + [t + 1 for t in totals[1:]]
    elif method in (3, 4, 7):
        inverse = 1.0
        for i in range(orders):
            if m[i] == 0:                       # then length > 1, so log(length) > 0
                inverse *= 2 if method == 3 else _K / np.log(length)
                m[i] = 1 / inverse
    if method in (5, 7):                        # average the counts of n-1, n, n+1
        previous = m[0] + 1
        for i in range(orders):
            m[i] = previous = (previous + m[i] + m[i + 1]) / 3
    precisions = [x / t for x, t in zip(m, totals)]
    if method == 6:                             # prior: the ratio of the two orders below
        for i in range(2, orders):
            below = precisions[i - 2]
            prior = precisions[i - 1] ** 2 / below if below else 0.0
            precisions[i] = (m[i] + _ALPHA * prior) / (totals[i] + _ALPHA)
    return precisions


def bleu(reference, candidate, max_n=4, smoothing=None):
    """Modified n-gram PRECISION with a brevity penalty (Papineni, 2002).

    BLEU scores a machine translation against a reference by how many of its
    n-grams (for n=1..4) appear in the reference -- but CLIPPED, so repeating a
    correct word does not inflate the score -- combined as a geometric mean. A
    brevity penalty stops a system from gaming precision by emitting only a few
    high-confidence words. Precision-oriented; 1.0 is a perfect match.

    One order with no match makes the geometric mean 0. BLEU is defined over a
    corpus, where this is rare; for one sentence it is common. ``smoothing`` 1 to 7
    selects a method of Chen and Cherry, "A systematic comparison of smoothing
    techniques for sentence-level BLEU", 2014. With no word in common the score
    stays 0. Orders longer than the candidate are left out, with and without
    smoothing.
    """
    ref, cand = tokenize(reference), tokenize(candidate)
    if smoothing not in (None, 1, 2, 3, 4, 5, 6, 7):
        raise ValueError(f"smoothing must be None or 1 to 7, not {smoothing!r}")
    if not cand:
        return 0.0
    max_n = min(max_n, len(cand))                        # short sentences use fewer n
    matches, totals = [], []
    for n in range(1, max_n + 2):
        cand_ng = _ngrams(cand, n)
        ref_ng = _ngrams(ref, n)
        matches.append(sum(min(c, ref_ng.get(g, 0)) for g, c in cand_ng.items()))
        totals.append(max(sum(cand_ng.values()), 1))
    totals.pop()                            # methods 5 and 7 need only its matches
    if smoothing is None:
        precisions = [m / t for m, t in zip(matches, totals)]
    elif not matches[0]:
        return 0.0
    else:
        precisions = _smooth(matches, totals, smoothing, len(cand))
    if min(precisions) == 0:
        geo = 0.0
    else:
        geo = np.exp(np.mean([np.log(p) for p in precisions]))
    bp = 1.0 if len(cand) > len(ref) else np.exp(1 - len(ref) / max(len(cand), 1))
    return float(bp * geo)


__all__ = ["bleu"]
