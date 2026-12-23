"""Character n-gram F-score, which tolerates inflected forms (Popović, 2015)."""
import re
from collections import Counter, defaultdict
import numpy as np


def _ngrams_str(s, n):
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(reference, candidate, max_n=6, beta=2.0):
    """Character n-gram F-score, which tolerates inflected forms (Popović, 2015).

    Word-level BLEU misses near-matches: "colour" vs "color" scores zero overlap.
    chrF works on CHARACTER n-grams instead, so shared stems and inflections still
    match, and it correlates better with human judgement especially for
    morphologically rich languages and for short segments. Precision and recall of
    the character n-grams are each averaged over the lengths 1..``max_n``, and one
    F-score is taken of the two averages (equation 1 of the paper), with recall
    weighted ``beta`` times precision. A length that one of the texts is too short
    for is left out. White space is removed and case is ignored. No tokenisation
    needed. 1.0 is a perfect match.
    """
    ref = re.sub(r"\s+", "", reference.lower())
    cand = re.sub(r"\s+", "", candidate.lower())
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        rg, cg = _ngrams_str(ref, n), _ngrams_str(cand, n)
        overlap = sum((rg & cg).values())
        if not cg or not rg:
            continue
        precisions.append(overlap / sum(cg.values()))
        recalls.append(overlap / sum(rg.values()))
    if not any(precisions):
        return 0.0
    p, r = np.mean(precisions), np.mean(recalls)
    return float((1 + beta ** 2) * p * r / (beta ** 2 * p + r))


__all__ = ["chrf"]
