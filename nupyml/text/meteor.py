"""Score with a RECALL bias and a fragmentation penalty (Banerjee & Lavie, 2005)."""
import re
from collections import Counter, defaultdict


def _tokenize(text):
    return _WORD.findall(text.lower())


_WORD = re.compile(r"[A-Za-z']+")


def _fewest_chunks(ref, cand, beam=40):
    """Number of chunks of the best alignment that matches as many words as possible.

    A chunk is a run of matches that are neighbours in both texts. Only a repeated
    word leaves a choice, so read the candidate from left to right and keep the best
    partial alignments: ``{(used, last): chunks}``, where bit ``j`` of ``used`` says
    that ``ref[j]`` is taken, and ``last`` is the match of the previous word. The
    result is exact while there are at most ``beam`` of them.
    """
    places = defaultdict(list)
    for j, word in enumerate(ref):
        places[word].append(j)
    to_come = Counter(cand)
    partial = {(0, None): 0}
    for word in cand:
        to_come[word] -= 1
        extended = {}
        for (used, last), chunks in partial.items():
            free = [j for j in places.get(word, ()) if not used >> j & 1]
            options = [((used | 1 << j, j), chunks + (last is None or j != last + 1))
                       for j in free]
            if len(free) <= to_come[word]:          # later copies can fill each place
                options.append(((used, None), chunks))
            for state, n in options:
                extended[state] = min(n, extended.get(state, n))
        partial = dict(sorted(extended.items(), key=lambda kv: kv[1])[:beam])
    return min(partial.values())


def meteor(reference, candidate, alpha=0.9, gamma=0.5, beta=3.0):
    """Score with a RECALL bias and a fragmentation penalty (Banerjee & Lavie, 2005).

    BLEU is precision-oriented and brittle on single sentences. METEOR aligns unigrams
    between candidate and reference, computes an F-mean that WEIGHTS RECALL heavily
    (``alpha``), then applies a FRAGMENTATION penalty
    ``gamma * (chunks / matches) ** beta``: the fewer contiguous CHUNKS the matched
    words form, the better, so word order is rewarded without demanding exact n-gram
    matches. It correlates with human judgement markedly better than BLEU at the
    sentence level. Exact-match version here (no stem/synonym tables).

    When a repeated word allows several alignments, the one with the fewest chunks
    counts, as in Meteor 1.3 (Denkowski & Lavie, 2011). The 2005 paper took the one
    with the fewest crossings. The search is exact for short text; for a long text
    with many repeated words it can count too many chunks.
    """
    ref, cand = _tokenize(reference), _tokenize(candidate)
    if not cand or not ref:
        return 0.0
    matched = (Counter(ref) & Counter(cand)).total()
    if matched == 0:
        return 0.0
    P = matched / len(cand); R = matched / len(ref)
    fmean = P * R / (alpha * P + (1 - alpha) * R)
    penalty = gamma * (_fewest_chunks(ref, cand) / matched) ** beta
    return float(fmean * (1 - penalty))


__all__ = ["meteor"]
