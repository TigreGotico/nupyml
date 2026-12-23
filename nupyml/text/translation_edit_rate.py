"""Translation edit rate: word edits, with moves of word blocks, per word."""
from itertools import islice

import numpy as np


def _distances(candidates, reference):
    """Word edit distance of each row of ``candidates`` to ``reference``."""
    offset = np.arange(len(reference) + 1)
    row = np.tile(offset, (len(candidates), 1))
    for i in range(candidates.shape[1]):
        step = row + 1
        step[:, 1:] = np.minimum(
            step[:, 1:], row[:, :-1] + (candidates[:, i:i + 1] != reference))
        row = np.minimum.accumulate(step - offset, axis=1) + offset
    return row[:, -1]


def _moves(current, phrases, longest):
    """All ways to move a block that occurs in the reference."""
    for length in range(min(longest, len(current)), 0, -1):
        for start in range(len(current) - length + 1):
            block = current[start:start + length]
            if tuple(block) in phrases:
                rest = current[:start] + current[start + length:]
                for j in range(len(rest) + 1):
                    if j != start:
                        yield rest[:j] + block + rest[j:]


def translation_edit_rate(reference, hypothesis, max_shift_words=10,
                          max_words=100):
    """Translation edit rate (TER): lower is better, 0 is an exact match.

    Snover, Dorr, Schwartz, Micciulla and Makhoul, 2006, "A study of translation
    edit rate with targeted human annotation". The cost counts insertions,
    deletions, substitutions and shifts of a block of words, one each, divided
    by the reference length (it can be above 1).

    Shifts are chosen greedily, as in the paper: take the shift that lowers the
    edit distance most, until none does. A block of at most
    ``max_shift_words`` words may move anywhere if it occurs in the reference.
    The paper also limits shifts (the words must match the reference where they
    land, and both places must hold an error); those limits are not applied, so
    a score can differ from ``tercom`` and ``sacrebleu``. One reference only.

    Arguments are strings, split at spaces, or lists of words. Words are
    compared as given: lower-case and tokenise first if you want that. An empty
    reference gives 0 for an empty hypothesis and 1 otherwise.

    The time grows about with the fifth power of the length (every block at
    every place, for every shift): for random words in a shuffled order, on one
    core, 0.3 s at 40 words, 10 s at 80 and 40 s at 100. So a text of more than
    ``max_words`` words raises. Score sentences, not documents, or raise the
    limit.
    """
    ref, hyp = (s.split() if isinstance(s, str) else list(s)
                for s in (reference, hypothesis))
    if max(len(ref), len(hyp)) > max_words:
        raise ValueError(f"more than max_words={max_words} words; "
                         "score sentence by sentence or raise the limit")
    if not ref:
        return float(bool(hyp))
    ids = {word: i for i, word in enumerate(dict.fromkeys(ref + hyp))}
    target = np.array([ids[w] for w in ref])
    current = [ids[w] for w in hyp]
    phrases = {tuple(target[i:i + n].tolist())
               for n in range(1, max_shift_words + 1)
               for i in range(len(ref) - n + 1)}
    distance = int(_distances(np.array([current], dtype=int), target)[0])
    shifts = 0
    while distance:
        best, lowest = None, distance
        moves = _moves(current, phrases, max_shift_words)
        # in blocks, so that the memory does not grow with the number of moves
        while block := list(islice(moves, 4096)):
            costs = _distances(np.array(block), target)
            i = int(np.argmin(costs))
            if costs[i] < lowest:
                best, lowest = block[i], int(costs[i])
        if best is None:
            break
        current, distance, shifts = best, lowest, shifts + 1
    return (shifts + distance) / len(ref)
