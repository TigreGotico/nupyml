"""METEOR against its formula, a search over every alignment, and NLTK."""
import itertools
import random

import pytest

from nupyml.text import meteor


def score(matches, chunks, n_ref, n_cand):
    """Banerjee and Lavie (2005): Fmean = 10PR / (R + 9P), penalty = 0.5 (ch / m)^3."""
    p, r = matches / n_cand, matches / n_ref
    return 10 * p * r / (r + 9 * p) * (1 - 0.5 * (chunks / matches) ** 3)


@pytest.mark.parametrize("reference, candidate, matches, chunks", [
    ("a b c d", "a b c d", 4, 1),
    ("a b c d", "d c b a", 4, 4),
    # the example of section 2.2 of the paper
    ("the president then spoke to the audience", "the president spoke to the audience", 6, 2),
    ("the cat sat on the mat", "cat the mat sat", 4, 3),
    ("the cat sat on the mat", "on the mat sat the cat", 6, 3),   # "the" has two places
    ("a b", "b x a", 2, 2),                                       # a gap ends a chunk
    ("a b c", "a x b c", 3, 2),
    ("a b", "a a b", 2, 1),                                       # the second "a" matches
])
def test_score_of_a_known_alignment(reference, candidate, matches, chunks):
    expected = score(matches, chunks, len(reference.split()), len(candidate.split()))
    assert meteor(reference, candidate) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("reference, candidate, expected", [
    # nltk 3.10.4, single_meteor_score with no stems and no synonyms
    ("a b c d", "d c b a", 0.5),
    ("a b c d", "a b c d", 0.9921875),
    ("the president then spoke to the audience", "the president spoke to the audience",
     0.8534621578099838),
    ("the cat sat on the mat", "cat the mat sat", 0.5441810344827586),
    ("a b", "b x a", 0.4761904761904762),
])
def test_score_equals_nltk(reference, candidate, expected):
    assert meteor(reference, candidate) == pytest.approx(expected, abs=1e-12)


def best_alignment(ref, cand):
    """(matches, chunks) of the best of ALL alignments: most matches, then fewest chunks."""
    best = (0, 0)
    choices = [[None] + [j for j, r in enumerate(ref) if r == c] for c in cand]
    for places in itertools.product(*choices):
        used = [j for j in places if j is not None]
        if len(used) != len(set(used)):
            continue
        chunks = sum(j is not None and (i == 0 or places[i - 1] is None
                                        or places[i - 1] + 1 != j)
                     for i, j in enumerate(places))
        best = max(best, (len(used), -chunks))
    return best[0], -best[1]


def test_score_equals_a_search_over_every_alignment():
    rng = random.Random(0)
    for _ in range(150):
        ref = rng.choices("abc", k=rng.randint(1, 6))
        cand = rng.choices("abcx", k=rng.randint(1, 6))
        matches, chunks = best_alignment(ref, cand)
        expected = score(matches, chunks, len(ref), len(cand)) if matches else 0
        assert meteor(" ".join(ref), " ".join(cand)) == pytest.approx(expected, abs=1e-12), \
            (ref, cand)


def test_identical_text_with_many_repeated_words_is_one_chunk():
    text = " ".join(random.Random(1).choices("the a of cat dog mat".split(), k=120))
    assert meteor(text, text) == pytest.approx(1 - 0.5 / 120 ** 3, abs=1e-12)
