"""YAKE: unsupervised keyphrase extraction from statistical word features."""
import re
from collections import Counter, defaultdict

import numpy as np

from ..sequence.distance import levenshtein
from ._words import LETTERS, normalize
from .rake_keywords import _STOPWORDS

_PART = rf"(?:{LETTERS}|\d+(?:[.,]\d+)*)"
_TOKEN = re.compile(rf"{_PART}(?:(?:-|'*){_PART})*")      # marks only between letters
_MARKS = {0x2019: "'", 0x2010: "-", 0x2011: "-"}         # typographic apostrophe and hyphens
_SENTENCE_END = re.compile(r"[.!?؟।]+(?=\s|$)|[。！？]+|\n\s*\n")


def _clean(text):
    return normalize(text).translate(_MARKS)


def _blocks(text):
    """``(sentence number, starts the sentence, words)`` for each run without punctuation."""
    number = 0
    for sentence in _SENTENCE_END.split(_clean(text)):
        block, end, first = [], 0, True
        for token in _TOKEN.finditer(sentence):
            if block and sentence[end:token.start()].strip():
                yield number, first, block
                block, first = [], False
            block.append(token.group())
            end = token.end()
        if block:
            yield number, first, block
            number += 1


def _word_scores(tf, stop, capitals, names, sentences, follows):
    """The score of each word that is not a stopword. Low is good."""
    counts = [n for word, n in tf.items() if word not in stop]
    if not counts:
        return {}
    usual, most = np.mean(counts) + np.std(counts), max(tf.values())
    n_sentences = 1 + max(map(max, sentences.values()))
    before, after = defaultdict(list), defaultdict(list)
    for (left, right), n in follows.items():
        after[left].append(n)
        before[right].append(n)
    scores = {}
    for word, n in tf.items():
        if word in stop:
            continue
        casing = max(capitals[word], names[word]) / (1 + np.log(n))
        position = np.log(np.log(3 + np.median(list(sentences[word]))))
        frequency = n / usual
        spread = len(sentences[word]) / n_sentences
        # different neighbours / all neighbours: near 1 for a word that joins anything
        variety = sum(len(side[word]) / sum(side[word]) for side in (before, after) if side[word])
        relatedness = 1 + variety * n / most
        scores[word] = position * relatedness / (casing + (frequency + spread) / relatedness)
    return scores


def yake_keywords(text, top_k=10, ngram=3, window=1, stopwords=None, dedup=0.9, min_length=3):
    """Rank keyphrases from STATISTICAL features, unsupervised (Campos et al., 2020).

    RAKE and TextRank need co-occurrence graphs or phrase heuristics. YAKE scores each
    word from five cheap statistics of the text itself, and needs no corpus::

        score = position * relatedness / (casing + (frequency + spread) / relatedness)

    A LOW score is good. ``position`` is low for a word of the first sentences.
    ``relatedness`` is high for a word with many different neighbours (within
    ``window`` words), as stopwords have. ``casing`` counts acronyms, and capitals
    inside a sentence. ``spread`` is the share of the sentences that have the word.

    A candidate is a run of up to ``ngram`` words with no punctuation or number between
    them. It does not start or end with a stopword. Its score is
    ``prod(scores) / (count * (1 + sum(scores)))``, so a phrase that occurs often wins. A
    candidate whose Levenshtein similarity to a better one is above ``dedup`` is dropped.

    A stopword inside a phrase makes its score worse, unless the text always has it with
    those two neighbours. This differs in three ways from the package ``yake`` of the
    authors. The formula gives a negative score to a phrase with two such loose
    stopwords: the package puts it first, and here it is dropped. With a ``window``
    above 1, a stopword never counts as more than always present. The package joins a
    word that ends in "s" with its singular, and this function does not.

    ``stopwords`` is a short English list by default: give one for each other language.
    A word with fewer than ``min_length`` characters is one too. Use 1 for a language
    with short words, such as Chinese. Returns ``[(phrase, score), ...]``, best first.
    """
    blocks = list(_blocks(text))
    tf, capitals, names, follows = Counter(), Counter(), Counter(), Counter()
    sentences = defaultdict(set)
    for number, first, block in blocks:
        words = [word.lower() for word in block]
        plain = [not re.search(r"\d", word) for word in words]
        for i, (written, word) in enumerate(zip(block, words)):
            tf[word] += 1
            sentences[word].add(number)
            if written.isupper():
                capitals[word] += 1
            elif written[0].isupper() and written[1:].islower() and not (first and i == 0):
                names[word] += 1
            for j in range(max(0, i - window), i):
                if plain[i] and plain[j]:
                    follows[words[j], word] += 1
    stop = {word for word in tf if len(re.sub("['-]", "", word)) < min_length}
    stop |= tf.keys() & set(_STOPWORDS if stopwords is None else map(_clean, stopwords))
    scores = _word_scores(tf, stop, capitals, names, sentences, follows)

    phrases = Counter()
    for _, _, block in blocks:
        words = [word.lower() for word in block]
        for i, word in enumerate(words):
            for j in range(i, min(i + ngram, len(words))):
                if re.search(r"\d", words[j]):
                    break
                if word not in stop and words[j] not in stop:
                    phrases[tuple(words[i:j + 1])] += 1

    ranked = []
    for phrase, n in phrases.items():
        product, total = 1.0, 0.0
        for i, word in enumerate(phrase):
            if word in stop:                    # a fixed expression costs nothing extra
                left, right = phrase[i - 1], phrase[i + 1]
                fixed = min(1, follows[left, word] / tf[left] * follows[word, right] / tf[right])
                product *= 2 - fixed
                total -= 1 - fixed
            else:
                product *= scores[word]
                total += scores[word]
        if total > -1:                          # two loose stopwords make a phrase worthless
            ranked.append((" ".join(phrase), float(product / (n * (1 + total)))))

    kept = []
    for phrase, score in sorted(ranked, key=lambda item: item[1]):
        if len(kept) == top_k:
            break
        if not any(_similar(phrase, other, dedup) for other, _ in kept):
            kept.append((phrase, score))
    return kept


def _similar(a, b, limit):
    """Whether ``1 - distance / length`` is above ``limit``."""
    longest = max(len(a), len(b))
    return (1 - abs(len(a) - len(b)) / longest > limit
            and 1 - levenshtein(a, b) / longest > limit)


__all__ = ["yake_keywords"]
