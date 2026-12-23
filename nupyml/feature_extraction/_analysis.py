"""From a document to its terms: words, character n-grams or the output of a callable.

``analyzer`` has the meaning that scikit-learn gives it:

* ``"word"`` -- the matches of ``token_pattern``. An n-gram is n words in a row,
  joined with a space.
* ``"char"`` -- each run of n characters, spaces included. Two or more spaces in
  a row count as one.
* ``"char_wb"`` -- runs of n characters inside one word that has a space added at
  each end. A word that is shorter than n gives itself once, with its spaces.
  Prefixes and suffixes get terms of their own (``" un"``, ``"ed "``), and no
  term joins two words.
* a callable -- takes the document and returns its terms. ``lowercase``,
  ``ngram_range``, ``token_pattern`` and ``stop_words`` do nothing then.

Character n-grams survive a spelling error and share stems between the forms of
a word, which helps with short texts and with inflected languages.
"""
import re

_SPACES = re.compile(r"\s\s+")


def _windows(sequence, n):
    return [sequence[i:i + n] for i in range(len(sequence) - n + 1)]


def _word_ngrams(words, lo, hi):
    terms = list(words) if lo == 1 else []
    for n in range(max(lo, 2), hi + 1):
        terms += map(" ".join, _windows(words, n))
    return terms


def _char_ngrams(text, lo, hi):
    text = _SPACES.sub(" ", text)
    return [term for n in range(lo, hi + 1) for term in _windows(text, n)]


def _char_wb_ngrams(text, lo, hi):
    terms = []
    for word in text.split():
        word = f" {word} "
        for n in range(lo, hi + 1):
            if len(word) <= n:
                terms.append(word)      # once, also when hi is larger
                break
            terms += _windows(word, n)
    return terms


def build_analyzer(analyzer, ngram_range, lowercase, token_pattern, stop_words=None):
    """The function that turns one document into the list of its terms."""
    if callable(analyzer):
        return analyzer
    lo, hi = ngram_range
    if not 1 <= lo <= hi:
        raise ValueError(f"ngram_range must be (low, high) with 1 <= low <= high, "
                         f"got {ngram_range!r}")
    if analyzer == "word":
        pattern = re.compile(token_pattern)
        if pattern.groups > 1:
            raise ValueError(f"token_pattern {token_pattern!r} has more than one group")

        def split(text):
            words = pattern.findall(text)
            if stop_words:
                words = [w for w in words if w not in stop_words]
            return _word_ngrams(words, lo, hi)
    elif analyzer == "char":
        def split(text):
            return _char_ngrams(text, lo, hi)
    elif analyzer == "char_wb":
        def split(text):
            return _char_wb_ngrams(text, lo, hi)
    else:
        raise ValueError(f"analyzer must be 'word', 'char', 'char_wb' or a callable, "
                         f"got {analyzer!r}")
    return (lambda doc: split(doc.lower())) if lowercase else split
