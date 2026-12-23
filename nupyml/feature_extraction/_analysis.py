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

import numpy as np
import scipy.sparse as sp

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
    if stop_words and isinstance(stop_words, str):     # "in" on a string finds parts of words
        raise ValueError(f"stop_words must be a list or a set of words, not the string {stop_words!r}: "
                         "nupyml has no built-in list. Give the words, or set stop_words=None, also "
                         "on a model that is already fitted (docs/13-save-load.md)")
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


def scale_rows(X, norm):
    """Divide each row of a CSR array by its ``"l1"`` or ``"l2"`` norm; None changes nothing."""
    if norm is None:
        return X
    if norm not in ("l1", "l2"):
        raise ValueError(f"norm must be 'l1', 'l2' or None, got {norm!r}")
    n = X.shape[0]
    size = X.data * X.data if norm == "l2" else np.abs(X.data)
    used = np.diff(X.indptr) > 0        # an empty row keeps the norm 1
    norms = np.ones(n)
    norms[used] = np.add.reduceat(size, X.indptr[:-1][used])
    if norm == "l2":
        norms = np.sqrt(norms)
    norms[norms == 0.0] = 1.0           # hashed terms of opposite sign can cancel out
    # a CSR diagonal: sp.diags_array costs more than all of the above for one sentence
    return sp.csr_array((1.0 / norms, np.arange(n, dtype=X.indices.dtype),
                         np.arange(n + 1, dtype=X.indptr.dtype)), shape=(n, n)) @ X


def check_documents(raw_documents):
    """Refuse one string: its characters would count as documents."""
    if isinstance(raw_documents, str):
        raise ValueError(f"Expected a list of documents, got the string {raw_documents!r}")
    return raw_documents
