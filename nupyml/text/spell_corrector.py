"""Fix typos with a noisy-channel edit model (Kernighan, Church & Gale, 1990)."""
import math
from collections import Counter, defaultdict
from functools import cached_property

from ..base import BaseEstimator
from ._words import normalize, tokenize

_START = "^"                                 # the letter before the first one


class SpellCorrector(BaseEstimator):
    """Fix typos with a noisy-channel edit model (Kernighan, Church & Gale, 1990).

    A misspelling is a correct word corrupted by a few edits. To fix it, generate
    every word within one or two EDITS (insert, delete, replace, transpose) of the
    input, keep those that are REAL words (in a frequency dictionary), and return the
    most probable one: the word with the highest ``P(word) * P(typo | word)``.

    ``P(word)`` is its frequency in the corpus. ``P(typo | word)`` is the channel:

    * ``fit(corpus)`` takes all errors as equally likely, so the most frequent word
      wins. This is the short spell-checker of Norvig (2007).
    * ``fit(corpus, pairs)`` learns the errors from ``(typo, word)`` pairs, as in the
      paper. ``errors_`` counts each error with its context: a letter that is left out
      or added after another one, a letter in place of another one, or two letters that
      are swapped. The probability is that count over the number of times that the
      context occurs in the corpus. A context with little data is drawn to the mean.

    A word with one error comes before each word with two, and a word of the dictionary
    is never changed. Equally good words are taken in alphabetical order.

    The alphabet is that of the training text. An edit adds a letter only where the
    dictionary has a word that starts with the text before it and that letter. This
    loses no correction, and keeps the search small for an alphabet of any size.
    """

    _estimator_tags = {"input": "text"}
    errors_ = None                           # all errors are equally likely

    def fit(self, corpus, pairs=None):
        """Count the words of ``corpus``, and the errors of the ``(typo, word)`` ``pairs``.

        A pair teaches with its one or two errors. A pair with more has no effect. Each
        call starts anew.
        """
        self.freq_ = Counter()
        for line in corpus:
            self.freq_.update(tokenize(line))
        for name in ("_next_letters", "_exposure"):           # computed again on demand
            self.__dict__.pop(name, None)
        self.errors_ = None if pairs is None else Counter()
        if pairs is not None:
            for typo, word in pairs:
                typo, word = normalize(typo.lower()), normalize(word.lower())
                ways = [] if typo == word else (list(_ways(word, typo, 1))
                                                or list(_ways(word, typo, 2)))
                for way in ways:
                    for error in way:
                        self.errors_[error] += 1 / len(ways)
        return self

    @cached_property
    def _next_letters(self):
        """For each prefix of a known word, the letters that can follow it."""
        following = defaultdict(set)
        for word in self.freq_:
            for i, letter in enumerate(word):
                if letter != "'":                             # never add an apostrophe
                    following[word[:i]].add(letter)
        return dict(following)

    @cached_property
    def _exposure(self):
        """How often the corpus has each letter, and each pair of letters."""
        seen = Counter()
        for word, n in self.freq_.items():
            letters = _START + word
            for i, letter in enumerate(letters):
                seen[letter] += n
                if i:
                    seen[letters[i - 1:i + 1]] += n
        return seen

    def _rates(self):
        """A function that gives the probability of an error where its context occurs."""
        seen, count = self._exposure, Counter()
        for (kind, _, _), n in self.errors_.items():
            count[kind] += n
        letters = sum(n for context, n in seen.items() if len(context) == 1)
        pairs = sum(n for context, n in seen.items() if len(context) == 2)
        alphabet = sum(len(context) == 1 for context in seen) - 1
        places = dict(delete=pairs, swap=pairs, insert=letters * alphabet,
                      replace=letters * alphabet)

        def rate(error):
            # the mean of a Gamma posterior: the prior is one error at the mean rate
            kind, context, _ = error
            return (self.errors_[error] + 1) / (seen[context] + places[kind] / (count[kind] + 1))

        return rate

    def _edits1(self, word):
        letters = self._next_letters
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [a + b[1:] for a, b in splits if b]
        transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
        replaces = [a + c + b[1:] for a, b in splits if b for c in letters.get(a, ())]
        inserts = [a + c + b for a, b in splits for c in letters.get(a, ())]
        return set(deletes + transposes + replaces + inserts)

    def _known(self, words):
        return {w for w in words if w in self.freq_}

    def correct(self, word):
        word = normalize(word.lower())
        candidates = (self._known([word]) or self._known(self._edits1(word))
                      or self._known({e2 for e1 in self._edits1(word)
                                      for e2 in self._edits1(e1)}) or {word})
        candidates = sorted(candidates)                       # the first one wins a tie
        if self.errors_ is None or word in candidates:
            return max(candidates, key=lambda w: self.freq_[w])
        rate = self._rates()
        for n_errors in (1, 2):
            channel = {w: _channel(w, word, n_errors, rate) for w in candidates}
            if any(channel.values()):
                break
        return max(candidates, key=lambda w: ((self.freq_[w] + 0.5) * channel[w], self.freq_[w]))


def _ways(word, typo, n_errors, before=_START):
    """Each way to type ``word`` as ``typo`` with ``n_errors`` errors.

    A way is a list of ``(kind, context in the word, typed letter)``.
    """
    if n_errors == 0:
        if word == typo:
            yield []
        return
    if abs(len(word) - len(typo)) > n_errors:
        return
    if word and typo and word[0] == typo[0]:
        yield from _ways(word[1:], typo[1:], n_errors, word[0])
    errors = []
    if typo:
        errors.append((("insert", before, typo[0]), word, typo[1:], before))
    if word:
        errors.append((("delete", before + word[0], ""), word[1:], typo, word[0]))
    if word and typo and word[0] != typo[0]:
        errors.append((("replace", word[0], typo[0]), word[1:], typo[1:], word[0]))
    if len(word) > 1 and word[0] != word[1] and typo[:2] == word[1] + word[0]:
        errors.append((("swap", word[:2], ""), word[2:], typo[2:], word[1]))
    for error, rest, typed, last in errors:
        for way in _ways(rest, typed, n_errors - 1, last):
            yield [error, *way]


def _channel(word, typo, n_errors, rate):
    """``P(typo | word)``: the sum over all ways to make ``n_errors`` errors."""
    return sum(math.prod(map(rate, way)) for way in _ways(word, typo, n_errors))


__all__ = ["SpellCorrector"]
