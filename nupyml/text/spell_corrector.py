"""Fix typos with a noisy-channel edit model (Norvig, 2007)."""
from collections import Counter, defaultdict
from functools import cached_property

from ..base import BaseEstimator
from ._words import normalize, tokenize


class SpellCorrector(BaseEstimator):
    """Fix typos with a noisy-channel edit model (Norvig, 2007).

    A misspelling is a correct word corrupted by a few edits. To fix it, generate
    every word within one or two EDITS (insert, delete, replace, transpose) of the
    input, keep those that are REAL words (in a frequency dictionary), and return the
    most probable one -- most frequent wins, since a common word is a more likely
    intended target than a rare one. It is the whole of a working spell-checker in a
    page of code, and a clean illustration of the noisy-channel model. Trained from a
    word-frequency corpus.

    The alphabet is that of the training text. An edit adds a letter only where the
    dictionary has a word that starts with the text before it and that letter. This
    loses no correction, and keeps the search small for an alphabet of any size.
    """

    _estimator_tags = {"input": "text"}

    def fit(self, corpus):
        self.freq_ = Counter()
        for line in corpus:
            self.freq_.update(tokenize(line))
        self.__dict__.pop("_next_letters", None)              # computed again on demand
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
        return max(candidates, key=lambda w: self.freq_[w])   # most probable


__all__ = ["SpellCorrector"]
