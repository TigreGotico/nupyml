"""Language identification from character n-gram profiles."""
from collections import Counter, defaultdict

import numpy as np

from ..base import BaseEstimator
from ._words import tokenize

_PROFILE_SIZE = 300


class LanguageDetector(BaseEstimator):
    """Identify a language from CHARACTER n-grams (Dunning, 1994; Cavnar & Trenkle, 1994).

    Every language has a fingerprint in its letter statistics -- English is full of
    "the" and "ing", Portuguese of "ao" and "que". This learns a character n-gram
    profile per language from example text and classifies a new string by the language
    whose profile it matches best. It needs no dictionaries. Two ways to match:

    * ``method="bayes"``: the language that gives the n-grams of length ``n`` the highest
      probability, with add-one smoothing. Dunning takes the probability of each letter
      after the ones before it. Here the n-grams count as independent (naive Bayes).
    * ``method="rank"``: Cavnar and Trenkle. A profile is the list of the 300 most
      frequent n-grams of all lengths from 1 to ``n``, each word on its own between
      blanks. The distance of two profiles is the sum of the differences in rank, and an
      n-gram that is absent counts 300. The paper uses ``n=5``.

    The first way uses the counts, so it has an advantage on short strings.
    """

    _estimator_tags = {"input": "text"}
    method = "bayes"          # for a model that was saved before the parameter existed

    def __init__(self, n=3, method="bayes"):
        self.n = n
        self.method = method

    def _grams(self, text):
        t = "  " + text.lower() + " "
        return [t[i:i + self.n] for i in range(len(t) - self.n + 1)]

    def _ranks(self, texts):
        """``{n-gram: rank}`` of the most frequent n-grams. Equal counts go by the alphabet."""
        counts = Counter()
        for word in (word for text in texts for word in tokenize(text)):
            counts.update(word)
            for n in range(2, self.n + 1):
                padded = " " + word + " " * (n - 1)
                counts.update(padded[i:i + n] for i in range(len(padded) - n + 1))
        ranked = sorted(counts, key=lambda gram: (-counts[gram], gram))[:_PROFILE_SIZE]
        return {gram: rank for rank, gram in enumerate(ranked)}

    def fit(self, texts, labels):
        if self.method not in ("bayes", "rank"):
            raise ValueError(f"method must be 'bayes' or 'rank', not {self.method!r}")
        if self.method == "rank":
            by_label = defaultdict(list)
            for text, label in zip(texts, labels):
                by_label[label].append(text)
            self.profiles_ = {label: self._ranks(own) for label, own in by_label.items()}
            self.classes_ = sorted(self.profiles_)
            return self
        self.profiles_ = {}
        self.vocab_ = set()
        by_lang = defaultdict(lambda: defaultdict(int))
        for t, lab in zip(texts, labels):
            for g in self._grams(t):
                by_lang[lab][g] += 1; self.vocab_.add(g)
        V = len(self.vocab_)
        for lab, counts in by_lang.items():
            total = sum(counts.values())
            self.profiles_[lab] = (counts, total, V)        # add-one smoothed at query
        self.classes_ = sorted(self.profiles_)
        return self

    def predict(self, texts):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        out = []
        for t in texts:
            if self.method == "rank":
                ranks = self._ranks([t])
                out.append(min(self.classes_,
                               key=lambda lab: _out_of_place(ranks, self.profiles_[lab])))
                continue
            grams = self._grams(t)
            best, best_ll = None, -np.inf
            for lab, (counts, total, V) in self.profiles_.items():
                ll = sum(np.log((counts.get(g, 0) + 1) / (total + V)) for g in grams)
                if ll > best_ll:
                    best_ll, best = ll, lab
            out.append(best)
        return out[0] if single else out


def _out_of_place(ranks, profile):
    """Sum of the rank differences. An n-gram that the profile lacks counts the maximum."""
    return sum(abs(rank - profile[gram]) if gram in profile else _PROFILE_SIZE
               for gram, rank in ranks.items())


__all__ = ["LanguageDetector"]
