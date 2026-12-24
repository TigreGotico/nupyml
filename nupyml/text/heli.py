"""Language identification word by word, with back-off to shorter n-grams."""
import re
from collections import Counter

import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ._words import LETTERS, normalize

_WORD = re.compile(rf"(?:{LETTERS})+")


def _grams(word, n):
    padded = f" {word} "
    return [padded[i:i + n] for i in range(len(padded) - n + 1)]


def _model(counts, languages, cut_off, penalty):
    """``(index, scores)``: a row of ``-log10`` relative frequencies per feature."""
    kept = []
    for language in languages:
        by_count = sorted(counts[language].items(), key=lambda item: (-item[1], item[0]))
        kept.append(by_count[:cut_off])
    index = {}
    for features in kept:
        for feature, _ in features:
            index.setdefault(feature, len(index))
    scores = np.full((len(index), len(languages)), float(penalty))
    for j, features in enumerate(kept):
        total = sum(count for _, count in features)
        for feature, count in features:
            scores[index[feature], j] = -np.log10(count / total)
    return index, scores


class HeLI(BaseEstimator, ClassifierMixin):
    """Identify the language of a text, and of each word in it (Jauhiainen,
    Lindén and Jauhiainen, 2016, "HeLI, a word-based backoff method for language
    identification").

    Each word is scored by its frequency in each language. A word that no
    language has seen is scored by its character n-grams, the longest length that
    any language knows, with a space on each side of the word. The text gets the
    mean of its word scores; a score is ``-log10`` of a relative frequency, so
    the lowest wins. Use it for close languages and short texts.

    No model comes with the class: ``fit`` takes your texts and their languages.
    Words are runs of letters, in lower case. ``n_max`` is the longest n-gram,
    ``cut_off`` the number of words, and of n-grams of each length, kept for a
    language, and ``penalty`` the score of a feature that a language lacks. The
    defaults are those that the paper used on its test set A.

    ``label_words`` and ``spans`` go beyond the paper, which labels whole texts:
    they choose a language for each word so that the sum of the word scores plus
    ``switch_penalty`` for each change of language is lowest (Viterbi). A higher
    value gives longer spans; 0 takes the best language of each word alone.

    Ties, and a text with no word, go to the first of ``classes_``.
    """

    _estimator_tags = {"input": "text"}

    def __init__(self, n_max=6, cut_off=120000, penalty=6.6, switch_penalty=1.0):
        self.n_max = n_max
        self.cut_off = cut_off
        self.penalty = penalty
        self.switch_penalty = switch_penalty

    def fit(self, X, y):
        texts, y = list(X), np.asarray(y)
        if len(texts) != len(y):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("at least one text is necessary")
        if self.n_max < 1:
            raise ValueError("n_max must be at least 1")
        self.classes_, labels = np.unique(y, return_inverse=True)
        languages = range(len(self.classes_))
        words = [Counter() for _ in languages]
        for text, label in zip(texts, labels):
            words[label].update(self._split(text))
        self.word_index_, self.word_scores_ = _model(words, languages, self.cut_off,
                                                     self.penalty)
        self.gram_models_ = []
        for n in range(1, self.n_max + 1):
            grams = [Counter() for _ in languages]
            for j in languages:
                for word, count in words[j].items():
                    for gram in _grams(word, n):
                        grams[j][gram] += count
            self.gram_models_.append(_model(grams, languages, self.cut_off, self.penalty))
        return self

    def _split(self, text):
        return [w.lower() for w in _WORD.findall(normalize(str(text)))]

    def _score_word(self, word):
        row = self.word_index_.get(word)
        if row is not None:
            return self.word_scores_[row]
        for n in range(min(len(self.gram_models_), len(word) + 2), 0, -1):
            index, scores = self.gram_models_[n - 1]
            rows = [index[g] for g in _grams(word, n) if g in index]
            if rows:
                return scores[rows].mean(axis=0)
        return np.full(len(self.classes_), float(self.penalty))

    def _score_words(self, words):
        return np.array([self._score_word(w) for w in words]).reshape(-1, len(self.classes_))

    def scores(self, X):
        """The score of each text in each of ``classes_``; the lowest is best."""
        check_is_fitted(self, "word_index_")
        rows = []
        for text in [X] if isinstance(X, str) else X:
            words = self._score_words(self._split(text))
            rows.append(words.mean(axis=0) if len(words)
                        else np.full(len(self.classes_), float(self.penalty)))
        return np.array(rows).reshape(-1, len(self.classes_))

    def predict(self, X):
        best = self.scores(X).argmin(axis=1)
        labels = self.classes_[best]
        return labels[0] if isinstance(X, str) else labels

    def _path(self, scores):
        """The cheapest sequence of languages for the words."""
        if not len(scores):
            return []
        change = self.switch_penalty * (1 - np.eye(len(self.classes_)))
        total, back = scores[0], []
        for row in scores[1:]:
            options = total[:, None] + change
            back.append(options.argmin(axis=0))
            total = options.min(axis=0) + row
        path = [int(total.argmin())]
        for previous in reversed(back):
            path.append(int(previous[path[-1]]))
        return path[::-1]

    def label_words(self, text):
        """``(word, language)`` for each word of ``text``."""
        check_is_fitted(self, "word_index_")
        words = self._split(text)
        path = self._path(self._score_words(words))
        names = self.classes_.tolist()
        return [(w, names[j]) for w, j in zip(words, path)]

    def spans(self, text):
        """``(piece_of_text, language)`` for each run of words of one language."""
        check_is_fitted(self, "word_index_")
        text = normalize(str(text))
        matches = list(_WORD.finditer(text))
        path = self._path(self._score_words([m[0].lower() for m in matches]))
        runs = []
        for match, j in zip(matches, path):
            if runs and runs[-1][2] == j:
                runs[-1][1] = match.end()
            else:
                runs.append([match.start(), match.end(), j])
        names = self.classes_.tolist()
        return [(text[a:b], names[j]) for a, b, j in runs]


__all__ = ["HeLI"]
