"""Decide an ambiguous word from the single strongest clue near it (Yarowsky, 1994)."""
import unicodedata
from collections import Counter
from operator import index

import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_labels
from ._words import tokenize

# pairs of neighbours, as offsets from the target word
_PAIRS = {"-2,-1": (-2, -1), "-1,+1": (-1, 1), "+1,+2": (1, 2)}
_KINDS = ["-1", "+1", *_PAIRS, "window"]


def _strip_accents(word):
    """The word without the diacritics of Latin, Greek and Cyrillic letters."""
    if word.isascii():
        return word
    kept = (c for c in unicodedata.normalize("NFD", word)
            if not "\u0300" <= c <= "\u036f")
    return unicodedata.normalize("NFC", "".join(kept))


class YarowskyDecisionList(ClassifierMixin, BaseEstimator):
    """Decision list for an ambiguous word (Yarowsky, 1994).

    D. Yarowsky, "Decision Lists for Lexical Ambiguity Resolution: Application
    to Accent Restoration in Spanish and French", ACL 1994.

    Use it to pick one of the forms of a word from the words near it, such as
    "esta" or "está" in text with no accents, or one sense of a word. Each clue
    is a word or a word pair near the target. A clue gets the score
    ``log2((n_best + alpha) / (n_others + alpha))``, where ``n_best`` counts the
    training texts with the clue in its most frequent class and ``n_others``
    those in all other classes. The list holds the clues from the highest score
    down. A prediction uses only the first clue of the list that the text has.
    The scores are not added. A text with none of the clues gets the most
    frequent class.

    The clues are the word at -1, the word at +1, the pairs at (-2, -1),
    (-1, +1) and (+1, +2), and each word at most ``window`` words away.

    ``X`` is a list of texts. A text must hold ``target`` one time. For a text
    with more than one, give the pair ``(text, k)``, which selects occurrence
    ``k``, counted from 0. ``y`` is the correct form of each target. For a
    search or a cross-validation, write each sample of ``X`` as a pair.

    Differences from the paper:

    * More than two classes are possible: ``n_others`` pools the other classes.
      For two classes the score is that of the paper.
    * A clue with a score of zero or less is not in the list.
    * Equal scores are ordered by the count of the clue, then by the kind of
      clue in the order above, then by the words.
    * There is no pruning, no interpolation with residual counts, no lemma,
      part of speech or word class, and no list shared by several words.
    * ``predict_proba`` gives the smoothed class shares of the one clue used.

    Parameters
    ----------
    target : str or None
        The ambiguous word. With None a text has no target position, so each of
        its words is a clue of the kind ``window`` and ``window`` has no effect.
    window : int
        Reach of the ``window`` clues, in words on each side. The paper suggests
        3 or 4 for local ambiguities and 20 to 50 for ambiguities of topic.
    alpha : float
        Constant added to both counts, above 0. The paper found 0.1 to 0.25
        effective.
    strip_accents : bool
        Compare words with their diacritics removed, in the texts and in
        ``target``. Accent restoration needs True, so that accented training
        text gives the same clues as text with no accents.

    Attributes
    ----------
    classes_ : ndarray
        The class labels.
    rules_ : list of (kind, words, label, score)
        The decision list, strongest first. ``words`` is a tuple.
    default_ : label
        The most frequent class in training.
    """

    _estimator_tags = {"input": "text"}

    def __init__(self, target=None, window=20, alpha=0.1, strip_accents=True):
        self.target = target
        self.window = window
        self.alpha = alpha
        self.strip_accents = strip_accents

    def _words(self, text):
        words = tokenize(text)
        return [_strip_accents(w) for w in words] if self.strip_accents else words

    def _clues(self, sample):
        """The set of ``(kind, words)`` clues of one sample."""
        text, occurrence = sample, None
        if not isinstance(sample, str):
            # a pair is a tuple, a list or a row of an array of strings
            try:
                text, occurrence = sample
                occurrence = int(occurrence) if isinstance(occurrence, str) else index(occurrence)
            except (TypeError, ValueError):
                text = None
        if not isinstance(text, str):
            raise ValueError(f"each sample must be a str or (str, k), got {sample!r}")
        words = self._words(text)
        if self.target is None:
            if occurrence is not None:
                raise ValueError("a (text, k) sample needs a target word")
            return {("window", (w,)) for w in words}

        target = self._words(self.target)
        places = [i for i, w in enumerate(words) if [w] == target]
        if occurrence is None:
            if len(places) != 1:
                raise ValueError(
                    f"{text!r} holds {self.target!r} {len(places)} times; "
                    "give one text for each target, or the pair (text, k)")
            occurrence = 0
        if not 0 <= occurrence < len(places):
            raise ValueError(f"{text!r} has no occurrence {occurrence} of {self.target!r}")
        at = places[occurrence]

        def word(offset):
            return words[at + offset] if 0 <= at + offset < len(words) else None

        clues = {("-1", (word(-1),)), ("+1", (word(1),))}
        clues |= {(kind, (word(a), word(b))) for kind, (a, b) in _PAIRS.items()}
        clues = {c for c in clues if None not in c[1]}
        near = words[max(at - self.window, 0):at] + words[at + 1:at + 1 + self.window]
        return clues | {("window", (w,)) for w in near}

    def _samples(self, X):
        if isinstance(X, str) or len(X) == 0:
            raise ValueError("X must be a non-empty list of texts")
        return [self._clues(sample) for sample in X]

    def fit(self, X, y):
        if not 0 < self.alpha < np.inf:
            raise ValueError(f"alpha must be above 0 and finite, got {self.alpha!r}")
        if self.window < 0:
            raise ValueError(f"window must be 0 or more, got {self.window!r}")
        if self.target is not None and len(self._words(self.target)) != 1:
            raise ValueError(f"target must be one word, got {self.target!r}")
        samples = self._samples(X)
        y = check_labels(y)
        if y.shape != (len(samples),):
            raise ValueError(f"y must have shape ({len(samples)},), got {y.shape}")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise ValueError("y holds infinity")
        self.classes_, labels = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)

        counted = Counter((clue, label) for clues, label in zip(samples, labels.tolist())
                          for clue in clues)
        row = {}
        for clue, _ in counted:
            row.setdefault(clue, len(row))
        counts = np.zeros((len(row), n_classes))
        for (clue, label), n in counted.items():
            counts[row[clue], label] = n

        total = counts.sum(axis=1)
        best = counts.max(axis=1)
        score = np.log2((best + self.alpha) / (total - best + self.alpha))
        clues = list(row)
        order = sorted(np.flatnonzero(score > 0).tolist(),
                       key=lambda i: (-score[i], -total[i],
                                      _KINDS.index(clues[i][0]), clues[i][1]))
        labels_of = self.classes_[counts.argmax(axis=1)].tolist()
        self.rules_ = [(*clues[i], labels_of[i], float(score[i])) for i in order]

        # the last row is the default, for a text with none of the clues
        prior = np.bincount(labels, minlength=n_classes)
        self.default_ = self.classes_.tolist()[prior.argmax()]
        table = np.vstack([counts[order], prior]) + self.alpha
        self._proba = table / table.sum(axis=1, keepdims=True)
        self._rank = {clues[i]: rank for rank, i in enumerate(order)}
        return self

    def predict_proba(self, X):
        """Smoothed class shares of the first rule of the list that each text has."""
        check_is_fitted(self, "rules_")
        default = len(self.rules_)
        used = [min((self._rank.get(c, default) for c in clues), default=default)
                for clues in self._samples(X)]
        return self._proba[used]

    def predict(self, X):
        # the highest share of a row is the label of its rule
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


__all__ = ["YarowskyDecisionList"]
