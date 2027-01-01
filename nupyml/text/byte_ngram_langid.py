"""Language identification on byte n-grams that say little about the text type."""
from collections import Counter

import numpy as np
import scipy.sparse as sp
from scipy.special import xlogy

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..naive_bayes import MultinomialNB
from ..utils._index32 import narrow_indices


def _ngrams(text, max_order):
    """A generator: a list of all n-grams takes far more memory than the text."""
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return (data[i:i + n] for n in range(1, max_order + 1)
            for i in range(len(data) - n + 1))


def _entropy(counts):
    """Entropy in nats of each row of class counts."""
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    return -xlogy(p, p).sum(axis=-1)


def _information_gain(present, totals):
    """Gain of "the text holds the n-gram" about the class.

    ``present`` has a row per n-gram: how many texts of each class hold it.
    ``totals`` is the number of texts of each class.
    """
    n = totals.sum()
    share = present.sum(axis=1) / n
    return (_entropy(totals) - share * _entropy(present)
            - (1 - share) * _entropy(totals - present))


class LangID(BaseEstimator, ClassifierMixin):
    """Identify a language from chosen byte n-grams (Lui and Baldwin, 2012).

    "langid.py: an off-the-shelf language identification tool", with the feature
    selection of "Cross-domain feature selection for language identification"
    (2011). The features are n-grams of the UTF-8 bytes. For each language, the
    n-grams are kept that tell it from the others (information gain) minus what
    they tell about the domain of the text, such as news or subtitles. A
    multinomial naive Bayes classifier counts them. Use it when the text to
    identify is of another kind than the training text.

    No model comes with the class: fit it on your own texts. ``fit`` takes texts
    (``str``, or ``bytes`` in any encoding), their languages and, optionally, the
    domain of each text; without domains nothing is subtracted. Scores that are
    equal to 12 decimals are a tie, and the n-gram that comes first in byte order
    is kept. An empty text, or one with no chosen n-gram, gets the class shares of
    the training texts, not "unknown".

    Parameters: ``max_order`` is the longest n-gram, ``n_features`` the number
    kept per language, ``max_candidates`` the number of n-grams of each length, by
    document frequency, that are considered, and ``alpha`` the smoothing of the
    naive Bayes. The defaults are those of the paper.
    """

    _estimator_tags = {"input": "text"}

    def __init__(self, max_order=4, n_features=300, max_candidates=15000, alpha=1.0):
        self.max_order = max_order
        self.n_features = n_features
        self.max_candidates = max_candidates
        self.alpha = alpha

    def fit(self, X, y, domains=None):
        texts, y = list(X), np.asarray(y)
        if len(texts) != len(y) or (domains is not None and len(domains) != len(y)):
            raise ValueError("texts, labels and domains must have the same length")
        if not any(len(text) for text in texts):
            raise ValueError("fit needs at least one text that is not empty")
        frequency = Counter()
        for text in texts:
            frequency.update(set(_ngrams(text, self.max_order)))
        candidates = []
        for n in range(1, self.max_order + 1):
            of_length = sorted((g for g in frequency if len(g) == n),
                               key=lambda g: (-frequency[g], g))
            candidates += of_length[:self.max_candidates]
        candidates.sort()

        counts = self._count(texts, {g: j for j, g in enumerate(candidates)})
        held = (counts > 0).astype(float)
        classes, label = np.unique(y, return_inverse=True)
        in_class = np.eye(len(classes))[label]
        present, totals = held.T @ in_class, in_class.sum(axis=0)
        domain_gain = 0.0
        if domains is not None:
            _, domain = np.unique(domains, return_inverse=True)
            in_domain = np.eye(domain.max() + 1)[domain]
            domain_gain = _information_gain(held.T @ in_domain, in_domain.sum(axis=0))

        chosen = set()
        for k in range(len(classes)):
            one = np.column_stack((present[:, k], present.sum(axis=1) - present[:, k]))
            against_rest = np.array([totals[k], totals.sum() - totals[k]])
            score = _information_gain(one, against_rest) - domain_gain
            # candidates are in byte order, so a stable sort breaks ties by it
            best = np.argsort(-np.round(score, 12), kind="stable")[:self.n_features]
            chosen.update(best.tolist())
        keep = sorted(chosen)
        self.features_ = [candidates[j] for j in keep]
        self.nb_ = MultinomialNB(alpha=self.alpha).fit(counts[:, keep], y)
        self.classes_ = self.nb_.classes_
        return self

    def _count(self, texts, index):
        counts, cols, ends = [], [], [0]
        for text in texts:
            found = Counter(index[g] for g in _ngrams(text, self.max_order) if g in index)
            cols += found.keys()
            counts += found.values()
            ends.append(len(cols))
        return narrow_indices(sp.csr_array((np.array(counts, dtype=float), cols, ends),
                                           shape=(len(texts), len(index))))

    def _features_of(self, X):
        check_is_fitted(self, "features_")
        texts = [X] if isinstance(X, (str, bytes)) else list(X)
        return self._count(texts, {g: j for j, g in enumerate(self.features_)})

    def predict_proba(self, X):
        """Probability of each of ``classes_`` for each text."""
        return self.nb_.predict_proba(self._features_of(X))

    def predict(self, X):
        labels = self.nb_.predict(self._features_of(X))
        return labels[0] if isinstance(X, (str, bytes)) else labels


__all__ = ["LangID"]
