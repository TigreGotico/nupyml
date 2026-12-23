"""Classify text with a compressor (Jiang et al., 2023; Cilibrasi and Vitanyi, 2005)."""
import gzip

import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import column_or_1d


def _bytes(text):
    if isinstance(text, str):
        return text.encode("utf-8")
    if isinstance(text, bytes):
        return text
    raise TypeError(f"expected str or bytes, got {type(text).__name__}")


def _size(data):
    return len(gzip.compress(data, mtime=0))


def _distance(x, size_x, y, size_y):
    together = _size(x + b" " + y)
    return (together - min(size_x, size_y)) / max(size_x, size_y)


def normalized_compression_distance(x, y):
    """Normalised compression distance of two texts, with gzip.

    Cilibrasi and Vitanyi (2005), "Clustering by Compression":
    ``(C(xy) - min(C(x), C(y))) / max(C(x), C(y))``, where ``C`` is the size of
    the compressed bytes. It is near 0 when one text adds little to the other
    and near 1 when they share nothing. The two texts are joined with a space.
    gzip sees only 32 KiB back, so longer texts look unrelated, and on very
    short texts the size of its header dominates. It is not exactly symmetric.
    """
    x, y = _bytes(x), _bytes(y)
    return _distance(x, _size(x), y, _size(y))


class GzipClassifier(BaseEstimator, ClassifierMixin):
    """Nearest neighbours under the gzip compression distance (Jiang et al., 2023).

    Jiang, Yang, Tsirlin, Tang, Dai and Lin, "'Low-Resource' Text
    Classification: A Parameter-Free Classification Method with Compressors".
    No training and no features: a text gets the majority label of the
    ``n_neighbors`` training texts that compress best with it. A tied vote goes
    to the label of the closest of the tied neighbours. The paper sets 2
    neighbours and reports "the maximum possible accuracy" of its experiments,
    which a rule that does not know the answer cannot reach on a tie. Each prediction
    compresses the text with every training text, so it is for small data.

    ``X`` is a sequence of str or bytes.
    """

    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        texts = [_bytes(x) for x in X]
        y = column_or_1d(y)
        if len(texts) != len(y):
            raise ValueError(f"X has {len(texts)} texts and y has {len(y)} labels")
        if not 0 < self.n_neighbors <= len(texts):
            raise ValueError("n_neighbors must be between 1 and the number of texts")
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self.texts_ = texts
        self.sizes_ = np.array([_size(t) for t in texts])
        return self

    def distances(self, X):
        """Distance of each text of ``X`` to each training text."""
        check_is_fitted(self, "texts_")
        out = np.empty((len(X), len(self.texts_)))
        for i, text in enumerate(map(_bytes, X)):
            size = _size(text)
            out[i] = [_distance(text, size, t, int(s))
                      for t, s in zip(self.texts_, self.sizes_)]
        return out

    def predict(self, X):
        nearest = np.argsort(self.distances(X), axis=1, kind="stable")
        labels = self._y[nearest[:, :self.n_neighbors]]
        out = np.empty(len(labels), dtype=int)
        for i, row in enumerate(labels):
            votes = np.bincount(row, minlength=len(self.classes_))
            out[i] = row[np.argmax(votes[row] == votes.max())]
        return self.classes_[out]
