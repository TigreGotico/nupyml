"""Feature hashing and dict vectorization: features without a vocabulary.

THE VOCABULARY PROBLEM
----------------------
``CountVectorizer`` and friends must first BUILD a vocabulary -- scan all the
data, assign each distinct token a column index, and store that map. For a
streaming or web-scale problem that map can be enormous and must be kept in memory
and in sync between training and serving. The hashing trick removes it entirely.
"""
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_array

from ..base import BaseEstimator, TransformerMixin
from ..utils._index32 import narrow_indices
from ._analysis import build_analyzer, check_documents, scale_rows

HASH_CACHE = 2 ** 16    # terms whose hash one transform keeps: a hash costs more than a lookup


def _hash(s, seed=0):
    import hashlib
    h = hashlib.blake2b(str(s).encode("utf-8", "surrogatepass"), digest_size=8,
                        salt=(int(seed) % 2 ** 64).to_bytes(8, "little"))
    return int.from_bytes(h.digest(), "little")


class FeatureHasher(BaseEstimator, TransformerMixin):
    """The hashing trick: map features to columns by HASHING, no vocabulary.

    THE IDEA
    --------
    Instead of learning "feature X -> column 7", just HASH the feature name to a
    column in a fixed-size output: ``column = hash(name) % n_features``. No
    vocabulary is stored, nothing must be fit, and a feature never seen before
    still gets a column -- so training and serving need no shared state at all.
    This is what makes it work on unbounded, streaming feature spaces.

    THE COST: COLLISIONS
    --------------------
    Two different features can hash to the same column and get added together --
    a collision that mixes their signals. With enough columns collisions are rare
    and their effect averages out, so a linear model barely notices; shrink the
    table and accuracy degrades gracefully. The ``alternate_sign`` trick -- flip
    the sign for half the hashes -- makes colliding features tend to CANCEL rather
    than reinforce, so the collisions are unbiased in expectation. That is the
    detail that makes hashing safe rather than merely cheap.

    Weinberger et al. (2009).
    """

    _estimator_tags = {"input": "tokens"}

    def __init__(self, n_features=1024, alternate_sign=True):
        self.n_features = n_features
        self.alternate_sign = alternate_sign

    def fit(self, X, y=None):
        return self                             # nothing to learn -- the point

    def transform(self, raw):
        """``raw`` is a sequence of dicts {feature: value} or iterables of names."""
        raw = list(raw)
        rows, cols, data = [], [], []
        for i, sample in enumerate(raw):
            items = sample.items() if isinstance(sample, dict) \
                else ((f, 1) for f in sample)
            for name, value in items:
                h = _hash(name)
                col = h % self.n_features
                # the top bit sets the sign; the column uses the low bits
                sign = 1 if (not self.alternate_sign or h >> 63) else -1
                rows.append(i)
                cols.append(col)
                data.append(sign * value)
        return narrow_indices(csr_array((data, (rows, cols)),
                                        shape=(len(raw), self.n_features)))


class DictVectorizer(BaseEstimator, TransformerMixin):
    """Turn dicts of features into a matrix, one-hot encoding string values.

    The vocabulary-BASED counterpart to FeatureHasher, for when the feature space
    is small enough to enumerate. It learns a column per feature: numeric features
    map to a column directly, and a string value ``{"city": "Paris"}`` becomes a
    one-hot column ``"city=Paris"``. So mixed numeric/categorical records become a
    clean numeric matrix with an inspectable, reversible column mapping -- the
    thing you give up with hashing in exchange for that inspectability.

    ``sparse=True`` gives a ``csr_array``, for many features of which a sample has few.
    """

    _estimator_tags = {"input": "records"}
    sparse = False      # for a model that was saved before the class had the parameter

    def __init__(self, sparse=False):
        self.sparse = sparse

    def fit(self, X, y=None):
        self.vocabulary_ = {}
        for sample in X:
            for key, value in sample.items():
                name = f"{key}={value}" if isinstance(value, str) else key
                if name not in self.vocabulary_:
                    self.vocabulary_[name] = len(self.vocabulary_)
        self.feature_names_ = sorted(self.vocabulary_, key=self.vocabulary_.get)
        return self

    def transform(self, X):
        if self.sparse:
            return self._csr(X)
        rows = []
        for sample in X:
            row = np.zeros(len(self.vocabulary_))
            for column, value in self._entries(sample).items():
                row[column] = value
            rows.append(row)
        return np.array(rows)

    def _entries(self, sample):
        """The value of each column that the sample has."""
        entries = {}
        for key, value in sample.items():
            name = f"{key}={value}" if isinstance(value, str) else key
            if name in self.vocabulary_:
                # string -> one-hot (value 1), numeric -> its value
                entries[self.vocabulary_[name]] = 1 if isinstance(value, str) else value
        return entries

    def _csr(self, X):
        indptr, indices, data = [0], [], []
        for sample in X:
            entries = self._entries(sample)
            indices += entries
            data += entries.values()
            indptr.append(len(indices))
        out = narrow_indices(csr_array((np.array(data, dtype=np.float64), indices, indptr),
                                       shape=(len(indptr) - 1, len(self.vocabulary_))))
        out.sort_indices()
        return out

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class HashingVectorizer(BaseEstimator, TransformerMixin):
    """Text vectorization by hashing tokens -- stateless CountVectorizer.

    CountVectorizer's vocabulary is the thing that does not scale: on a huge or
    streaming corpus it grows without bound and must be held in memory. This hashes
    each token straight to a column, so it is stateless and needs no fit -- you can
    vectorize a document stream you have never seen, in constant memory. The trade
    is the same as FeatureHasher's: token collisions, made unbiased by the signed
    hash, and no way to map a column back to its word.

    ``analyzer`` and ``ngram_range`` are those of ``CountVectorizer``. A word is a
    run of characters with no space in it, so "off!" and "off" are two words;
    ``token_pattern=r"(?u)\\b\\w\\w+\\b"`` gives the words of ``CountVectorizer``. The
    text is always in lower case, except for a callable ``analyzer``. The hash is
    BLAKE2b of the UTF-8 text, so each process gives a term the same column.
    ``norm`` is ``"l1"``, ``"l2"`` or None, which leaves the counts.
    """

    _estimator_tags = {"input": "text"}
    # for a model that was saved before the class had the parameters
    analyzer = "word"
    ngram_range = (1, 1)
    token_pattern = r"\S+"
    norm = None

    def __init__(self, n_features=2 ** 18, alternate_sign=True, analyzer="word",
                 ngram_range=(1, 1), token_pattern=r"\S+", norm=None):
        self.n_features = n_features
        self.alternate_sign = alternate_sign
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.token_pattern = token_pattern
        self.norm = norm

    def fit(self, X, y=None):
        return self

    def transform(self, documents):
        analyze = build_analyzer(self.analyzer, self.ngram_range, True, self.token_pattern)
        hash_of = lru_cache(HASH_CACHE)(_hash)
        rows, cols, data = [], [], []
        n = 0
        for i, doc in enumerate(check_documents(documents)):
            n = i + 1
            for term, count in Counter(analyze(doc)).items():
                h = hash_of(term)
                sign = 1 if (not self.alternate_sign or h >> 63) else -1
                rows.append(i)
                cols.append(h % self.n_features)
                data.append(sign * count)
        X = narrow_indices(csr_array((data, (rows, cols)), shape=(n, self.n_features)))
        return scale_rows(X, self.norm)


__all__ = ["FeatureHasher", "DictVectorizer", "HashingVectorizer"]
