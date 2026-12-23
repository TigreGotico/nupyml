"""Turning text into vectors a model can consume.

THE BAG OF WORDS
----------------
Represent a document by which words it contains and how often, discarding order
entirely. "Dog bites man" and "man bites dog" become identical -- an obviously
lossy model that works remarkably well, because for most classification tasks
vocabulary carries the signal and syntax is a refinement.

The matrix is enormous (a column per vocabulary word) and almost entirely zeros,
so it is stored sparse. That sparsity is why ``MultinomialNB`` and ``LinearSVC``
handle text so comfortably: cost scales with the words actually present, not with
the vocabulary.

WHY TF-IDF, NOT COUNTS
----------------------
Raw counts are dominated by words that are common everywhere -- "the" appears in
every document and distinguishes nothing. TF-IDF weights each count by how RARE
the word is across the corpus::

    tfidf = tf * log(n_documents / n_documents_containing_word)

A word in every document gets ``log(1) = 0`` and vanishes. A word in a handful
gets a large weight. So the representation emphasises exactly the terms that
discriminate, and the stopword list mostly stops being necessary.

Rows are then L2-normalised, so a long document and a short one on the same
topic land in the same direction -- which is what makes cosine similarity
meaningful, and why ``Normalizer``-style row scaling is the default here.

``ngram_range`` buys back a little of the word order that the bag of words threw
away, at the cost of a much larger vocabulary. ``analyzer`` changes the terms
from words to character n-grams, or to what a callable returns.
"""
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

from ..base import BaseEstimator, TransformerMixin, check_is_fitted
from ._analysis import build_analyzer

WORD_PATTERN = r"(?u)\b\w\w+\b"


class CountVectorizer(BaseEstimator, TransformerMixin):
    """Count the terms of each document, one column for each term of the training text.

    ``analyzer`` is ``"word"``, ``"char"``, ``"char_wb"`` or a callable that
    takes a document and returns its terms. ``ngram_range`` counts words for
    ``"word"`` and characters for the other two.
    """

    _estimator_tags = {"input": "text"}
    # for a model that was saved before the class had the parameters
    analyzer = "word"
    token_pattern = WORD_PATTERN

    def __init__(self, lowercase=True, ngram_range=(1, 1), min_df=1,
                 max_df=1.0, max_features=None, binary=False, stop_words=None,
                 analyzer="word", token_pattern=WORD_PATTERN):
        self.lowercase = lowercase
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.binary = binary
        self.stop_words = stop_words
        self.analyzer = analyzer
        self.token_pattern = token_pattern

    def fit(self, raw_documents, y=None):
        self.fit_transform(raw_documents)
        return self

    def fit_transform(self, raw_documents, y=None):
        columns = defaultdict()             # a new term gets the next free column
        columns.default_factory = columns.__len__
        X = self._count(raw_documents, columns.__getitem__, columns)
        n_docs = X.shape[0]
        df = np.bincount(X.indices, minlength=X.shape[1])
        max_df_count = self.max_df * n_docs if isinstance(self.max_df, float) \
            else self.max_df
        min_df_count = self.min_df * n_docs if isinstance(self.min_df, float) \
            else self.min_df
        kept = (min_df_count <= df) & (df <= max_df_count)
        terms = [t for t, keep in zip(columns, kept.tolist()) if keep]
        if self.max_features is not None:
            tf = np.bincount(X.indices, weights=X.data, minlength=X.shape[1])
            terms.sort(key=lambda t: (-tf[columns[t]], t))
            terms = terms[: self.max_features]
        terms.sort()
        self.vocabulary_ = {t: i for i, t in enumerate(terms)}
        X = X[:, [columns[t] for t in terms]]
        X.sort_indices()
        return self._binarized(X)

    def _count(self, raw_documents, column_of, columns):
        """Counts of the terms in CSR form. ``column_of(term)`` is None for a term
        that has no column; ``columns`` holds the columns, all of them at the end."""
        analyze = build_analyzer(self.analyzer, self.ngram_range, self.lowercase,
                                 self.token_pattern, self.stop_words)
        indptr, indices, counts = [0], [], []
        for doc in raw_documents:
            for term, count in Counter(analyze(doc)).items():
                column = column_of(term)
                if column is not None:
                    indices.append(column)
                    counts.append(count)
            indptr.append(len(indices))
        return sp.csr_matrix((np.array(counts, dtype=np.float64), indices, indptr),
                             shape=(len(indptr) - 1, len(columns)))

    def _binarized(self, X):
        if self.binary:
            X.data[:] = 1.0
        return X

    def transform(self, raw_documents):
        check_is_fitted(self, "vocabulary_")
        X = self._count(raw_documents, self.vocabulary_.get, self.vocabulary_)
        X.sort_indices()
        return self._binarized(X)

    def get_feature_names_out(self):
        check_is_fitted(self, "vocabulary_")
        return np.array(sorted(self.vocabulary_, key=self.vocabulary_.get))


class TfidfVectorizer(CountVectorizer):
    """``CountVectorizer`` with each count weighted by how rare its term is.

    ``analyzer``, ``ngram_range`` and ``token_pattern`` are those of
    ``CountVectorizer``.
    """

    def __init__(self, lowercase=True, ngram_range=(1, 1), min_df=1,
                 max_df=1.0, max_features=None, stop_words=None,
                 norm="l2", smooth_idf=True, sublinear_tf=False,
                 analyzer="word", token_pattern=WORD_PATTERN):
        super().__init__(lowercase=lowercase, ngram_range=ngram_range,
                         min_df=min_df, max_df=max_df,
                         max_features=max_features, stop_words=stop_words,
                         analyzer=analyzer, token_pattern=token_pattern)
        self.norm = norm
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf

    def fit_transform(self, raw_documents, y=None):
        X = super().fit_transform(raw_documents)
        n = X.shape[0]
        df = np.bincount(X.indices, minlength=X.shape[1])
        smooth = int(self.smooth_idf)
        self.idf_ = np.log((n + smooth) / (df + smooth)) + 1.0
        return self._tfidf(X)

    def fit(self, raw_documents, y=None):
        self.fit_transform(raw_documents)
        return self

    def transform(self, raw_documents):
        check_is_fitted(self, "idf_")
        return self._tfidf(super().transform(raw_documents))

    def _tfidf(self, X):
        if self.sublinear_tf:
            X.data = 1.0 + np.log(X.data)
        X.data *= self.idf_[X.indices]
        if self.norm not in ("l1", "l2"):
            return X
        n = X.shape[0]
        size = X.data * X.data if self.norm == "l2" else np.abs(X.data)
        used = np.diff(X.indptr) > 0        # reduceat needs rows with an entry
        norms = np.ones(n)
        norms[used] = np.add.reduceat(size, X.indptr[:-1][used])
        if self.norm == "l2":
            norms = np.sqrt(norms)
        norms[norms == 0.0] = 1.0
        # a CSR diagonal: sp.diags costs more than all of the above for one sentence
        return sp.csr_matrix((1.0 / norms, np.arange(n), np.arange(n + 1)), shape=(n, n)) @ X


from ._hashing import FeatureHasher, DictVectorizer, HashingVectorizer  # noqa: E402
from ._synthesis import DeepFeatureSynthesis  # noqa: E402

__all__ = ["CountVectorizer", "TfidfVectorizer", "FeatureHasher",
           "DictVectorizer", "HashingVectorizer", "DeepFeatureSynthesis"]
