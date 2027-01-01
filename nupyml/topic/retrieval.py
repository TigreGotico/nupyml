"""More ways to rank documents, and to improve a ranking after the first search.

Each ranker takes tokenised documents, as ``BM25`` does. ``rocchio`` and ``rm3``
change the query from documents that are taken to be relevant.
``reciprocal_rank_fusion`` joins the rankings of several rankers, and
``maximal_marginal_relevance`` reorders one so that its head does not repeat itself.
"""
from collections import Counter

import numpy as np
import scipy.sparse as sp

from ..base import BaseEstimator, check_is_fitted
from ..utils import _check_count


def _count_matrix(documents, vocabulary):
    """Documents by terms counts, in CSC form. New terms are added to ``vocabulary``."""
    documents = list(documents)
    rows, cols = [], []
    for i, document in enumerate(documents):
        for term in document:
            rows.append(i)
            cols.append(vocabulary.setdefault(term, len(vocabulary)))
    shape = (len(documents), len(vocabulary))
    return sp.csc_array((np.ones(len(rows)), (rows, cols)), shape=shape)


def _column(matrix, j):
    out = np.zeros(matrix.shape[0])
    start, end = matrix.indptr[j], matrix.indptr[j + 1]
    out[matrix.indices[start:end]] = matrix.data[start:end]
    return out


def _weights(query):
    """A query as ``{term: weight}``: a list of terms weighs each by its count."""
    return query if isinstance(query, dict) else Counter(query)


class _Ranker(BaseEstimator):
    def rank(self, query, top_n=None):
        """Document indices, the best first. Equal scores keep the document order."""
        if top_n is not None:
            _check_count(top_n, "top_n", minimum=0)
        return np.argsort(-self.score(query), kind="stable")[:top_n]


class QueryLikelihood(_Ranker):
    """Query likelihood with Dirichlet smoothing (Zhai and Lafferty, 2001).

    "A study of smoothing methods for language models applied to ad hoc
    information retrieval". A document scores by the log-probability that its own
    word distribution gives to the query. That distribution is mixed with the one
    of the whole collection, with more weight on the collection for a short
    document; ``mu`` is the number of words the collection counts for. Use it as a
    ranker with one parameter, and as the first pass of ``rm3``.

    A query term that no document holds is ignored: its probability is zero in
    every model. ``mu`` must be above 0.
    """

    def __init__(self, mu=2000.0):
        self.mu = mu

    def fit(self, documents):
        self.vocabulary_ = {}
        self.counts_ = _count_matrix(documents, self.vocabulary_)
        self.doc_len_ = np.asarray(self.counts_.sum(axis=1)).ravel()
        self.collection_prob_ = (np.asarray(self.counts_.sum(axis=0)).ravel()
                                 / max(self.doc_len_.sum(), 1))
        return self

    def score(self, query):
        """``sum_w weight(w) log((c(w, d) + mu p(w | C)) / (|d| + mu))``."""
        check_is_fitted(self, "counts_")
        scores = np.zeros(len(self.doc_len_))
        for term, weight in _weights(query).items():
            j = self.vocabulary_.get(term)
            if j is None or weight == 0:
                continue
            smoothed = _column(self.counts_, j) + self.mu * self.collection_prob_[j]
            scores += weight * np.log(smoothed / (self.doc_len_ + self.mu))
        return scores


def rm3(model, query, n_docs=10, n_terms=10, original_weight=0.5):
    """Expand a query with the words of its best documents (RM3).

    Lavrenko and Croft, "Relevance based language models" (2001), give the
    relevance model: the word distribution of the ``n_docs`` best documents, each
    weighted by the probability it gives to the query. Only documents that hold a
    query term are taken, as a search engine returns them. As Abdul-Jaleel et al. do
    ("UMass at TREC 2004"), and as is now called RM3, the ``n_terms`` likeliest
    words of it are kept and mixed with the query, which has the share
    ``original_weight``. Use it when
    queries are short and relevant documents use other words than the query does.

    ``model`` is a fitted ``QueryLikelihood``. The result is ``{term: weight}``
    with weights that sum to one; give it to ``model.score``. As is usual for
    RM3, the word distribution of a document is its counts over its length,
    without smoothing, and all documents have the same prior.
    """
    query = {t: w for t, w in _weights(query).items() if t in model.vocabulary_}
    total = sum(query.values())
    if not total:
        return {}
    best = model.rank(query)
    held = sum(_column(model.counts_, model.vocabulary_[t]) for t, w in query.items() if w)
    best = best[held[best] > 0][:n_docs]
    log_likelihood = model.score(query)[best]
    posterior = np.exp(log_likelihood - log_likelihood.max())
    posterior /= posterior.sum()
    counts = model.counts_.tocsr()[best]
    relevance = counts.T @ (posterior / np.maximum(model.doc_len_[best], 1))

    keep = np.argsort(-relevance, kind="stable")[:n_terms]
    keep = keep[relevance[keep] > 0]
    terms = list(model.vocabulary_)
    expanded = {t: original_weight * w / total for t, w in query.items()}
    for j in keep:
        share = (1 - original_weight) * relevance[j] / relevance[keep].sum()
        expanded[terms[j]] = expanded.get(terms[j], 0.0) + float(share)
    return expanded


class BM25Plus(_Ranker):
    """BM25 with a lower bound on the gain of a matched term (Lv and Zhai, 2011).

    "Lower-bounding term frequency normalization". In BM25 a very long document
    with a query term can score almost as if it did not have it. BM25+ adds
    ``delta`` to each term that a document holds. Use it instead of ``BM25`` when
    document lengths differ much.

    The idf is ``log((N + 1) / df)``, as in the paper. A term that the query
    repeats counts each time (the paper's ``k3`` taken as infinite).
    """

    def __init__(self, k1=1.2, b=0.75, delta=1.0):
        self.k1 = k1
        self.b = b
        self.delta = delta

    def fit(self, documents):
        self.vocabulary_ = {}
        self.counts_ = _count_matrix(documents, self.vocabulary_)
        self.doc_len_ = np.asarray(self.counts_.sum(axis=1)).ravel()
        df = np.diff(self.counts_.indptr)
        self.idf_ = np.log((len(self.doc_len_) + 1) / df)
        return self

    def score(self, query):
        check_is_fitted(self, "counts_")
        scores = np.zeros(len(self.doc_len_))
        relative = self.doc_len_ * len(self.doc_len_) / max(self.doc_len_.sum(), 1)
        norm = self.k1 * (1 - self.b + self.b * relative)
        for term, weight in _weights(query).items():
            j = self.vocabulary_.get(term)
            if j is None:
                continue
            tf = _column(self.counts_, j)
            held = tf > 0
            gain = (self.k1 + 1) * tf[held] / (norm[held] + tf[held]) + self.delta
            scores[held] += weight * self.idf_[j] * gain
        return scores


class BM25F(_Ranker):
    """BM25 for documents with several fields, such as title and body.

    Robertson, Zaragoza and Taylor, "Simple BM25 extension to multiple weighted
    fields" (2004): the term counts of the fields are added with a weight for each
    field, and the sum is saturated once. To add one BM25 score per field instead
    would let each field saturate alone. This is the form with a length correction
    per field, from Robertson and Zaragoza, "The probabilistic relevance
    framework" (2009).

    ``fit`` takes one ``{field: terms}`` dict per document; a missing field is
    empty. ``weights`` is ``{field: weight}``, and a field that it does not name
    has weight 1. ``b`` is one number, or ``{field: b}`` with every field. The idf
    is the one of ``BM25``, which is never negative.
    """

    _estimator_tags = {"input": "fields"}

    def __init__(self, weights=None, k1=1.2, b=0.75):
        self.weights = weights
        self.k1 = k1
        self.b = b

    def fit(self, documents):
        documents = list(documents)
        fields = sorted({field for d in documents for field in d})
        self.vocabulary_ = {}
        counts = [_count_matrix([d.get(f, ()) for d in documents], self.vocabulary_)
                  for f in fields]
        shape = (len(documents), len(self.vocabulary_))
        combined, present = sp.csr_array(shape), sp.csr_array(shape)
        for field, tf in zip(fields, counts):
            tf.resize(shape)
            length = np.asarray(tf.sum(axis=1)).ravel()
            b = self.b[field] if isinstance(self.b, dict) else self.b
            norm = 1 - b + b * length / max(length.mean(), 1e-12)
            weight = (self.weights or {}).get(field, 1.0)
            scale = np.divide(weight, norm, out=np.zeros_like(norm), where=norm > 0)
            combined += sp.diags_array(scale) @ tf
            present += tf
        self.frequencies_ = combined.tocsc()
        df = np.diff(present.tocsc().indptr)
        self.idf_ = np.log((len(documents) - df + 0.5) / (df + 0.5) + 1.0)
        return self

    def score(self, query):
        check_is_fitted(self, "frequencies_")
        scores = np.zeros(self.frequencies_.shape[0])
        for term, weight in _weights(query).items():
            j = self.vocabulary_.get(term)
            if j is None:
                continue
            tf = _column(self.frequencies_, j)
            scores += weight * self.idf_[j] * np.divide(
                tf, self.k1 + tf, out=np.zeros_like(tf), where=tf > 0)
        return scores


def reciprocal_rank_fusion(rankings, k=60):
    """Join several rankings into one by rank alone (Cormack et al., 2009).

    "Reciprocal rank fusion outperforms Condorcet and individual rank learning
    methods". An item gets ``1 / (k + rank)`` from each ranking that holds it, the
    first rank being 1. Use it to join rankers whose scores have different scales,
    such as BM25 and a nearest-neighbour search over embeddings.

    Each ranking is a sequence of ids, the best first. The result is a list of
    ``(id, score)``, the best first; equal scores keep the order in which the ids
    first appear.
    """
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def rocchio(query, relevant, nonrelevant=None, alpha=1.0, beta=0.75, gamma=0.15):
    """Move a query vector towards relevant documents (Rocchio, 1971).

    "Relevance feedback in information retrieval". The new query is ``alpha``
    times the old one, plus ``beta`` times the mean relevant document, minus
    ``gamma`` times the mean non-relevant one. Use it when documents and queries
    are vectors, such as tf-idf, and some results are marked. With no marks, the
    top results can stand for the relevant ones.

    ``relevant`` and ``nonrelevant`` are rows of documents, dense or sparse, and
    either may be empty or None. Negative weights of the result become zero, as is
    usual for term weights.
    """
    def centroid(rows):
        if rows is None or (not sp.issparse(rows) and len(rows) == 0):
            return 0.0
        if not sp.issparse(rows):
            rows = np.atleast_2d(np.asarray(rows, dtype=float))
        if not rows.shape[0]:
            return 0.0
        return np.asarray(rows.mean(axis=0)).ravel()

    if sp.issparse(query):
        query = query.toarray()
    query = np.asarray(query, dtype=float).ravel()
    moved = (alpha * query + beta * centroid(relevant)
             - gamma * centroid(nonrelevant))
    return np.maximum(moved, 0.0)


def maximal_marginal_relevance(relevance, similarity, k=None, lambda_=0.5):
    """Order items so that each is relevant and unlike those before it (MMR).

    Carbonell and Goldstein, "The use of MMR, diversity-based reranking for
    reordering documents and producing summaries" (1998). Each step takes the item
    with the largest ``lambda_ * relevance - (1 - lambda_) * m``, where ``m`` is
    its largest similarity to an item already taken. Use it to remove near copies
    from search results or from the sentences of a summary.

    ``relevance`` has one value per item (its similarity to the query) and
    ``similarity`` is the square matrix between items. The first item is the most
    relevant one. Returns ``k`` indices (all of them by default); of equal items,
    the lower index comes first.
    """
    relevance = np.asarray(relevance, dtype=float)
    similarity = np.asarray(similarity, dtype=float)
    n = len(relevance)
    k = n if k is None else min(k, n)
    if k <= 0:
        return np.empty(0, dtype=int)
    order = [int(np.argmax(relevance))]
    closest = similarity[:, order[0]].copy()
    while len(order) < k:
        left = np.setdiff1d(np.arange(n), order)
        value = lambda_ * relevance[left] - (1 - lambda_) * closest[left]
        order.append(int(left[np.argmax(value)]))
        closest = np.maximum(closest, similarity[:, order[-1]])
    return np.array(order)


__all__ = ["QueryLikelihood", "rm3", "BM25Plus", "BM25F", "reciprocal_rank_fusion",
           "rocchio", "maximal_marginal_relevance"]
