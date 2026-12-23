"""Ranking, fusion and relevance feedback against closed forms and worked examples."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import nupyml
from nupyml.topic import (BM25F, BM25Plus, QueryLikelihood,
                          maximal_marginal_relevance, reciprocal_rank_fusion,
                          rm3, rocchio)

DOCS = [d.split() for d in (
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs and the cat",
    "a very long document about the weather with one cat and many other words "
    "that say nothing about animals at all",
    "")]
N = len(DOCS)
AVERAGE = sum(map(len, DOCS)) / N
QUERY = ["cat", "sat", "cat", "unicorn"]
RANK_BM25_PLUS = [5.228857622140773, 3.6980460882400448, 4.015718183688729, 3.304080590449754, 2.4849066497880004]


def df(term):
    return sum(term in d for d in DOCS)


def brute_dirichlet(doc, weights, mu):
    words = [w for d in DOCS for w in d]
    return sum(q * np.log((doc.count(t) + mu * words.count(t) / len(words))
                          / (len(doc) + mu))
               for t, q in weights.items() if t in words)


@pytest.mark.parametrize("mu", [1.0, 2000.0])
def test_query_likelihood_matches_the_formula(mu):
    model = QueryLikelihood(mu=mu).fit(DOCS)
    weights = {"cat": 2, "sat": 1, "unicorn": 1}
    expected = [brute_dirichlet(d, weights, mu) for d in DOCS]
    assert np.allclose(model.score(QUERY), expected)
    assert np.allclose(model.score(weights), expected)
    assert list(model.rank(QUERY)) == list(np.argsort(-np.array(expected),
                                                      kind="stable"))


def test_bm25_plus_matches_the_formula_and_the_stored_rank_bm25_scores():
    model = BM25Plus(k1=1.2, b=0.75, delta=1.0).fit(DOCS)
    expected = []
    for doc in DOCS:
        total = 0.0
        for t in QUERY:
            tf = doc.count(t)
            if tf:
                norm = 1.2 * (0.25 + 0.75 * len(doc) / AVERAGE)
                total += np.log((N + 1) / df(t)) * (2.2 * tf / (norm + tf) + 1.0)
        expected.append(total)
    assert np.allclose(model.score(QUERY), expected)
    # rank_bm25 0.2.2 BM25Plus gives delta * idf also to a document without the
    # term; that part is removed from its scores here
    stored = np.array(RANK_BM25_PLUS)
    absent = [sum(np.log((N + 1) / df(t)) for t in QUERY if df(t) and t not in d)
              for d in DOCS]
    assert np.allclose(model.score(QUERY), stored - absent)


def test_bm25_plus_bounds_the_gain_of_a_long_document_from_below():
    docs = [["cat"] + ["x"] * 10_000] + [["dog"]] * 999
    idf = np.log(1001 / 1)
    assert BM25Plus(delta=1.0).fit(docs).score(["cat"])[0] > idf
    assert BM25Plus(delta=0.0).fit(docs).score(["cat"])[0] < 0.01 * idf


FIELDS = [{"title": ["cat", "care"], "body": "feed the cat twice".split()},
          {"title": ["dog"], "body": "walk the dog and the cat".split()},
          {"body": "weather".split()}]


def test_bm25f_matches_the_formula():
    weights, b = {"title": 3.0}, {"title": 0.5, "body": 0.75}
    model = BM25F(weights=weights, k1=1.2, b=b).fit(FIELDS)
    expected = []
    for doc in FIELDS:
        total = 0.0
        for t in ["cat", "dog", "nothing"]:
            tf = 0.0
            for field, weight in (("title", 3.0), ("body", 1.0)):
                average = sum(len(d.get(field, [])) for d in FIELDS) / 3
                norm = 1 - b[field] + b[field] * len(doc.get(field, [])) / average
                tf += weight * doc.get(field, []).count(t) / norm
            n = sum(any(t in terms for terms in d.values()) for d in FIELDS)
            if tf:
                total += np.log((3 - n + 0.5) / (n + 0.5) + 1) * tf / (1.2 + tf)
        expected.append(total)
    assert np.allclose(model.score(["cat", "dog", "nothing"]), expected)


def test_bm25f_with_one_field_ranks_as_bm25_does():
    from nupyml.topic import BM25
    fields = BM25F(k1=1.5).fit([{"body": d} for d in DOCS])
    plain = BM25(k1=1.5).fit(DOCS)
    # BM25 has the factor k1 + 1 in the numerator, which the review drops
    assert np.allclose(fields.score(QUERY) * 2.5, plain.score(QUERY))


def test_rm3_matches_a_count_by_hand():
    model = QueryLikelihood(mu=10.0).fit(DOCS)
    weights = {"cat": 1.0}
    scores = np.array([brute_dirichlet(d, weights, 10.0) for d in DOCS])
    best = np.argsort(-scores, kind="stable")[:4]
    posterior = np.exp(scores[best]) / np.exp(scores[best]).sum()
    relevance = {}
    for p, i in zip(posterior, best):
        for w in DOCS[i]:
            relevance[w] = relevance.get(w, 0.0) + p / len(DOCS[i])
    assert len(set(np.round(posterior, 6))) > 1
    top = sorted(relevance, key=relevance.get, reverse=True)[:3]
    mass = sum(relevance[w] for w in top)
    expected = {w: 0.4 * relevance[w] / mass for w in top}
    expected["cat"] = expected.get("cat", 0.0) + 0.6

    got = rm3(model, ["cat"], n_docs=4, n_terms=3, original_weight=0.6)
    assert got.keys() == expected.keys()
    assert all(np.isclose(got[w], expected[w]) for w in got)
    assert np.isclose(sum(got.values()), 1.0)
    assert rm3(model, ["unicorn"]) == {}
    assert rm3(model, ["cat"], original_weight=1.0)["cat"] == 1.0


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60)
    assert [i for i, _ in fused] == ["a", "c", "b"]
    assert np.allclose([s for _, s in fused],
                       [1 / 61 + 1 / 62, 1 / 63 + 1 / 61, 1 / 62])
    assert [i for i, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])] == ["x", "y"]
    assert reciprocal_rank_fusion([]) == []


def test_rocchio_worked_example():
    # Manning, Raghavan and Schuetze, "Introduction to Information Retrieval",
    # exercise 9.3: the query "cheap CDs cheap DVDs extremely cheap CDs", relevant
    # "CDs cheap software cheap CDs", non-relevant "cheap thrills DVDs", raw counts,
    # alpha 1, beta 0.75, gamma 0.25
    # terms: cds, cheap, dvds, extremely, software, thrills
    query = [2, 3, 1, 1, 0, 0]
    relevant = [[2, 2, 0, 0, 1, 0]]
    nonrelevant = [[0, 1, 1, 0, 0, 1]]
    expected = [3.5, 4.25, 0.75, 1.0, 0.75, 0.0]        # "thrills" was -0.25
    got = rocchio(query, relevant, nonrelevant, alpha=1, beta=0.75, gamma=0.25)
    assert np.allclose(got, expected)
    got = rocchio(sp.csr_matrix([query]), sp.csr_matrix(relevant),
                  sp.csr_matrix(nonrelevant), alpha=1, beta=0.75, gamma=0.25)
    assert np.allclose(got, expected)
    assert np.allclose(rocchio(query, [], None), query)


def test_maximal_marginal_relevance():
    relevance = [0.9, 0.85, 0.3]
    similarity = [[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert list(maximal_marginal_relevance(relevance, similarity)) == [0, 2, 1]
    assert list(maximal_marginal_relevance(relevance, similarity,
                                           lambda_=1.0)) == [0, 1, 2]
    assert list(maximal_marginal_relevance(relevance, similarity, k=1)) == [0]
    assert len(maximal_marginal_relevance([], np.zeros((0, 0)))) == 0
    # item 1 copies item 0; it must stay last also after item 2 is taken
    similarity = np.eye(4)
    similarity[0, 1] = similarity[1, 0] = 0.99
    order = maximal_marginal_relevance([0.9, 0.85, 0.3, 0.2], similarity)
    assert list(order) == [0, 2, 3, 1]


@pytest.mark.parametrize("model, documents", [
    (QueryLikelihood(), DOCS), (BM25Plus(), DOCS), (BM25F(weights={"title": 2}), FIELDS)])
def test_save_and_load(tmp_path, model, documents):
    model.fit(documents)
    path = tmp_path / "model.npz"
    nupyml.save(model, path)
    assert np.allclose(nupyml.load(path).score(QUERY), model.score(QUERY))


def test_rm3_takes_no_document_without_a_query_term():
    docs = [[f"filler{i}"] * 2 for i in range(30)]
    docs += [["tuga", "fado", "guitarra"] * 4, ["tuga", "fado", "lisboa"] * 4]
    expanded = rm3(QueryLikelihood().fit(docs), ["tuga"])
    assert expanded.keys() == {"tuga", "fado", "guitarra", "lisboa"}
    # both documents score the same, so each word has its share of one document
    assert np.isclose(expanded["tuga"], 0.5 + 0.5 / 3)
    assert np.isclose(expanded["fado"], 0.5 / 3)
    assert np.isclose(expanded["guitarra"], 0.5 / 6)


def test_rm3_normalises_the_query_and_drops_words_without_weight():
    model = QueryLikelihood().fit(DOCS)
    got = rm3(model, ["cat", "cat", "sat"], original_weight=1.0, n_terms=1000)
    assert got["cat"] == 2 / 3 and got["sat"] == 1 / 3
    assert "log" in got
    only = rm3(model, ["log"], n_terms=1000)
    assert only.keys() == set(DOCS[1]) and all(w > 0 for w in only.values())


@pytest.mark.parametrize("model", [QueryLikelihood(), BM25Plus(), BM25F()])
def test_equal_scores_keep_the_document_order(model):
    documents = [["b"], ["a"], ["a"]]
    if isinstance(model, BM25F):
        documents = [{"body": d} for d in documents]
    assert list(model.fit(documents).rank(["a"])) == [1, 2, 0]


def test_reciprocal_rank_fusion_uses_k():
    assert dict(reciprocal_rank_fusion([["a", "b"]], k=1)) == {"a": 1 / 2, "b": 1 / 3}


@pytest.mark.parametrize("lambda_", [0.0, 0.5, 1.0])
def test_maximal_marginal_relevance_with_minus_infinity(lambda_):
    with np.errstate(invalid="ignore"):
        order = maximal_marginal_relevance([1, -np.inf, -np.inf], np.eye(3),
                                           lambda_=lambda_)
    assert sorted(order) == [0, 1, 2]


@pytest.mark.parametrize("ranker", [QueryLikelihood, BM25Plus])
def test_rankers_take_a_generator_of_documents(ranker):
    scores = ranker().fit(d for d in DOCS).score(QUERY)
    assert np.allclose(scores, ranker().fit(DOCS).score(QUERY))


@pytest.mark.parametrize("ranker", [QueryLikelihood, BM25Plus, BM25F])
def test_rankers_fit_an_empty_collection_without_warnings(ranker):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert len(ranker().fit([]).score(["a"])) == 0


def test_rm3_drops_documents_without_a_query_term_before_it_takes_n_docs():
    docs = [["b"], ["a"] * 20, ["a"] + ["c"] * 100]
    assert "c" in rm3(QueryLikelihood(mu=10).fit(docs), ["a"], n_docs=2)


def test_rm3_does_not_match_a_query_term_of_weight_zero():
    model = QueryLikelihood(mu=1).fit([["a", "x"], ["b", "y"]])
    assert "y" not in rm3(model, {"a": 1, "b": 0})
