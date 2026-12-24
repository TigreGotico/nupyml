"""Simplified Lesk, the Luhn summariser and C99 segmentation."""
import importlib

import numpy as np
import pytest

from nupyml.text import c99, luhn_scores, luhn_summary, rslp_stem, simplified_lesk
from nupyml.text.c99 import _rank_matrix

STOP = "a the of and or that it in into at on he my they up sat will can".split()


def test_lesk_on_the_textbook_example():
    # the "bank" example of Jurafsky and Martin, as given in lecture 2 of the
    # Cambridge course L98 (2021-22); sense one shares "deposits" and "mortgage"
    senses = {
        "slope": ["sloping land (especially the slope beside a body of water)",
                  "they pulled the canoe up on the bank",
                  "he sat on the bank of the river and watched the currents"],
        "institution": [
            "a financial institution that accepts deposits and channels the money "
            "into lending activities",
            "he cashed a check at the bank", "that bank holds the mortgage on my home"],
    }
    sentence = ("The bank can guarantee deposits will eventually cover future "
                "tuition costs because it invests in adjustable-rate mortgage "
                "securities")
    assert simplified_lesk(sentence, senses, STOP + ["bank"]) == "institution"
    assert simplified_lesk(sentence.split(), senses, STOP + ["bank"]) == "institution"
    assert simplified_lesk("a canoe on the river", senses, STOP) == "slope"
    assert simplified_lesk("nothing shared", senses, STOP) == "slope"
    assert simplified_lesk("x", {}) is None
    marked = {"a": "nothing", "b": "Canoes, rivers; (water)."}
    assert simplified_lesk("Water!", marked) == "b"


def test_lesk_in_portuguese():
    senses = {"móvel": "assento comprido onde se sentam várias pessoas",
              "instituição": "instituição que guarda dinheiro e concede empréstimos"}
    stop = "o a de que e se onde no ao".split()
    assert simplified_lesk("fui ao banco pedir dinheiro emprestado", senses,
                           stop) == "instituição"
    assert simplified_lesk("as pessoas sentam-se no banco do jardim", senses,
                           stop) == "móvel"


def test_luhn_cluster_score():
    # the figure of the paper: four significant words within seven give 16 / 7
    sentence = "one alfa k beta gama l m delta two three"
    other = "alfa beta gama delta"
    scores = luhn_scores([sentence, other])
    assert np.allclose(scores, [16 / 7, 4.0])
    # a gap of more than max_gap words ends a cluster
    gap = "alfa beta v w x y z gama"
    # "delta" is in one sentence only here, so it is not significant
    assert np.allclose(luhn_scores([gap, other]), [4 / 2, 9 / 3])
    assert luhn_scores([gap, other], max_gap=5)[0] == 9 / 8
    assert luhn_scores(["nothing here", ""]) == [0.0, 0.0]


def test_luhn_summary_keeps_document_order():
    sentences = ["O gato dorme.", "Hoje chove muito em Lisboa.",
                 "Os gatos caçam ratos.", "O rato foge do gato."]
    stop = ["o", "os", "do", "em"]
    summary = luhn_summary(sentences, k=2, stop_words=stop, stemmer=rslp_stem)
    # "Os gatos caçam ratos" scores 4/3; the two that score 1 tie, the first wins
    assert summary == [sentences[0], sentences[2]]
    assert luhn_summary(sentences, k=10) == sentences
    assert luhn_summary([], k=2) == []


def naive_c99(bags, m, window):
    """C99 with loops, written apart from the module."""
    words = sorted({w for b in bags for w in b})
    x = np.array([[b.count(w) for w in words] for b in bags], dtype=float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = x @ x.T
    n, half = len(bags), window // 2
    rank = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            near = [sim[a, b] for a in range(n) for b in range(n)
                    if abs(a - i) <= half and abs(b - j) <= half and (a, b) != (i, j)]
            rank[i, j] = np.mean([v < sim[i, j] for v in near])
    cuts = []

    def density(boundaries):
        edges = [0, *sorted(boundaries), n]
        blocks = [rank[a:b, a:b] for a, b in zip(edges, edges[1:])]
        return sum(b.sum() for b in blocks) / sum(b.size for b in blocks)

    for _ in range(m):
        gains = {k: density(cuts + [k]) for k in range(1, n) if k not in cuts}
        cuts.append(min(k for k, g in gains.items()
                        if g >= max(gains.values()) - 1e-12))
    return sorted(cuts)


@pytest.mark.parametrize("window", [3, 5])
def test_c99_rank_is_the_share_of_lower_neighbours(window):
    values = np.random.default_rng(3).integers(0, 4, (6, 6)).astype(float)
    half = window // 2
    for i, j in np.ndindex(6, 6):
        near = [values[a, b] for a, b in np.ndindex(6, 6)
                if abs(a - i) <= half and abs(b - j) <= half and (a, b) != (i, j)]
        expected = np.mean([v < values[i, j] for v in near])
        assert np.isclose(_rank_matrix(values, window)[i, j], expected)


@pytest.mark.parametrize("window", [3, 11])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_c99_matches_a_naive_implementation(seed, window):
    rng = np.random.default_rng(seed)
    bags = [list(rng.choice(list("abcdefghij"), rng.integers(2, 7)))
            for _ in range(14)]
    for m in (1, 3, 6):
        assert c99(bags, n_segments=m + 1, window=window) == naive_c99(bags, m, window)


TOPICS = [["gato", "rato", "miau", "bigode", "leite", "novelo"],
          ["barco", "vela", "mar", "porto", "onda", "âncora"],
          ["pão", "forno", "farinha", "massa", "fermento", "sal"]]


def test_c99_finds_the_topics_and_their_number():
    rng = np.random.default_rng(0)
    sentences = [" ".join(rng.choice(topic, 5)) for topic in TOPICS for _ in range(10)]
    assert c99(sentences, n_segments=3) == [10, 20]
    assert c99(sentences) == [10, 20]


def test_c99_edge_cases():
    assert c99([]) == []
    assert c99(["um só"]) == []
    assert c99(["a b", "a b"]) == []
    assert c99(["", "", ""]) == []
    assert c99(["a", "b", "c"], n_segments=1) == []
    assert len(c99(["a", "b", "c"], n_segments=9)) == 2


def mixed_topics(seed, n_topics, common):
    """Ten sentences of eight words for each topic; ``common`` words of each are
    from a list that all topics share."""
    rng = np.random.default_rng(seed)
    shared = [f"common{i}" for i in range(20)]
    return [[*rng.choice(shared, common),
             *rng.choice([f"t{t}w{i}" for i in range(20)], 8 - common)]
            for t in range(n_topics) for _ in range(10)]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n_topics", [2, 3, 5])
def test_c99_finds_the_number_of_topics_with_common_words(n_topics, seed):
    assert len(c99(mixed_topics(seed, n_topics, common=2))) == n_topics - 1


def test_c99_without_a_shared_word_cuts_everywhere():
    assert c99([f"word{chr(97 + i)}" for i in range(10)]) == list(range(1, 10))


def test_c99_uses_stop_words_and_stemmer():
    topics = [["rat", "cat", "milk"], ["sail", "sea", "port"]]
    bags = [list(topics[i // 4]) for i in range(8)]
    assert c99(bags, n_segments=2) == [4]
    # with every word removed, or every word the same, all cuts are equal
    every = [w.upper() for w in topics[0] + topics[1]]
    assert c99(bags, n_segments=2, stop_words=every) == [1]
    assert c99(bags, n_segments=2, stemmer=lambda w: "x") == [1]


def test_lesk_counts_shared_words_and_ignores_the_case_of_stop_words():
    senses = {"short": "river", "long": "river water boat a b c d e f g h i"}
    assert simplified_lesk("river water boat", senses) == "long"
    senses = {"a": "the", "b": "moon"}
    assert simplified_lesk("the moon", senses, stop_words=["The"]) == "b"
    assert simplified_lesk("the moon", {"a": "the moon", "b": "moon the"},
                           stop_words=["The"]) == "a"


def test_luhn_min_count():
    sentences = ["alfa beta alfa beta", "alfa"]
    assert luhn_scores(sentences) == [4.0, 1.0]
    assert luhn_scores(sentences, min_count=3) == [2 ** 2 / 3, 1.0]


def test_c99_smooths_the_gains_before_it_counts_the_boundaries():
    densities = np.cumsum([0, 9, 8, 7, 0, 0, 0, 0, 0, 0, 5, 0, 0])
    module = importlib.import_module("nupyml.text.c99")
    assert module._n_boundaries(densities, 1.2) == 2            # 3 without smoothing
