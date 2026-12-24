"""HeLI against scores computed by hand from the equations of the paper."""
from math import log10

import numpy as np
import pytest

import nupyml
from nupyml.text import HeLI

# language "x": words ab, ab, cd.  language "y": ab, ef
TEXTS, LABELS = ["ab ab", "cd", "ab, ef!"], ["x", "x", "y"]
P = 6.6


@pytest.fixture
def model():
    return HeLI(n_max=3).fit(TEXTS, LABELS)


def test_a_known_word_is_scored_by_its_frequency(model):
    np.testing.assert_allclose(model.scores("ab"), [[-log10(2 / 3), -log10(1 / 2)]])
    np.testing.assert_allclose(model.scores("cd"), [[-log10(1 / 3), P]])


def test_the_text_has_the_mean_of_its_words(model):
    np.testing.assert_allclose(model.scores("ab cd"),
                               [[(-log10(2 / 3) - log10(1 / 3)) / 2,
                                 (-log10(1 / 2) + P) / 2]])


def test_an_unknown_word_backs_off(model):
    # " abz " has the trigrams " ab", "abz", "bz ": only " ab" is known.
    # Trigrams of x: " ab" and "ab " twice, " cd" and "cd " once, total 6.
    # Trigrams of y: " ab", "ab ", " ef", "ef ", total 4.
    np.testing.assert_allclose(model.scores("abz"), [[-log10(2 / 6), -log10(1 / 4)]])
    # "ez": no trigram (" ez", "ez "); the bigram " e" is in y alone (of 6 in y)
    np.testing.assert_allclose(model.scores("ez"), [[P, -log10(1 / 6)]])
    # "zb": no trigram; bigram "b " is in both: x 2 of 9, y 1 of 6
    np.testing.assert_allclose(model.scores("zb"), [[-log10(2 / 9), -log10(1 / 6)]])
    # "zzz": only the space is known: 6 of 12 characters in x, 4 of 8 in y
    np.testing.assert_allclose(model.scores("zzz"), [[-log10(1 / 2)] * 2])


def test_cut_off_keeps_the_most_common_features():
    model = HeLI(n_max=1, cut_off=1).fit(TEXTS, LABELS)
    # x keeps "ab"; y keeps "ab", the first of two equal counts
    np.testing.assert_allclose(model.scores("ab"), [[0.0, 0.0]])
    assert set(model.word_index_) == {"ab"}


PT = ["liga a luz da cozinha por favor", "toca uma música do artista na sala",
      "qual é o tempo para amanhã", "apaga a luz do quarto", "quero ouvir o disco"]
EN = ["play the dark side of the moon", "turn on the light in the kitchen",
      "what is the weather for tomorrow", "the night of the living dead"]


@pytest.fixture
def two_languages():
    return HeLI().fit(PT + EN, ["pt"] * len(PT) + ["en"] * len(EN))


def test_finds_an_english_title_inside_a_portuguese_command(two_languages):
    text = "Toca The Dark Side of the Moon na sala, por favor"
    assert two_languages.spans(text) == [("Toca", "pt"),
                                         ("The Dark Side of the Moon", "en"),
                                         ("na sala, por favor", "pt")]
    assert [language for _, language in two_languages.label_words(text)] == \
        ["pt"] + ["en"] * 6 + ["pt"] * 4


def test_switch_penalty_is_the_minimum_over_all_label_sequences(two_languages):
    from itertools import product
    text = "liga the moon na luz of tempo"
    scores = np.array([two_languages.scores(w)[0] for w in text.split()])
    for switch in (0.0, 0.5, 2.0, 100.0):
        two_languages.set_params(switch_penalty=switch)
        best = min(product(range(2), repeat=len(scores)),
                   key=lambda p: scores[np.arange(len(p)), p].sum()
                   + switch * sum(a != b for a, b in zip(p, p[1:])))
        got = [lang for _, lang in two_languages.label_words(text)]
        assert got == [["en", "pt"][j] for j in best]


def test_predict_case_and_save(two_languages, tmp_path):
    texts = ["APAGA A LUZ DA SALA", "the light of the moon"]
    assert list(two_languages.predict(texts)) == ["pt", "en"]
    assert two_languages.predict(texts[1]) == "en"
    nupyml.save(two_languages, tmp_path / "heli.npz")
    loaded = nupyml.load(tmp_path / "heli.npz")
    np.testing.assert_array_equal(loaded.scores(texts), two_languages.scores(texts))


def test_edges(model):
    assert model.predict("123 !") == "x"
    assert model.label_words("") == [] and model.spans("12") == []
    assert model.scores([]).shape == (0, 2)
    assert HeLI().fit(["one"], ["en"]).predict("two") == "en"
    with pytest.raises(ValueError, match="same length"):
        HeLI().fit(["a"], ["x", "y"])
    with pytest.raises(ValueError, match="at least one"):
        HeLI().fit([], [])


def test_case_does_not_count_and_labels_may_be_objects(model):
    np.testing.assert_array_equal(model.scores("AB Cdx"), model.scores("ab cdx"))
    assert model.label_words("AB") == [("ab", "x")]
    objects = HeLI(n_max=3).fit(TEXTS, np.array(LABELS, dtype=object))
    assert objects.label_words("CD ef") == [("cd", "x"), ("ef", "y")]
    assert objects.spans("CD ef") == [("CD", "x"), ("ef", "y")]
    with pytest.raises(RuntimeError, match="not fitted"):
        HeLI().predict("ab")
