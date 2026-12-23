"""Sound distance: the IPA chart, enumeration of alignments, metric laws."""
import itertools

import numpy as np
import pytest

from nupyml.sequence import levenshtein
from nupyml.text import (ipa_segments, nearest_names, phone_distance,
                         phonetic_distance)

PHONES = "p b t d k ɡ m n ŋ f v s z ʃ ʒ x h l r ɾ ɹ j w t͡ʃ d͡ʒ i ɪ e ɛ a ɑ ɔ o u y ə ã iː tʰ".split()


@pytest.mark.parametrize("closer, farther", [
    (("p", "b"), ("p", "k")),        # voice alone, against place
    (("p", "t"), ("p", "k")),        # place along the chart
    (("t", "s"), ("t", "j")),        # manner along the chart
    (("t͡ʃ", "ʃ"), ("t", "ʒ")),
    (("s", "z"), ("s", "x")),
    (("i", "ɪ"), ("i", "a")),        # vowel height
    (("e", "ɛ"), ("e", "o")),        # backness and rounding
    (("i", "y"), ("i", "u")),
    (("a", "ɑ"), ("a", "p")),
    (("l", "ɹ"), ("l", "k")),
    (("iː", "i"), ("iː", "ɪ")),
])
def test_order_of_the_chart(closer, farther):
    assert 0 < phone_distance(*closer) < phone_distance(*farther)


def test_values_that_follow_from_the_weights():
    assert phone_distance("p", "b") == pytest.approx(0.2)
    assert phone_distance("s", "ʃ") == pytest.approx(0.1)        # next column
    assert phone_distance("i", "y") == pytest.approx(0.15)
    assert phone_distance("a", "k") == 1.0
    assert phone_distance("g", "ɡ") == 0.0
    assert phone_distance("θ", "s") == pytest.approx(0.1)
    assert phone_distance("ə", "ɘ") == pytest.approx(0.4 / 6)
    assert phone_distance("w", "ɰ") == pytest.approx(0.1)
    assert phone_distance("ɨ", "i") == pytest.approx(0.15)
    assert phone_distance("t̪", "θ") == pytest.approx(0.5)


@pytest.mark.parametrize("plain, marked", [("n", "nʲ"), ("k", "kʼ"), ("k", "kʰ"),
                                           ("k", "kʷ"), ("l", "ɫ"), ("t", "tˠ"), ("a", "aː")])
def test_one_mark_costs_a_tenth(plain, marked):
    assert phone_distance(plain, marked) == pytest.approx(0.1)


def test_no_two_symbols_of_the_chart_are_equal():
    symbols = "pbʈɖcɟkɡqɢʔmɱnɳɲŋɴʙⱱrɽʀɸβfvθðszʃʒʂʐçʝxɣχʁħʕhɦɬɮʋɹɻjɰlɭʎʟɾwʍɥɕʑɫ" \
              "iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒ"
    for a, b in itertools.combinations(symbols, 2):
        assert phone_distance(a, b) > 0, a + b


def test_phones_form_a_metric():
    D = np.array([[phone_distance(a, b) for b in PHONES] for a in PHONES])
    np.testing.assert_array_equal(np.diag(D), 0)
    np.testing.assert_allclose(D, D.T)
    assert D.max() <= 1
    assert (D[~np.eye(len(D), dtype=bool)] > 0).all()
    assert (D[:, None, :] <= D[:, :, None] + D[None, :, :] + 1e-12).all()


@pytest.mark.parametrize("text, want", [
    ("ˈkæt.əl", ["k", "æ", "t", "ə", "l"]),
    ("t͡ʃiːz", ["t͡ʃ", "iː", "z"]),
    ("ʧa", ["t͡ʃ", "a"]),
    ("tʃa", ["t", "ʃ", "a"]),
    ("sɐ̃w̃", ["s", "ɐ̃", "w̃"]),
    ("s\u00e3", ["s", "a\u0303"]),     # precomposed input comes back decomposed
    ("ça", ["ç", "a"]),
    ("", []),
])
def test_segments(text, want):
    assert ipa_segments(text) == want


@pytest.mark.parametrize("bad", ["a9", "ːa", "t͡", "ǃa", "t͡͡s"])
def test_unknown_symbols_raise(bad):
    with pytest.raises(ValueError):
        ipa_segments(bad)


def test_double_articulation_raises():
    for word in ("k͡pa", "t͡s͡ʃ"):
        with pytest.raises(ValueError, match="plosive and a fricative"):
            ipa_segments(word)
    with pytest.raises(ValueError):
        phonetic_distance("k͡pa", "ka")
    with pytest.raises(ValueError):
        phone_distance("pa", "p")


def brute(a, b, indel):
    """Every alignment, by recursion."""
    if not a or not b:
        return indel * (len(a) + len(b))
    return min(brute(a[1:], b, indel) + indel, brute(a, b[1:], indel) + indel,
               brute(a[1:], b[1:], indel) + phone_distance(a[0], b[0]))


@pytest.mark.parametrize("indel", [0.2, 0.5, 1.0])
def test_word_distance_equals_enumeration(indel):
    rng = np.random.default_rng(0)
    for _ in range(40):
        a, b = (list(rng.choice(PHONES, rng.integers(0, 5))) for _ in range(2))
        assert phonetic_distance("".join(a), "".join(b), indel) == pytest.approx(
            brute(a, b, indel))


def test_reduces_to_levenshtein():
    # consonants against vowels cost 1, so with indel 1 these words are plain strings
    words = ["".join(w) for n in range(4) for w in itertools.product("ka", repeat=n)]
    for a, b in itertools.product(words, words):
        assert phonetic_distance(a, b, indel=1.0) == levenshtein(a, b)


def test_normalize():
    assert phonetic_distance("pa", "pata", normalize=True) == pytest.approx(1.0 / 4)
    assert phonetic_distance("", "", normalize=True) == 0


def test_nearest_names():
    names = {"Peter": ["ˈpiːtə", "ˈpiːtɚ"], "Rita": "ˈriːtə", "Bob": "bɒb",
             "Maria": "məˈriːə"}
    assert [n for n, _ in nearest_names("ˈbiːtə", names, 2)] == ["Peter", "Rita"]
    assert nearest_names("pɒp", names)[0][0] == "Bob"
    assert nearest_names("ˈpiːtɚ", names)[0] == ("Peter", 0.0)
    assert [w for w, _ in nearest_names("ta", ["ka", "da", "pa"], 3)] == ["da", "pa", "ka"]
    assert nearest_names("a", [], 3) == []


def test_nearest_names_leaves_out_a_name_that_it_cannot_read():
    names = {"Peter": "ˈpiːtə", "Odd": "ɓɒb", "Bob": ["ɓɒb", "bɒb"], "No": []}
    with pytest.warns(UserWarning, match=r"\['Odd', 'Bob', 'No'\]"):
        found = nearest_names("bɒb", names, 3)
    assert [n for n, _ in found] == ["Bob", "Peter"] and found[0][1] == 0
    with pytest.raises(ValueError, match="unknown IPA symbol"):
        nearest_names("ɓa", ["ba"])
