"""A word is a run of letters of any script in each function of ``nupyml.text``.

Each expected word list is written by hand. The spelling corrections of
``test_spell_corrector_equals_the_full_alphabet_search`` come from Norvig's
definition, with every letter tried at every position.
"""
import itertools
import pickle
import unicodedata
from collections import Counter

import pytest

from nupyml.text import (KneserNeyLM, LexRank, SpellCorrector, TextRank, UnigramTokenizer,
                         bleu, metaphone, meteor, pmi_collocations, rake_keywords, rouge_l,
                         rouge_n, soundex, text_tiling, word_movers_distance, yake_keywords)

SENTENCES = {
    "Portuguese": ("Coração, mãe e avó: não há pão!",
                   ["coração", "mãe", "e", "avó", "não", "há", "pão"]),
    "Spanish": ("¿Mañana lloverá? El pingüino está aquí.",
                ["mañana", "lloverá", "el", "pingüino", "está", "aquí"]),
    "German": ("Die Straße heißt Müllerweg 12.", ["die", "straße", "heißt", "müllerweg"]),
    "Greek": ("Καλημέρα, ο ήλιος λάμπει.", ["καλημέρα", "ο", "ήλιος", "λάμπει"]),
    "Russian": ("Мой ёжик любит чай.", ["мой", "ёжик", "любит", "чай"]),
    "Hindi": ("हिन्दी में किताब।", ["हिन्दी", "में", "किताब"]),
    "Persian": ("او می\u200cخواهد برود", ["او", "می\u200cخواهد", "برود"]),
}
LANGUAGES = list(SENTENCES)


def words(text):
    """The words that the package sees, read from a public class."""
    return Counter(SpellCorrector().fit([text]).freq_)


@pytest.mark.parametrize("form", ["NFC", "NFD"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_words_keep_letters_of_each_script(language, form):
    text, expected = SENTENCES[language]
    expected = Counter(unicodedata.normalize("NFC", w) for w in expected)
    assert words(unicodedata.normalize(form, text)) == expected


def test_a_mark_with_no_composed_form_stays_in_its_word():
    assert words("kme̍t") == Counter(["kme̍t"])


def test_english_words_do_not_change():
    text = "Don't stop: 5 km² isn't x½y foo_bar3baz, I ❤️ rock'n'roll 1️⃣ well-known 👨‍👩‍👧 A—B"
    assert words(text) == Counter(
        ["don't", "stop", "km", "isn't", "x", "y", "foo", "bar", "baz", "i", "rock'n'roll",
         "well", "known", "a", "b"])


@pytest.mark.parametrize("language", LANGUAGES)
def test_scores_of_two_different_words_are_zero(language):
    first, second = SENTENCES[language][1][-2:]
    for score in (bleu, rouge_n, rouge_l, meteor):
        assert score(first, second) == 0
        assert score(first, first) > 0


@pytest.mark.parametrize("language", LANGUAGES)
def test_models_and_keywords_see_whole_words(language):
    text, expected = SENTENCES[language]
    expected = [unicodedata.normalize("NFC", w) for w in expected]
    assert KneserNeyLM().fit([text]).vocab_ == set(expected)
    pairs = {pair for pair, _ in pmi_collocations([text], min_count=1, top_k=50)}
    assert pairs == set(zip(expected, expected[1:]))
    assert set(" ".join(p for p, _ in rake_keywords(text, top_k=50)).split()) == set(expected)
    phrases = {p for p, _ in yake_keywords(text, ngram=1, top_k=50, stopwords=(),
                                             min_length=2, dedup=1)}
    assert phrases == {w for w in expected if len(w) > 1}
    pieces = UnigramTokenizer().fit([text]).vocab_
    assert set("".join(expected)) <= set(pieces)


def test_yake_keeps_apostrophes_and_hyphens():
    phrases = {p for p, _ in yake_keywords("Guarda-chuva d'água é a -coisa", ngram=1)}
    assert phrases == {"guarda-chuva", "d'água", "coisa"}


def test_summaries_and_segments_of_greek_text():
    sentences = ["η γάτα κοιμάται", "η γάτα τρώει", "ο ήλιος λάμπει"]
    for model in (TextRank(), LexRank()):
        scores = model.fit(sentences).scores_
        assert scores[0] == pytest.approx(scores[1]) and scores[0] > scores[2]
    animals = "γάτα σκύλος ζώο γούνα ουρά πόδι τρίχα " * 8
    money = "μετοχή αγορά τιμή χρήμα τράπεζα τόκος ομόλογο " * 8
    assert any(abs(b - 56) < 12 for b in text_tiling(animals + money, 8, 4))


def test_word_movers_distance_finds_accented_words():
    vectors = {"mãe": [0.0, 0.0], "pão": [3.0, 4.0]}
    assert word_movers_distance("mãe", "pão", vectors) == pytest.approx(5.0)
    assert word_movers_distance(unicodedata.normalize("NFD", "mãe"), "pão",
                                vectors) == pytest.approx(5.0)


@pytest.mark.parametrize("typo, word", [
    ("coraçao", "coração"), ("coracão", "coração"), ("mñana", "mañana"), ("strase", "straße"),
    ("ηλιος", "ήλιος"), ("ежик", "ёжик"), ("любтт", "любит")])
def test_spell_corrector_adds_the_letters_of_its_corpus(typo, word):
    corrector = SpellCorrector().fit(["coração mañana straße ήλιος ёжик любит"])
    assert corrector.correct(typo) == word
    assert corrector.correct(unicodedata.normalize("NFD", typo)) == word


def full_search(frequency, word):
    """Norvig's candidates with each letter of the corpus tried at each position."""
    letters = set("".join(frequency)) - {"'"}

    def edits(w):
        for i in range(len(w) + 1):
            a, b = w[:i], w[i:]
            yield a + b[1:]
            if len(b) > 1:
                yield a + b[1] + b[0] + b[2:]
            for c in letters:
                yield a + c + b
                yield a + c + b[1:]

    for candidates in ([word], edits(word), (e for d in set(edits(word)) for e in edits(d))):
        known = {w for w in candidates if w in frequency}
        if known:
            return max(frequency[w] for w in known)
    return 0


def test_spell_corrector_equals_the_full_alphabet_search():
    corpus = "abc abca cab bca caab ba a'b ab'c cc"
    # the frequencies are all different, so each word has one correction
    corrector = SpellCorrector().fit(
        [" ".join([w] * (i + 1)) for i, w in enumerate(corpus.split())])
    typos = ["".join(t) for n in range(1, 5) for t in itertools.product("abc'", repeat=n)]
    for typo in typos + ["abcabc", "xaxbc", "ccaabb"]:
        assert corrector.freq_[corrector.correct(typo)] == full_search(corrector.freq_, typo), typo


def test_spell_corrector_with_a_large_alphabet_and_a_second_fit():
    syllables = [chr(0xAC00 + i) for i in range(3000)]
    corrector = SpellCorrector().fit(["".join(syllables[i:i + 3]) for i in range(0, 3000, 3)])
    assert corrector.correct(syllables[0] + "나" + "다") == "".join(syllables[:3])
    corrector.fit(["coração"])
    assert corrector.correct("coracao") == "coração"


def test_spell_corrector_pickled_with_its_frequencies_only():
    old = SpellCorrector()
    old.__dict__ = {"freq_": Counter({"spelling": 3, "the": 5})}
    assert pickle.loads(pickle.dumps(old)).correct("speling") == "spelling"


def test_phonetic_codes_use_the_base_letter():
    # NARA Soundex of the unaccented names: Muller M460, Garcia G620, Elan E450
    assert [soundex(w) for w in ("Müller", "García", "Élan")] == ["M460", "G620", "E450"]
    assert soundex(unicodedata.normalize("NFD", "Élan")) == "E450"
    assert soundex("Strauß") == soundex("Strauss")
    assert soundex("Мир") == "0000" and metaphone("Мир") == ""
    assert metaphone("Élan") == metaphone("Elan") == "ELN"


def test_unigram_tokenizer_encodes_both_forms_alike():
    tokenizer = UnigramTokenizer(vocab_size=20).fit(["mãe mãe pão"] * 5)
    pieces = tokenizer.encode("mãe")
    assert "".join(pieces) == "mãe"
    assert tokenizer.encode(unicodedata.normalize("NFD", "mãe")) == pieces


def test_english_words_of_ascii_text():
    assert words("Don't stop: foo_bar3baz, rock'n'roll well-known A-B") == Counter(
        ["don't", "stop", "foo", "bar", "baz", "rock'n'roll", "well", "known", "a", "b"])


def test_a_variation_selector_stays_in_its_word():
    # U+E0100 is a mark (category Mn) that Japanese names use
    name = "葛\U000e0100城"
    assert words(name) == Counter([name])


def test_keywords_of_both_spellings_of_an_accent_are_equal():
    text = "Coração mãe não há pão"
    split = unicodedata.normalize("NFD", text)
    assert yake_keywords(split) == yake_keywords(text)
    assert rake_keywords(split) == rake_keywords(text)
