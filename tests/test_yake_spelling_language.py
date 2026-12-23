"""YAKE, the noisy channel and the rank profiles against the published methods."""
import pickle
from collections import Counter

import pytest

import nupyml
from nupyml.text import (LanguageDetector, SpellCorrector, langid, spell_corrector, yake,
                         yake_keywords)

ENGLISH = (
    "Machine learning is a field of research, and it studies software that improves with data. "
    "The theory of machine learning comes from Alan Turing and from Arthur Samuel. "
    "A program of Samuel played checkers in 1959 at IBM. "
    "Today, machine learning drives the search engine of Google (and speech recognition). "
    "Speech recognition at IBM began in 1961! Is the theory of learning complete?")
PORTUGUESE = (
    "A cidade de Lisboa fica na foz do rio Tejo. O rio Tejo nasce em Espanha e corre para "
    "Lisboa. A foz do rio Tejo, larga e calma, abriga o porto de Lisboa.")


@pytest.mark.parametrize("text, stopwords, options, expected", [
    (ENGLISH, "is of and it that with the from in at to an by for", {}, {
        "field of research": 0.03922874, "improves with data": 0.03922874,
        "studies software": 0.05084057, "software that improves": 0.05084057,
        "alan turing": 0.05985699, "machine learning": 0.06546005, "arthur samuel": 0.0707564,
        "machine": 0.11683155}),
    (ENGLISH, "is of and it that with the from in at to an by for",
     dict(ngram=2, window=2, dedup=0.6), {
        "studies software": 0.05084057, "alan turing": 0.05985699, "arthur samuel": 0.0707564,
        "machine learning": 0.07679865, "learning": 0.11708117, "machine": 0.13327897,
        "samuel": 0.13903088, "ibm": 0.16543589}),
    ("NASA of ESA. NASA, ESA, NASA, ESA", "of", dict(dedup=1), {
        "nasa": 0.05216073, "esa": 0.05216073, "nasa of esa": 0.13482797}),
    (PORTUGUESE, "a de na do o em e para", dict(ngram=4, dedup=1), {
        "rio tejo": 0.0323043, "cidade de lisboa fica": 0.03519763,
        "foz do rio tejo": 0.04371839, "tejo nasce em espanha": 0.04953809,
        "rio tejo nasce": 0.07138051, "lisboa fica": 0.07671274, "tejo": 0.08039017,
        "lisboa fica na foz": 0.08231059}),
])
def test_yake_scores_equal_the_authors_package(text, stopwords, options, expected):
    """``yake`` 0.7.3: ``KeywordExtractor(dedup_func="levs", stopwords=...)``."""
    got = yake_keywords(text, top_k=8, stopwords=stopwords.split(), **options)
    assert dict(got) == pytest.approx(expected, abs=1e-7)
    assert [score for _, score in got] == sorted(score for _, score in got)


def test_yake_phrases_do_not_cross_stopwords_numbers_or_punctuation():
    phrases = {p for p, _ in yake_keywords(
        "The red house, blue garden 42 trees of wood. Green 3rd river", top_k=99, dedup=1)}
    assert phrases == {"red", "house", "red house", "blue", "garden", "blue garden", "trees",
                       "wood", "trees of wood", "green", "river"}


def test_yake_short_words_and_empty_text():
    assert yake_keywords("Go up. Go on") == yake_keywords("") == []
    assert {p for p, _ in yake_keywords("机器 学习", min_length=1)} == {"机器", "学习", "机器 学习"}


def test_yake_drops_a_phrase_with_two_loose_stopwords():
    """The authors' package gives it -8.9, and so the first place."""
    text = "NASA of the USA met. NASA, the ESA of peace. USA, the sea"
    scores = dict(yake_keywords(text, top_k=99, ngram=4, dedup=1))
    assert "nasa of the usa" not in scores and min(scores.values()) > 0


def test_yake_scores_stay_positive_with_a_wide_window():
    """With ``window=3``, "and" occurs near "men" more often than "men" itself occurs."""
    text = "Bread and men and women and children"
    scores = dict(yake_keywords(text, top_k=99, window=3, dedup=1))
    assert "men and women" in scores and min(scores.values()) > 0


@pytest.mark.parametrize("typographic, ascii_text, phrase", [
    ("The city’s mayor isn’t here", "The city's mayor isn't here", "city's mayor"),
    ("Le droit à l’éducation", "Le droit à l'éducation", "droit à l'éducation"),
    ("The well‐known mayor", "The well-known mayor", "well-known mayor"),
    ("The well\u2011known mayor", "The well-known mayor", "well-known mayor"),
])
def test_yake_reads_typographic_marks_as_ascii(typographic, ascii_text, phrase):
    got = yake_keywords(typographic, top_k=99, dedup=1)
    assert got == yake_keywords(ascii_text, top_k=99, dedup=1)
    assert phrase in dict(got)


def test_yake_takes_marks_around_a_word_for_quotation_marks():
    phrases = {p for p, _ in yake_keywords("the ’deposit’ pre- dogs' rock''n''roll", dedup=1)}
    assert phrases == {"deposit", "pre", "dogs", "rock''n''roll"}
    assert "l'eau" not in {p for p, _ in yake_keywords("l’eau", stopwords=["l’eau"])}


@pytest.mark.parametrize("text, same", [
    ("红车。蓝车！红车？黑车", "红车. 蓝车! 红车? 黑车"),
    ("The red car\n\nThe blue car", "The red car. The blue car"),
    ("Red car 3.5 blue car", "Red car 355 blue car")])
def test_yake_sentence_ends_and_decimal_numbers(text, same):
    scores = yake_keywords(text, min_length=2)
    assert scores == yake_keywords(same, min_length=2) and len(scores) > 2


def test_yake_keeps_a_phrase_that_is_exactly_as_similar_as_the_limit():
    assert not yake._similar("abcdefghij", "abcdefgxyz", 0.7)
    assert yake._similar("abcdefghij", "abcdefghyz", 0.7)
    assert not yake._similar("abcdefg", "abcdefghij", 0.7)


ACRESS = {
    # word: (count in 44 million words, {error: probability}), Kernighan et al., table 3
    "actress": (1343, {("delete", "ct", ""): 55 / 470_000}),
    "cress": (0, {("insert", "^", "a"): 46 / 32_000_000}),
    "caress": (4, {("swap", "ca", ""): .95 / 580_000}),
    "access": (2280, {("replace", "c", "r"): .98 / 4_700_000}),
    "across": (8436, {("replace", "o", "e"): 93 / 10_000_000}),
    "acres": (2879, {("insert", "e", "s"): 417 / 13_000_000,
                     ("insert", "s", "s"): 205 / 6_000_000}),
}


def test_the_channel_gives_the_posteriors_of_the_paper():
    """The paper gives 45 % to acres (both ways), 37 % to actress and 18 % to across."""
    scores = {word: (count + .5) * spell_corrector._channel(word, "acress", 1, errors.__getitem__)
              for word, (count, errors) in ACRESS.items()}
    share = {word: round(100 * score / sum(scores.values())) for word, score in scores.items()}
    assert share == {"acres": 45, "actress": 37, "across": 18, "access": 0, "caress": 0,
                     "cress": 0}


def test_the_ways_are_all_strings_one_error_away():
    word, letters = "abca", "abcd"
    typed = Counter()
    for i in range(len(word) + 1):
        typed.update(word[:i] + c + word[i:] for c in letters)
        typed.update(word[:i] + c + word[i + 1:] for c in letters if i < 4 and c != word[i])
        if i < 4:
            typed[word[:i] + word[i + 1:]] += 1
        if i < 3:
            typed[word[:i] + word[i + 1] + word[i] + word[i + 2:]] += 1
    ways = spell_corrector._ways
    assert {t: len(list(ways(word, t, 1))) for t in typed} == typed
    assert not list(ways(word, "dddd", 1)) and not list(ways(word, word, 1))


def test_learned_errors_change_the_choice(tmp_path):
    corpus = ["cat"] * 10 + ["cut"] * 8 + ["bit but"]
    assert SpellCorrector().fit(corpus).correct("cit") == "cat"
    learned = SpellCorrector().fit(corpus, [("bit", "but")] * 5)
    assert learned.errors_ == {("replace", "u", "i"): 5}
    assert learned.correct("cit") == "cut"
    assert learned.correct("bit") == "bit"                    # a known word stays
    assert pickle.loads(pickle.dumps(learned)).correct("cit") == "cut"
    nupyml.save(learned, tmp_path / "corrector.npz")
    assert nupyml.load(tmp_path / "corrector.npz").correct("cit") == "cut"


def test_the_learned_choice_uses_the_frequency():
    model = SpellCorrector().fit(["car " * 9 + "cat " + "tot " * 4],
                                 [("cas", "cat"), ("cas", "cat"), ("cas", "car")])
    assert model.correct("cas") == "car"


@pytest.mark.parametrize("pair, errors", [
    (("acress", "acres"), {("insert", "e", "s"): .5, ("insert", "s", "s"): .5}),
    (("plzmet", "planet"), {("replace", "a", "z"): 1, ("replace", "n", "m"): 1}),
    (("axyb", "ab"), {("insert", "a", "x"): 1, ("insert", "a", "y"): 1}),
    (("same", "same"), {}), (("abcxyz", "abc"), {})])
def test_what_a_pair_teaches(pair, errors):
    assert SpellCorrector().fit(["a"], [pair]).errors_ == errors


def test_each_fit_starts_anew():
    pairs = [("bit", "but")] * 5
    model = SpellCorrector().fit(["cat"] * 10 + ["cut"] * 8, pairs)
    assert model.correct("cit") == "cut"
    fresh = SpellCorrector().fit(["ab ab b"], pairs)
    model.fit(["ab ab b"], pairs)
    assert model.freq_ == fresh.freq_ and model.errors_ == fresh.errors_
    error = "delete", "ab", ""
    assert model._rates()(error) == fresh._rates()(error)
    model.fit(["cat"] * 10 + ["cut"] * 8)
    assert model.errors_ is None and model.correct("cit") == "cat"


def test_the_rate_of_an_error():
    """The corpus "ab ab b" has 8 letters (3 starts) in an alphabet of 2, and 5 pairs."""
    rate = SpellCorrector().fit(["ab ab b"], [("b", "ab")])._rates()
    assert rate(("delete", "^a", "")) == pytest.approx(2 / (2 + 5 / 2))
    assert rate(("delete", "ab", "")) == pytest.approx(1 / (2 + 5 / 2))
    assert rate(("insert", "b", "a")) == pytest.approx(1 / (3 + 8 * 2))


def test_two_errors_and_ties():
    corrector = SpellCorrector().fit(["planet"] * 3 + ["plants"], [("plznet", "planet")])
    assert corrector.correct("plzmet") == "planet"
    # the order of a set of strings differs between runs of Python
    assert SpellCorrector().fit(["bat cat hat mat rat"]).correct("xat") == "bat"


def test_out_of_place_distance_of_the_paper():
    """Figure 3 of Cavnar and Trenkle: 0 + 3 + 0 + 2 + 1, and the maximum for ED."""
    category = {g: i for i, g in enumerate(["TH", "ER", "ON", "LE", "ING", "AND"])}
    document = {g: i for i, g in enumerate(["TH", "ING", "ON", "ER", "AND", "ED"])}
    assert langid._out_of_place(document, category) == 6 + 300


def test_the_ngrams_of_the_paper():
    """The bi-, tri- and quad-grams that the paper lists for the word TEXT."""
    grams = {"_t", "te", "ex", "xt", "t_", "_te", "tex", "ext", "xt_", "t__",
             "_tex", "text", "ext_", "xt__", "t___", "t", "e", "x"}
    ranks = LanguageDetector(4, "rank")._ranks(["Text"])
    assert {g.replace(" ", "_") for g in ranks} == grams
    assert ranks["t"] == 0                                    # it occurs twice
    assert LanguageDetector(1, "rank")._ranks(["ba"]) == {"a": 0, "b": 1}


def test_rank_profiles_identify_a_language(tmp_path):
    spanish = "la ciudad de Lisboa está en la desembocadura del río Tajo y tiene un puerto"
    texts = [ENGLISH, PORTUGUESE, spanish]
    detector = LanguageDetector(5, "rank").fit(texts, ["en", "pt", "es"])
    assert max(map(len, detector.profiles_.values())) == 300
    questions = ["the theory of programs", "o porto da cidade", "el puerto del río"]
    assert detector.predict(questions) == ["en", "pt", "es"]
    assert detector.predict(questions[0]) == "en"
    nupyml.save(detector, tmp_path / "detector.npz")
    assert nupyml.load(tmp_path / "detector.npz").predict(questions) == ["en", "pt", "es"]


def test_a_detector_saved_before_the_method_existed():
    old = LanguageDetector().fit([ENGLISH, PORTUGUESE], ["en", "pt"])
    del old.__dict__["method"]
    assert old.get_params() == {"n": 3, "method": "bayes"}
    assert old.predict("o rio e a cidade") == "pt"
    with pytest.raises(ValueError, match="rank"):
        LanguageDetector(method="cavnar").fit(["a"], ["en"])
