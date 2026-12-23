"""Kneser-Ney smoothing of each order against NLTK, a hand computation and sums.

The constants come from ``nltk.lm.KneserNeyInterpolated`` (nltk 3.10.4), fitted on the
n-grams of each order that end at a token of the sentence or at its end mark.
"""
import pickle
from collections import Counter, defaultdict

import pytest

from nupyml.text import KneserNeyLM
from nupyml.topic import NGramLanguageModel

CORPUS = [s.split() for s in ("a b a c", "a b d", "c a b a", "b d d")]

NLTK = [
    (3, 0.75, "b", "<s> a", 0.77734375),
    (3, 0.75, "d", "a b", 0.3333333333333333),
    (3, 0.75, "a", "a b", 0.5208333333333334),
    (3, 0.75, "c", "a b", 0.041666666666666664),
    (3, 0.75, "a", "d a", 0.140625),
    (3, 0.75, "</s>", "b d", 0.53125),
    (3, 0.75, "b", "c d", 0.08333333333333333),
    (3, 0.75, "a", "<s> <s>", 0.46484375),
    (4, 0.5, "c", "a b a", 0.421875),
    (4, 0.5, "d", "<s> a b", 0.42592592592592593),
    (4, 0.5, "a", "c a b", 0.7916666666666667),
    (4, 0.5, "b", "d c a", 0.71875),
    (2, 0.75, "a", "b", 0.40625),
    (2, 0.75, "c", "d", 0.08333333333333333),
]


@pytest.mark.parametrize("n, discount, word, context, expected", NLTK)
def test_probabilities_equal_nltk(n, discount, word, context, expected):
    lm = NGramLanguageModel(n=n, discount=discount).fit(CORPUS)
    assert lm.prob(word, context.split()) == pytest.approx(expected, abs=1e-14)


def test_trigram_by_hand():
    # b follows "<s> a" 2 times out of 2, and is its only follower
    # before "a b" stand <s> and c; before "a c" b; before "a </s>" b: 2 of 4, 3 followers
    # b follows 2 of the 12 different bigrams: "a b" and "<s> b"
    unigram = 2 / 12
    bigram = (2 - 0.75) / 4 + 0.75 * 3 / 4 * unigram
    trigram = (2 - 0.75) / 2 + 0.75 * 1 / 2 * bigram
    lm = NGramLanguageModel(n=3, discount=0.75).fit(CORPUS)
    assert lm.prob("b", ["<s>", "a"]) == pytest.approx(trigram, abs=1e-14)


def test_unigram_mixes_with_the_uniform_distribution():
    # a 5, b 4, c 2, d 3 and </s> 4 make 18 tokens of 5 types
    lm = NGramLanguageModel(n=1, discount=0.5).fit(CORPUS)
    assert lm.prob("a", []) == pytest.approx((5 - 0.5) / 18 + 0.5 * 5 / 18 / 5)
    assert lm.prob("new", []) == pytest.approx(0.5 * 5 / 18 / 5)


@pytest.mark.parametrize("smoothing", ["kneser_ney", "add_k"])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_each_context_has_a_distribution(n, smoothing):
    lm = NGramLanguageModel(n=n, smoothing=smoothing).fit(CORPUS)
    for context in list(lm.ngrams_) + [("d",) * (n - 1), ("new",) * (n - 1)]:
        assert sum(lm.prob(w, context) for w in lm.vocab_) == pytest.approx(1, abs=1e-12)


def test_smoothing_can_change_after_the_fit():
    lm = NGramLanguageModel(n=3, smoothing="add_k").fit(CORPUS)
    lm.smoothing = "kneser_ney"
    assert lm.prob("b", ["<s>", "a"]) == pytest.approx(0.77734375)


def test_a_second_fit_replaces_the_counts():
    lm = NGramLanguageModel(n=2).fit([["x", "y"]])
    lm.prob("y", ["x"])
    assert lm.fit(CORPUS).prob("a", ["b"]) == pytest.approx(0.40625)


def test_an_unknown_smoothing_is_an_error():
    with pytest.raises(ValueError, match="add_k"):
        NGramLanguageModel(smoothing="laplace").fit(CORPUS)


def test_generated_words_never_include_the_start_mark():
    text = NGramLanguageModel(n=3).fit(CORPUS).generate(max_len=30, random_state=0)
    assert set(text) <= set("abcd")


def test_sentence_model_has_a_distribution_after_a_last_word():
    # "mat" is followed by "is" once, and ends a sentence twice
    lm = KneserNeyLM().fit(["the cat sat on the mat", "the mat is on the mat"])
    for word in lm.vocab_:
        assert sum(lm.prob(word, w) for w in lm.vocab_) == pytest.approx(1, abs=1e-8)
    # bigram types: the-cat cat-sat sat-on on-the the-mat mat-is is-on
    assert lm.prob("mat", "is") == pytest.approx(0.25 + 0.75 * 1 / 7)


def test_models_saved_with_the_counts_only():
    """The state of a file from a version that kept no tables."""
    old = NGramLanguageModel(n=2)
    old.fit(CORPUS)
    old.__dict__.update(_cont=Counter(), _total_bigrams=12)
    assert pickle.loads(pickle.dumps(old)).prob("a", ["b"]) == pytest.approx(0.40625)
    sentences = KneserNeyLM()
    sentences.__dict__.update(
        bigrams_=defaultdict(Counter, {"a": Counter(b=2), "b": Counter(a=1, d=1)}),
        unigrams_=Counter(a=3, b=2, d=1), vocab_={"a", "b", "d"}, n_bigram_types_=3)
    loaded = pickle.loads(pickle.dumps(sentences))
    assert loaded.prob("b", "a") == pytest.approx(0.25 / 2 + 0.75 * 2 / 2 / 3)


def test_an_unknown_word_backs_off_to_the_uniform_distribution():
    lm = NGramLanguageModel(n=2, discount=0.75).fit(CORPUS)      # 6 words with the two marks
    assert lm.prob("new", ["other"]) == pytest.approx(1 / 6)
    assert lm.prob("new", ["d"]) == pytest.approx(0.75 * 2 / 3 / 6)      # d: </s> 2, d 1


def test_a_second_fit_of_the_sentence_model_replaces_the_counts():
    lm = KneserNeyLM().fit(["x y"])
    lm.prob("x", "y")
    assert lm.fit(["a b a d", "a b"]).prob("a", "b") == pytest.approx(1.25 / 3 + 0.75 * 2 / 3 / 3)
