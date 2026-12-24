"""Modified Kneser-Ney smoothing against KenLM, a hand computation and sums.

The KenLM constants come from ``lmplz`` of KenLM at commit 38cf695, built from
source: the discounts it prints and the probabilities of its ARPA file. In
single precision they hold to about six digits. No text here meets the one case
where KenLM counts an n-gram differently: see ``ModifiedKneserNeyLM``.
"""
import numpy as np
import pytest

import nupyml
from nupyml.text import ModifiedKneserNeyLM
from nupyml.utils.estimator_checks import check_estimator

# 30 sentences: each order has closed-form discounts
TEXT = [s.split() for s in (
    "a b . c . k a b c c . a d c a . a b . a . a f e c e c . e d b b h i . h . "
    "a e f j h j . a f h a . a e a b . a a a h e a . e a a a a b . a a a a a b . "
    "d e a h a . a e . a a f b i . a . a . b a e c a d . a b d c . e e l a . a i e . "
    "h l a l b . d h a b i . e g a . k . a . h e a a d b").split(" . ")]

# 4 sentences: the unigrams have no closed form, a bigram discount reaches its limit
SMALL = [s.split() for s in ("a b a c", "a b d", "c a b a", "b d d")]

TRIGRAM = [
    ("<s> a", "</s>", 0.2622235363536443),
    ("a a", "d", 0.04663005202545871),
    ("b b", "h", 0.2201747439717208),
    ("e d", "b", 0.27944169054556),
    ("<s>", "a", 0.5477131525292778),
    ("<s> a", "b", 0.16588445871278326),
    ("a b", "a", 0.07054346697916102),       # from here on, some are not in the text
    ("a a", "</s>", 0.10976153197883806),
    ("a", "a", 0.11471832572776776),
    ("", "a", 0.14164649744522764),
    ("c a", "k", 0.016901470043532322),
    ("a b", "l", 0.01311446474644426),
    ("zz a", "b", 0.16981087507271717),      # an unknown word far back
    ("a zz", "b", 0.09079902811692712),      # and just before
    ("a b", "zz", 0.009405322029909555),     # and as the word
]

BIGRAM = [
    ("<s>", "a", 0.22204861057147862),
    ("a", "b", 0.13111111175511228),
    ("b", "d", 0.22499999061683568),
    ("d", "d", 0.295370385625202),
    ("d", "a", 0.14699074464077874),
    ("", "b", 0.16666668600210557),
    ("", "zz", 0.08333334216904834),
    ("a", "zz", 0.06555556427988132),
    ("c", "</s>", 0.3638889350660175),
]


@pytest.fixture(scope="module")
def trigram():
    return ModifiedKneserNeyLM(n=3, fallback_discounts=None).fit(TEXT)


def test_discounts_equal_kenlm(trigram):
    expected = [[0, 0.333333, 1, 2.33333],
                [0, 0.566667, 1.21538, 1.86667],
                [0, 0.863636, 0.704545, 1.84848]]
    np.testing.assert_allclose(trigram.discounts_, expected, rtol=5e-6)
    assert trigram.fallback_orders_ == []


@pytest.mark.parametrize("context, word, expected", TRIGRAM)
def test_probabilities_equal_kenlm(trigram, context, word, expected):
    assert trigram.prob(word, context.split()) == pytest.approx(expected, rel=2e-6)


def test_fallback_orders_equal_kenlm():
    lm = ModifiedKneserNeyLM(n=2).fit(SMALL)
    assert lm.fallback_orders_ == [1]
    np.testing.assert_allclose(lm.discounts_,
                               [[0, 0.5, 1, 1.5], [0, 0.466667, 1.65, 3]], rtol=5e-6)
    for context, word, expected in BIGRAM:
        assert lm.prob(word, context.split()) == pytest.approx(expected, rel=2e-6)


def test_unigram_model_by_hand():
    # a 4, b 3, c 2, d 2, e f g </s> 1: the counts of counts are 4, 2, 1, 1,
    # so Y = 4 / 8 and D = 1 - 2 Y 2/4, 2 - 3 Y 1/2, 3 - 4 Y 1/1
    lm = ModifiedKneserNeyLM(n=1).fit(["a a a a b b b c c d d e f g".split()])
    np.testing.assert_allclose(lm.discounts_, [[0, 0.5, 1.25, 1.0]])
    freed = (4 * 0.5 + 2 * 1.25 + 2 * 1.0) / 15
    assert lm.prob("a") == pytest.approx((4 - 1.0) / 15 + freed / 9)     # 7 words, </s>, <unk>
    assert lm.prob("c", ["a"]) == pytest.approx((2 - 1.25) / 15 + freed / 9)
    assert lm.prob("new") == pytest.approx(freed / 9)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("text", [TEXT, SMALL, [[]], [["x"]], [["y", "y"], ["y", "y"]]],
                         ids=["text", "small", "empty", "one", "constant"])
def test_each_context_has_a_distribution(n, text):
    lm = ModifiedKneserNeyLM(n=n).fit(text)
    contexts = [c for table in lm.contexts_ for c in table] + [("new",) * n, ("</s>",)]
    for context in contexts:
        assert sum(lm.prob(w, context) for w in lm.vocab_) == pytest.approx(1, abs=1e-12)
    assert lm.prob("<s>", ["<s>"]) == 0


def test_perplexity_and_log_prob_from_the_kenlm_file():
    # log10 of "<s> a" and "a </s>" in the ARPA file of the bigram model of SMALL
    log10 = -0.65355194 - 0.56774354
    lm = ModifiedKneserNeyLM(n=2).fit(SMALL)
    assert lm.log_prob(["a"]) == pytest.approx(log10 * np.log(10), rel=1e-6)
    assert lm.perplexity([["a"]]) == pytest.approx(10 ** (-log10 / 2), rel=1e-6)
    assert lm.perplexity([["a"], ["a"]]) == pytest.approx(10 ** (-log10 / 2), rel=1e-6)


def test_log_prob_cuts_the_context_to_the_order(trigram):
    # "<s> a b": the two listed values, then the end after "a b" alone
    expected = (np.log(0.5477131525292778) + np.log(0.16588445871278326)
                + np.log(trigram.prob("</s>", ["a", "b"])))
    assert trigram.log_prob(["a", "b"]) == pytest.approx(expected, rel=1e-6)
    assert trigram.prob("a", ["d", "d", "a", "b"]) == trigram.prob("a", ["a", "b"])


def test_a_text_with_no_closed_form_is_an_error_without_fallback():
    with pytest.raises(ValueError, match="order 1 give no discounts"):
        ModifiedKneserNeyLM(n=2, fallback_discounts=None).fit(SMALL)


def test_a_negative_discount_takes_the_fallback():
    # counts of counts 1 (</s>), 1 (b), 5 (c to g), so D2 = 2 - 3 / 3 * 5 < 0
    # KenLM gives the fallback to the three discounts of the order, and log10 P(b) = -0.9279136
    words = "b b c c c d d d e e e f f f g g g".split()
    lm = ModifiedKneserNeyLM(n=1).fit([words])
    assert lm.fallback_orders_ == [1]
    np.testing.assert_allclose(lm.discounts_, [[0, 0.5, 1.0, 1.5]])
    assert lm.prob("b") == pytest.approx(10 ** -0.9279136, rel=2e-6)
    assert lm.prob("b") == pytest.approx((2 - 1.0) / 18 + 0.5 / 8)       # 6 words, </s>, <unk>


@pytest.mark.parametrize("params", [
    {"n": 0}, {"n": 2.5}, {"fallback_discounts": (0.5, 1.0)},
    {"fallback_discounts": (0.0, 1.0, 1.5)}, {"fallback_discounts": (1.5, 1.0, 1.5)},
    {"fallback_discounts": (0.5, 1.0, float("nan"))}, {"fallback_discounts": 0.5},
])
def test_bad_parameters(params):
    with pytest.raises(ValueError):
        ModifiedKneserNeyLM(**params).fit(SMALL)


@pytest.mark.parametrize("sequences", [
    [], ["a b"], [1, 2], [[["a"]]], [[1.0, float("nan")]],
    [["<s>", "a"]], [["a", "</s>"]], [["<unk>"]],
])
def test_bad_training_text(sequences):
    with pytest.raises(ValueError):
        ModifiedKneserNeyLM().fit(sequences)


def test_bad_scoring_input(trigram):
    for call in (lambda: trigram.log_prob("a b"), lambda: trigram.log_prob(["<s>"]),
                 lambda: trigram.prob("a", "a b"), lambda: trigram.perplexity([])):
        with pytest.raises(ValueError):
            call()
    assert trigram.log_prob(["<unk>"]) == trigram.log_prob(["never-seen"])


def test_a_second_fit_replaces_the_model():
    lm = ModifiedKneserNeyLM(n=2).fit(TEXT).fit(SMALL)
    assert lm.fallback_orders_ == [1]
    assert lm.prob("b", ["a"]) == pytest.approx(0.13111111175511228, rel=2e-6)


def test_the_order_of_the_sentences_has_no_effect(trigram):
    other = ModifiedKneserNeyLM(n=3).fit(iter(TEXT[::-1]))
    for context, word, _ in TRIGRAM:
        assert other.prob(word, context.split()) == pytest.approx(
            trigram.prob(word, context.split()), rel=1e-12)


def test_save_and_load(tmp_path, trigram):
    nupyml.save(trigram, tmp_path / "lm.npz")
    loaded = nupyml.load(tmp_path / "lm.npz")
    for context, word, expected in TRIGRAM:
        assert loaded.prob(word, context.split()) == pytest.approx(expected, rel=2e-6)


def test_estimator_checks():
    check_estimator(ModifiedKneserNeyLM())
