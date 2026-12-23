"""Text functions against published tables, other packages and exhaustive search.

The sacrebleu 2.x and NLTK numbers are constants, so that neither is needed here.
"""
import itertools
import math

import numpy as np
import pytest

from nupyml.embed import BPETokenizer, WordPieceTokenizer
from nupyml.sequence import damerau_levenshtein
from nupyml.text import (beam_search, bleu, chrf, good_turing_smoothing, metaphone,
                         rake_keywords, yake_keywords)
from nupyml.text._words import tokenize

# Gale and Sampson (1995), appendix: frequency r and the number of items with it
PROSODY = """1:120 2:40 3:24 4:13 5:15 6:5 7:11 8:2 9:2 10:1 12:3 14:2 15:1 16:1 17:3
19:1 20:3 21:2 23:3 24:3 25:3 26:2 27:2 28:1 31:2 32:2 33:1 34:2 36:2 41:3 43:1 45:3
46:1 47:1 50:1 71:1 84:1 101:1 105:1 121:1 124:1 146:1 162:1 193:1 199:1 224:1 226:1
254:1 257:1 339:1 421:1 456:1 481:1 483:1 1140:1 1256:1 1322:1 1530:1 2131:1 2395:1
6925:1 7846:1"""
# the same paper, table 2: the probability of an item seen r times
TABLE_2 = {7846: 0.2537, 6925: 0.2239, 224: 0.007230, 23: 0.0007314, 7: 0.0002149,
           6: 0.0001827, 5: 0.0001506, 4: 0.0001186, 3: 8.672e-05, 2: 5.522e-05,
           1: 2.468e-05}


def test_good_turing_reproduces_the_paper():
    nr = dict(map(int, pair.split(":")) for pair in PROSODY.split())
    counts = {(r, i): r for r, n in nr.items() for i in range(n)}
    p0, p = good_turing_smoothing(counts)
    assert p0 == 120 / 30902
    for r, expected in TABLE_2.items():
        assert float(f"{p[r, 0]:.4g}") == expected, r
    assert p0 + sum(p.values()) == pytest.approx(1.0)


def test_good_turing_takes_observed_counts_while_they_differ():
    # with these counts 1 and 2 differ significantly from the fitted line
    nr = {1: 2000, 2: 600, 3: 20, 4: 1}
    counts = {(r, i): r for r, n in nr.items() for i in range(n)}
    p0, p = good_turing_smoothing(counts)
    assert p[2, 0] / p[1, 0] == pytest.approx((3 * 20 / 600) / (2 * 600 / 2000))


@pytest.mark.parametrize("words", [["gato", "sapo", "pato"], ["кот", "пёс", "ёж"]])
def test_good_turing_when_every_item_occurred_once(words):
    p0, p = good_turing_smoothing(dict.fromkeys(words, 1))
    # the entropy package of R: n1 = N - 1
    assert p0 == pytest.approx(2 / 3)
    assert p == pytest.approx(dict.fromkeys(words, 1 / 9))


def test_good_turing_degenerate_counts():
    assert good_turing_smoothing({}) == (0.0, {})
    assert good_turing_smoothing({"a": 1}) == (0.0, {"a": 1.0})
    assert good_turing_smoothing({"a": 3, "b": 3, "c": 0}) == (0.0, {"a": 0.5, "b": 0.5})


@pytest.mark.parametrize("counts", [
    {"gato": 5, "pato": 6}, {"кот": 1, "пёс": 2, "ёж": 2, "лось": 2},
    {i: c for i, c in enumerate([1] + [2] * 5 + [3] * 30)},
    {i: c for i, c in enumerate([1] * 20 + [2] * 60)}])       # 3.2 deviations from the line
def test_good_turing_keeps_the_order_of_the_counts(counts):
    # n_r rises with r, so there is no falling line: the seen items share by count
    p0, p = good_turing_smoothing(counts)
    total = sum(counts.values())
    assert p == pytest.approx({k: (1 - p0) * c / total for k, c in counts.items()})


@pytest.mark.parametrize("nr, expected", [
    # from an own version of the method of the paper: p2/p1, p3/p1
    ({1: 10, 2: 1}, [3 * 1.5 ** -math.log2(10) / 0.2]),
    ({1: 200, 2: 20, 3: 10}, [3.347993, 6.201341]),   # r = 1: 0.2 is 1.9 deviations off
    ({1: 200, 2: 20, 3: 20}, [6.078177, 10.536005]),  # r = 1: 4.8 deviations
    ({1: 100, 2: 60, 3: 20}, [0.833333, 2.236874]),   # r = 2: the line starts at 3
    ({1: 400, 2: 200, 4: 1}, [0.424641, 1.704814]),   # no item has 3: the line starts at 2
])
def test_good_turing_changes_to_the_line(nr, expected):
    counts = {(r, i): r for r, n in nr.items() for i in range(n)}
    p = good_turing_smoothing(counts)[1]
    ratios = [p[r, 0] / p[1, 0] for r in list(nr)[1:]]
    assert ratios == pytest.approx(expected, rel=1e-5)


def test_good_turing_drops_a_count_below_one():
    assert good_turing_smoothing({"a": 3, "b": 0.5}) == (0.0, {"a": 1.0})


def constant_model(sequence):
    return np.log([0.7, 0.3])


def test_beam_search_length_penalty():
    args = dict(vocab=["a", "</s>"], max_len=5, eos="</s>")
    assert beam_search(constant_model, [], **args) == ["</s>"]
    assert beam_search(constant_model, [], length_penalty=1.0, **args) == ["a"] * 5
    # the length counts the new tokens, not those of start
    start = ["<s>"] * 20
    assert beam_search(constant_model, start, length_penalty=1.0, **args) \
        == start + ["a"] * 5


def test_beam_search_has_no_length_penalty_by_default():
    # 0.25 for the end at once, 0.75 ** 5 = 0.237 for five tokens
    def model(sequence):
        return np.log([0.75, 0.25])
    args = dict(vocab=["a", "</s>"], max_len=5, eos="</s>")
    assert beam_search(model, [], **args) == ["</s>"]
    assert beam_search(model, [], length_penalty=0.2, **args) == ["a"] * 5


@pytest.mark.parametrize("alpha", [0.0, 0.6, 2.0])
def test_beam_search_matches_exhaustive_search(alpha):
    vocab, eos, max_len = ["o", "gato", "."], ".", 4
    for seed in range(20):
        table = np.log(np.random.default_rng(seed).dirichlet([1, 1, 1], size=40))

        def model(seq):
            return table[sum((vocab.index(t) + 1) * 3 ** i
                             for i, t in enumerate(seq)) % 40]

        best = None
        for length in range(1, max_len + 1):
            for seq in map(list, itertools.product(vocab, repeat=length)):
                if eos in seq[:-1] or (length < max_len and seq[-1] != eos):
                    continue
                logp = sum(model(seq[:i])[vocab.index(t)] for i, t in enumerate(seq))
                score = logp / ((5 + length) ** alpha / 6 ** alpha)
                if best is None or score > best[0]:
                    best = score, seq
        found = beam_search(model, [], vocab, max_len, beam_width=100, eos=eos,
                            length_penalty=alpha)
        assert found == best[1], seed


REFERENCE, CANDIDATE = "the cat sat on the mat", "the cat is on a mat"
# 4 of 6 words and 1 of 5 pairs match, no triple and no four; K / ln(length) of 5 / ln 6
_k = 5 / math.log(6)
_m2 = (10 / 3 + 1 + 1 / _k) / 3                       # method 7, after method 4
_m3 = (_m2 + 1 / _k + 1 / _k ** 2) / 3
BLEU = {
    None: 0.0,
    1: 0.10266900960803409,                           # NLTK and sacrebleu "floor"
    2: 0.32466791547509893,                           # NLTK and sacrebleu "add-k"
    3: 0.19304869754804482,                           # NLTK and sacrebleu "exp"
    4: [4 / 6, 1 / 5, 1 / _k / 4, 1 / _k ** 2 / 3],
    5: [10 / 3 / 6, 13 / 9 / 5, 13 / 27 / 4, 13 / 81 / 3],
    6: 0.06267671821810658,                           # NLTK
    7: [10 / 3 / 6, _m2 / 5, _m3 / 4, (_m3 + 1 / _k ** 2) / 3 / 3],
}


@pytest.mark.parametrize("method", BLEU)
def test_bleu_smoothing(method):
    expected = BLEU[method]
    if isinstance(expected, list):
        expected = np.prod(expected) ** 0.25
    assert bleu(REFERENCE, CANDIDATE, smoothing=method) == pytest.approx(expected)


@pytest.mark.parametrize("method", [1, 2, 3, 4, 5, 6, 7])
def test_bleu_smoothing_limits(method):
    assert bleu("o gato sentou no tapete", "um cão correu", smoothing=method) == 0.0
    assert bleu("Кот сидит на коврике", "Кот сидит на коврике", smoothing=method) \
        == pytest.approx(1.0)
    assert bleu("sim", "sim", smoothing=method) == pytest.approx(1.0)


def test_bleu_method_6_without_a_common_pair():
    # p2 = 0 gives the prior 0 for the orders 3 and 4
    assert bleu("um gato viu dois", "um cão viu três", smoothing=6) == 0.0


def test_bleu_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="1 to 7"):
        bleu("a b", "a b", smoothing=8)


@pytest.mark.parametrize("reference, candidate, f2, f1", [
    ("the cat sat", "the cat sits", 0.6658324830789084, 0.6368826465903064),
    ("o gato sentou no tapete", "a gata senta no tapete",
     0.4791947914742441, None),
    ("Кот сидит на коврике", "кот сидел на ковре", 0.48387879682363105, None),
])
def test_chrf_matches_sacrebleu(reference, candidate, f2, f1):
    assert chrf(reference, candidate) == pytest.approx(f2, abs=1e-12)
    if f1 is not None:
        assert chrf(reference, candidate, beta=1.0) == pytest.approx(f1, abs=1e-12)


def test_chrf_without_a_common_character():
    assert chrf("abc", "xyz") == 0.0
    assert chrf("", "abc") == 0.0


@pytest.mark.parametrize("word, key", [
    ("knight", "NT"), ("night", "NT"), ("gnome", "NM"), ("pneumonia", "NMN"),
    ("aeon", "EN"), ("wrap", "RP"), ("whale", "WL"), ("why", "W"), ("xenon", "SNN"),
    ("box", "BKS"), ("fox", "FKS"), ("foks", "FKS"), ("thumb", "0M"),
    ("bomber", "BMBR"), ("school", "SKL"), ("church", "XRX"), ("cia", "X"),
    ("city", "ST"), ("back", "BK"), ("edge", "EJ"), ("ghost", "KST"),
    ("daughter", "TTR"), ("sign", "SN"), ("signed", "SNT"), ("gem", "JM"),
    ("egg", "EK"), ("trigger", "TRKR"), ("ahead", "AHT"), ("john", "JN"), ("phone", "FN"), ("fish", "FX"),
    ("vision", "FXN"), ("nation", "NXN"), ("thing", "0NK"), ("match", "MX"),
    ("how", "H"), ("yes", "YS"), ("day", "T"), ("zero", "SR"), ("queen", "KN"),
    ("baba", "BB"), ("title", "TTL"),
    ("edgar", "ETKR"), ("accent", "AKSNT"), ("nowhere", "NHR"),
    ("xiao", "S"), ("xhosa", "SHS"), ("hmmm", "HM"),
])
def test_metaphone_rules(word, key):
    assert metaphone(word) == key


def by_edit_operations(a, b):
    """Breadth-first search: one insertion, deletion, substitution or swap a step."""
    letters, seen, front, steps = set(a + b), {a}, [a], 0
    while b not in seen:
        steps += 1
        following = []
        for s in front:
            cuts = range(len(s))
            for t in itertools.chain(
                    (s[:i] + s[i + 1:] for i in cuts),
                    (s[:i] + x + s[i:] for i in range(len(s) + 1) for x in letters
                     if len(s) <= max(len(a), len(b))),
                    (s[:i] + x + s[i + 1:] for i in cuts for x in letters),
                    (s[:i] + s[i + 1] + s[i] + s[i + 2:] for i in cuts[:-1])):
                if t not in seen:
                    seen.add(t)
                    following.append(t)
        front = following
    return steps


def test_unrestricted_damerau_is_the_edit_operation_distance():
    words = ["".join(w) for n in range(5) for w in itertools.product("abc", repeat=n)]
    for a, b in itertools.chain(itertools.product(words[::5], words[::4]), [("ccc", "c")]):
        assert damerau_levenshtein(a, b, restricted=False) == by_edit_operations(a, b)


@pytest.mark.parametrize("a, b", [("ca", "abc"), ("ça", "aãç"), ("та", "абт")])
def test_restricted_and_unrestricted_damerau_differ(a, b):
    assert damerau_levenshtein(a, b) == 3
    assert damerau_levenshtein(a, b, restricted=False) == 2


@pytest.mark.parametrize("text, unknown", [
    ("low newest", "zap"), ("o coração não", "xyz"), ("кот и пёс", "бум")])
def test_bpe_decodes_and_marks_unknown_characters(text, unknown):
    bpe = BPETokenizer(vocab_size=30).fit([text] * 3)
    assert bpe.decode(bpe.encode(text)) == text
    ids = bpe.encode(f"{text} {unknown}")
    assert bpe.unk_id == -1 and ids.count(-1) == len(unknown)
    assert bpe.decode(ids) == f"{text} " + "<unk>" * len(unknown)


def wordpiece(*vocab):
    """A tokenizer with a vocabulary that the test chooses."""
    tokenizer = WordPieceTokenizer()
    tokenizer.vocab_ = list(vocab)
    tokenizer.token_to_id_ = {t: i for i, t in enumerate(vocab)}
    return tokenizer


def test_wordpiece_takes_the_longest_piece_first():
    # the example of the BERT tokenizer (tokenization.py)
    bert = wordpiece("un", "##aff", "##able", "u", "##n", "##a")
    assert bert.tokenize("unaffable") == ["un", "##aff", "##able"]
    assert bert.decode(bert.encode("unaffable un")) == "unaffable un"
    assert bert.decode([1, 2]) == "##affable"           # no word before the first piece
    # greedy, with no step back: "a" + "##bc" would split "abc" too
    greedy = wordpiece("ab", "a", "##bc")
    assert greedy.tokenize("abc") == ["[UNK]"]
    assert greedy.encode("abc a") == [-1, 1]
    assert greedy.decode([-1, 1]) == "[UNK] a"


@pytest.mark.parametrize("text", ["playing played player", "coração corações coragem",
                                  "играть играл игра"])
def test_wordpiece_round_trip_after_fit(text):
    wp = WordPieceTokenizer(vocab_size=40).fit([text] * 3)
    assert wp.decode(wp.encode(text)) == text
    assert wp.encode("0") == [-1]


@pytest.mark.parametrize("text, words", [
    ("The 'deposit' isn't ‘safe’: rock'n'roll, the dogs' 'tis",
     ["the", "deposit", "isn't", "safe", "rock'n'roll", "the", "dogs", "tis"]),
    ("'tis the 'deposit', don't touch the dogs' ''",            # ASCII only
     ["tis", "the", "deposit", "don't", "touch", "the", "dogs"]),
    ("Il a dit 'l'eau' et l’eau, aujourd’hui ’oui’",
     ["il", "a", "dit", "l'eau", "et", "l'eau", "aujourd'hui", "oui"]),
    ("L'uomo disse 'ciao' e un po’ d’acqua “dell'arte”",
     ["l'uomo", "disse", "ciao", "e", "un", "po", "d'acqua", "dell'arte"]),
    ("O 'depósito' de d'água e d’água ‘aqui’ ' '",
     ["o", "depósito", "de", "d'água", "e", "d'água", "aqui"]),
])
def test_quotation_marks_are_not_part_of_a_word(text, words):
    assert tokenize(text) == words
    # the same rule in the two functions with their own pattern
    assert bleu(text, " ".join(words)) == pytest.approx(1.0)
    found = {p for p, _ in yake_keywords(text, top_k=50, ngram=1, stopwords=(),
                                         min_length=2, dedup=1)}
    assert {w.lower() for w in found} == {w for w in words if len(w) > 1}
    phrases = " ".join(p for p, _ in rake_keywords(text, top_k=50, stopwords=[]))
    assert set(phrases.split()) == set(words)
