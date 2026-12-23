"""CTC prefix beam search against the sum over every frame path."""
import itertools
from collections import defaultdict

import numpy as np
import pytest

import nupyml
from nupyml.nn import CTCBeamSearch, ctc_greedy_decode
from nupyml.text import KneserNeyLM


def labellings(log_probs):
    """log p of each labelling, by brute force over all K**T paths (blank 0)."""
    n_frames, n_labels = log_probs.shape
    total = defaultdict(lambda: -np.inf)
    for path in itertools.product(range(n_labels), repeat=n_frames):
        merged = [k for k, _ in itertools.groupby(path)]
        key = tuple(k for k in merged if k != 0)
        total[key] = np.logaddexp(total[key], log_probs[range(n_frames), path].sum())
    return total


def random_log_probs(seed, n_frames=6, n_labels=4):
    p = np.random.default_rng(seed).dirichlet(np.ones(n_labels) * 0.7, size=n_frames)
    return np.log(p)


@pytest.mark.parametrize("seed", range(8))
def test_a_full_beam_gives_the_exact_probabilities(seed):
    log_probs = random_log_probs(seed)
    expected = labellings(log_probs)
    decoder = CTCBeamSearch(beam_width=10000)
    decoder.decode(log_probs)
    got = {tuple(y): score for y, score in decoder.hypotheses()}
    assert got.keys() == expected.keys()
    for key in got:
        assert got[key] == pytest.approx(expected[key], abs=1e-9)
    assert tuple(decoder.decode(log_probs)) == max(expected, key=expected.get)


def test_sums_paths_where_the_greedy_decoder_takes_one():
    # blank .6, "a" .4 twice: the best path is empty (.36), but p("a") = .64
    log_probs = np.log([[0.6, 0.4], [0.6, 0.4]])
    assert ctc_greedy_decode(log_probs[:, None, :]) == [[]]
    assert CTCBeamSearch(alphabet="_a").decode(log_probs) == "a"


@pytest.mark.parametrize("seed", range(5))
def test_equals_greedy_on_peaked_outputs(seed):
    labels = np.random.default_rng(seed).integers(0, 4, size=30)
    log_probs = np.log(np.eye(4)[labels] * 0.999 + 0.00025)
    greedy = ctc_greedy_decode(log_probs[:, None, :])[0]
    assert CTCBeamSearch(beam_width=1).decode(log_probs) == greedy


def test_repeated_letter_needs_a_blank():
    frames = lambda path: np.log(np.eye(3)[path] * 0.998 + 0.001)
    decoder = CTCBeamSearch(alphabet="_lo", beam_width=8)
    assert decoder.decode(frames([1, 1, 2])) == "lo"
    assert decoder.decode(frames([1, 0, 1, 2])) == "llo"


ALPHABET = ["_", "a", "b", " "]
PHRASES = ["ab", "b a"]


def toy_lm(words, word):
    # depends on the history, so that a wrong history changes the result
    return -0.3 * len(word) - (1.0 if words and words[-1] == word else 0.1)


def covered(text):
    """Characters of ``text`` inside a phrase that stands as whole words."""
    hit = set()
    for phrase in PHRASES:
        for i in range(len(text) - len(phrase) + 1):
            end = i + len(phrase)
            if (text[i:end] == phrase and (i == 0 or text[i - 1] == " ")
                    and (end == len(text) or text[end] == " ")):
                hit.update(range(i, end))
    return len(hit)


@pytest.mark.parametrize("seed", range(8))
def test_language_model_and_phrases_match_brute_force(seed):
    log_probs = random_log_probs(seed, n_frames=6)
    expected = {}
    for key, log_p in labellings(log_probs).items():
        text = "".join(ALPHABET[k] for k in key)
        words = text.split()
        bonus = sum(0.8 * toy_lm(tuple(words[:i]), w) + 0.4
                    for i, w in enumerate(words))
        expected[text] = log_p + bonus + 1.5 * covered(text)
    decoder = CTCBeamSearch(beam_width=10000, alphabet=ALPHABET, language_model=toy_lm,
                            lm_weight=0.8, word_score=0.4, phrases=PHRASES,
                            phrase_score=1.5)
    decoder.decode(log_probs)
    got = dict(decoder.hypotheses())
    assert got.keys() == expected.keys()
    for text in got:
        assert got[text] == pytest.approx(expected[text], abs=1e-9)


def peaked(text, alphabet, p=0.97):
    """Frames that spell ``text``, a blank after each letter."""
    path = [k for c in text for k in (alphabet.index(c), 0)]
    return np.log(np.eye(len(alphabet))[path] * p + (1 - p) / len(alphabet))


def test_a_phrase_wins_over_a_likelier_word_and_a_broken_one_loses_its_bonus():
    alphabet = "_ adimnty"
    log_probs = peaked("dan", alphabet)
    # the last letter: "n" .5 against "y" .4
    log_probs[4] = np.log([0.0125] * 4 + [0.0125, 0.0125, 0.5, 0.0125, 0.4125])
    plain = CTCBeamSearch(alphabet=alphabet)
    boosted = CTCBeamSearch(alphabet=alphabet, phrases=["day"], phrase_score=1.0)
    assert plain.decode(log_probs) == "dan"
    assert boosted.decode(log_probs) == "day"
    # "da" of "daddy" is boosted while open, and pays it back
    other = CTCBeamSearch(alphabet=alphabet, phrases=["daddy"], phrase_score=1.0)
    other.decode(log_probs)
    plain.decode(log_probs)
    assert dict(other.hypotheses())["dan"] == pytest.approx(dict(plain.hypotheses())["dan"])


def test_kneser_ney_language_model_chooses_the_word_it_saw():
    lm = KneserNeyLM().fit([["<s>", "turn", "on", "the", word] for word in
                            ["light", "radio", "light"]])
    alphabet = "_ abdeghilnortu"
    log_probs = peaked("turn on the light", alphabet)
    t = 2 * "turn on the l".index("l") + 2      # the "i"
    row = np.full(len(alphabet), 0.005)
    row[alphabet.index("a")], row[alphabet.index("i")] = 0.6, 0.335
    log_probs[t] = np.log(row / row.sum())
    assert CTCBeamSearch(alphabet=alphabet).decode(log_probs) == "turn on the laght"
    with_lm = CTCBeamSearch(alphabet=alphabet, language_model=lm, lm_weight=1.0)
    assert with_lm.decode(log_probs) == "turn on the light"


def test_stream_in_chunks_and_saved_state(tmp_path):
    log_probs = random_log_probs(3, n_frames=20)
    kwargs = dict(beam_width=12, alphabet=ALPHABET, phrases=PHRASES,
                  language_model=None, word_score=0.2)
    whole = CTCBeamSearch(**kwargs)
    whole.decode(log_probs)
    stream = CTCBeamSearch(**kwargs)
    stream.partial_decode(log_probs[:7])
    nupyml.save(stream, tmp_path / "stream.npz")
    stream = nupyml.load(tmp_path / "stream.npz")
    stream.partial_decode(log_probs[7:13])
    stream.partial_decode(log_probs[13:])
    assert stream.hypotheses() == whole.hypotheses()
    stream.reset()
    assert stream.partial_decode(log_probs[:0]) == ""


def test_edges():
    assert CTCBeamSearch().decode(np.zeros((0, 3))) == []
    assert CTCBeamSearch().decode(np.log([[0.2, 0.3, 0.5]])) == [2]
    # ties: the empty output and one label, each .5
    assert CTCBeamSearch().decode(np.log([[0.5, 0.5]])) == []
    # zero probabilities are -inf, not NaN
    with np.errstate(divide="ignore"):
        assert CTCBeamSearch().decode(np.log([[0.0, 1.0], [1.0, 0.0]])) == [1]
    assert CTCBeamSearch(min_log_prob=np.log(0.9)).decode(np.log([[0.2, 0.8]])) == []
    with pytest.raises(ValueError, match="NaN"):
        CTCBeamSearch().decode(np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError, match="alphabet"):
        CTCBeamSearch(phrases=["a"]).decode(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="labels"):
        CTCBeamSearch(alphabet="_a").decode(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="beam_width"):
        CTCBeamSearch(beam_width=0).decode(np.zeros((1, 2)))


def test_subword_labels():
    pieces = ["_", "kit", "chen", " "]
    log_probs = np.log(np.eye(4)[[1, 1, 2, 0, 3]] * 0.97 + 0.0075)
    assert CTCBeamSearch(alphabet=pieces, phrases=["kitchen"]).decode(log_probs) == "kitchen "


def test_an_open_phrase_keeps_its_place_in_a_narrow_beam():
    alphabet = "_abn"
    rows = [[.01, .02, .95, .02], [.01, .02, .02, .95]]
    # "bn" is clear; then "a" .30 against the end .69: "bna" is the phrase
    log_probs = np.log(rows + [[.69, .30, .005, .005]])
    first = CTCBeamSearch(beam_width=1, alphabet=alphabet, phrases=["bna"], phrase_score=1.0)
    assert first.decode(log_probs) == "bna"
    assert CTCBeamSearch(beam_width=1, alphabet=alphabet).decode(log_probs) == "bn"
    # the first letter: "a" .55, "b" .44, and only "bn" is a phrase
    log_probs = np.log([[.005, .55, .44, .005], [.005, .005, .005, .985]])
    narrow = CTCBeamSearch(beam_width=1, alphabet=alphabet, phrases=["bn"], phrase_score=1.0)
    assert narrow.decode(log_probs) == "bn"
    # "a" and "an a" both match at the end of "an a": the longer one counts
    text = CTCBeamSearch(beam_width=1, alphabet="_an ", phrases=["an an", "an"], phrase_score=1.0)
    text.partial_decode(peaked("an a", "_an "))
    assert text._open_bonus(text.states_[0]) == 4


@pytest.mark.parametrize("blank", range(4))
def test_the_blank_at_any_index(blank):
    log_probs = random_log_probs(1, n_frames=5)
    moved = np.insert(log_probs[:, 1:], blank, log_probs[:, 0], axis=1)
    labels = [k for k in range(4) if k != blank]
    decoder = CTCBeamSearch(beam_width=10000, blank=blank)
    decoder.decode(moved)
    got = {tuple(labels.index(k) + 1 for k in y): s for y, s in decoder.hypotheses()}
    assert got == pytest.approx(dict(labellings(log_probs)))


def test_the_language_model_reads_the_word_before():
    class Pairs:
        def prob(self, previous, word):
            return {("<s>", "a"): .5, ("a", "b"): .5, ("b", "a"): .5}.get((previous, word), 0)
    decoder = CTCBeamSearch(alphabet=ALPHABET, language_model=Pairs(), lm_weight=1.0)
    decoder.decode(peaked("a b a", ALPHABET))
    plain = CTCBeamSearch(alphabet=ALPHABET)
    plain.decode(peaked("a b a", ALPHABET))
    gain = dict(decoder.hypotheses())["a b a"] - dict(plain.hypotheses())["a b a"]
    assert gain == pytest.approx(3 * np.log(.5))
    decoder.decode(peaked("b", ALPHABET))
    plain.decode(peaked("b", ALPHABET))
    lost = dict(decoder.hypotheses())["b"] - dict(plain.hypotheses())["b"]
    assert lost == pytest.approx(np.log(1e-10))


def test_bad_phrases_blank_and_blocks():
    with pytest.raises(ValueError, match="list of strings"):
        CTCBeamSearch(alphabet="_ab", phrases="ab").reset()
    with pytest.raises(ValueError, match="not in the alphabet"):
        CTCBeamSearch(alphabet="_ab", phrases=["Ab"]).reset()
    with pytest.raises(ValueError, match="blank"):
        CTCBeamSearch(blank=3).decode(np.zeros((1, 3)))
    stream = CTCBeamSearch()
    stream.partial_decode(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="stream has 3"):
        stream.partial_decode(np.zeros((1, 5)))


def test_the_default_bonus_keeps_a_clear_word():
    alphabet = "_ abcdefghijklmnopqrstuvwxyz"
    log_probs = peaked("marta", alphabet)
    assert CTCBeamSearch(alphabet=alphabet, phrases=["maria"]).decode(log_probs) == "marta"
    log_probs[6] = np.log(np.where(np.isin(list(alphabet), list("ti")), .47, .06 / 26))
    log_probs[6, alphabet.index("t")] = np.log(.60)
    log_probs[6, alphabet.index("i")] = np.log(.34)
    assert CTCBeamSearch(alphabet=alphabet).decode(log_probs) == "marta"
    assert CTCBeamSearch(alphabet=alphabet, phrases=["maria"]).decode(log_probs) == "maria"
