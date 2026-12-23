"""The NLTK converter. The expected tags are those that NLTK itself gave
(``benchmarks/brill_nltk_fixtures.py``); NLTK is not needed here."""
import json
from pathlib import Path

import numpy as np
import pytest

import nupyml
from nupyml.export import NltkVocabulary, from_nltk, to_nltk
from nupyml.sequence import BrillTagger, HMMTagger

CASES = sorted((Path(__file__).parent / "nltk_brill").glob("*.json"))
DEFAULT = {"!nltk.tag.sequential.DefaultTagger": "N"}


def tags_of(tagger, vocabulary, labels, sentences):
    if not sentences:
        return []
    return [[labels[i] for i in out]
            for out in tagger.predict(vocabulary.encode(sentences))]


def same_model(a, b):
    assert a[1] == b[1] and a[2] == b[2]
    assert a[0].rules_ == b[0].rules_
    assert a[0].default_label_ == b[0].default_label_
    assert len(a[0].chain_) == len(b[0].chain_)
    for x, y in zip(a[0].chain_, b[0].chain_):
        assert (x["slot"], x["n_prev"]) == (y["slot"], y["n_prev"])
        assert np.array_equal(x["keys"], y["keys"])
        assert np.array_equal(x["labels"], y["labels"])


def test_there_are_cases():
    assert [p.stem for p in CASES] == ["default", "full_chain", "unigram"]


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_a_converted_tagger_gives_the_tags_of_nltk(path, tmp_path):
    case = json.loads(path.read_text())
    tagger, vocabulary, labels = from_nltk(case["tagger"])
    assert len(tagger.rules_) == len(case["tagger"]["!nltk.tag.BrillTagger"][1]) > 0
    assert tags_of(tagger, vocabulary, labels, case["sentences"]) == case["tags"]
    # one sentence at a time, and in another order
    for sentence, tags in zip(case["sentences"][::-1], case["tags"][::-1]):
        assert tags_of(tagger, vocabulary, labels, [sentence]) == [tags]

    text = json.dumps(case["tagger"])
    file = tmp_path / "model.json"
    file.write_text(text)
    for source in (text, text.encode(), file):
        same_model((tagger, vocabulary, labels), from_nltk(source))

    again = from_nltk(to_nltk(tagger, vocabulary, labels))
    same_model((tagger, vocabulary, labels), again)

    nupyml.save(tagger, tmp_path / "brill.npz")
    nupyml.save(vocabulary, tmp_path / "vocabulary.npz")
    loaded = nupyml.load(tmp_path / "brill.npz")
    words = nupyml.load(tmp_path / "vocabulary.npz")
    assert words == vocabulary
    assert tags_of(loaded, words, labels, case["sentences"]) == case["tags"]
    assert loaded.format_rules(labels) == tagger.format_rules(labels)


def test_the_full_chain_has_every_level():
    case = json.loads(CASES[1].read_text())
    tagger, vocabulary, _ = from_nltk(case["tagger"])
    assert [(c["slot"], c["n_prev"]) for c in tagger.chain_] == \
        [(0, 2), (0, 1), (0, 0), (1, 0)]
    assert all(len(c["keys"]) for c in tagger.chain_)
    assert vocabulary.affix_length == -3 and vocabulary.min_word_length == 5
    assert vocabulary.encode([["ta", "sprungly"]])[0].tolist() == \
        [[vocabulary.words["ta"], -1],
         [vocabulary.words["sprungly"], vocabulary.affixes["gly"]]]


def test_a_nupyml_tagger_goes_to_nltk_and_back():
    rng = np.random.default_rng(0)
    X = [rng.integers(0, 6, (rng.integers(1, 9), 1)) for _ in range(80)]
    y = [rng.integers(0, 3, len(s)) for s in X]
    model = BrillTagger(min_gain=1).fit(X, y)
    assert model.rules_
    words = ["f", "e", "d", "c", "b", "a"]          # ids in no sorted order
    vocabulary = {w: i for i, w in enumerate(words)}
    labels = ["z", "x", "y"]
    text = to_nltk(model, vocabulary, labels)
    sentences = [[words[i] for i in s[:, 0]] for s in X] + [["unknown", "a"]]
    expected = tags_of(model, NltkVocabulary(vocabulary), labels, sentences)
    back = from_nltk(text)
    assert tags_of(*back, sentences) == expected
    assert [r[3] for r in back[0].rules_] == [r[3] for r in model.rules_]
    same_model(back, from_nltk(to_nltk(*back)))


def brill(initial=DEFAULT, rules=()):
    return {"!nltk.tag.BrillTagger": [initial, list(rules), None]}


def rule(conditions=(), name="!nltk.tbl.Rule", **state):
    state = {"templateid": "000", "original": "N", "replacement": "V",
             "conditions": [list(c) for c in conditions], **state}
    return {name: state}


def nltk_node(name, state):
    return {"!nltk.tag.sequential." + name: state}


AFFIX = [-3, 5, {"ing": "V"}, DEFAULT]


@pytest.mark.parametrize("source, message", [
    ("not json", "Expecting value"),
    # json raises RecursionError or reads to the end: it depends on the Python
    # version and the size of the stack
    ("[" * 100_000, "nested|Expecting value"),
    ("[" * 100_000 + "]" * 100_000, "nested|expected an object"),
    ("[1, 2]", "expected an object"),
    ({"!os.system": "true"}, "expected an nltk BrillTagger"),
    ({"!nltk.tag.BrillTagger": [DEFAULT, []]}, "list of 3 items"),
    (brill(None), "no DefaultTagger"),
    (brill(nltk_node("UnigramTagger", [{"'a'": "N"}, None])), "no DefaultTagger"),
    (brill(nltk_node("RegexpTagger", [[[".*", "N"]], DEFAULT])), "RegexpTagger"),
    (brill({"!nltk.tag.crf.CRFTagger": {}}), "CRFTagger"),
    (brill({"!os.system": "true"}), "os.system"),
    (brill(nltk_node("NgramTagger", [9, {}, DEFAULT])), "1, 2 or 3"),
    (brill(nltk_node("AffixTagger", [-3, 5, {}, nltk_node("AffixTagger", AFFIX)])),
     "more than one AffixTagger"),
    (brill(nltk_node("UnigramTagger", [{"__import__('os')": "N"}, DEFAULT])), "bad table key"),
    (brill(nltk_node("UnigramTagger", [{"1": "N"}, DEFAULT])), "bad table key"),
    (brill(nltk_node("BigramTagger", [{"'a'": "N"}, DEFAULT])), "bad table key"),
    (brill(nltk_node("BigramTagger", [{"(('a', 'b'), 'c')": "N"}, DEFAULT])), "bad table key"),
    (brill(nltk_node("UnigramTagger", [{"'a'": 1}, DEFAULT])), "strings to tags"),
    (brill(rules=[rule(name="!nltk.tbl.Other")]), "rule class"),
    (brill(rules=[rule([({"!nltk.tag.brill_trainer.Suffix": [0]}, "a")])]), "Suffix"),
    (brill(rules=[rule([({"!nltk.tag.brill.Pos": []}, "N")])]), "offset"),
    (brill(rules=[rule([({"!nltk.tag.brill.Pos": [1.5]}, "N")])]), "offset"),
    (brill(rules=[rule([({"!nltk.tag.brill.Pos": [1]}, ["N"])])]), "string"),
    (brill(rules=[rule(original=None)]), "original"),
])
def test_bad_json_is_refused(source, message):
    with pytest.raises(ValueError, match=message):
        from_nltk(source)


def test_an_object_that_is_not_from_nltk_is_not_called():
    class Fake:
        json_tag = "nltk.tag.BrillTagger"

        def encode_json_obj(self):
            raise AssertionError("called")

    with pytest.raises(ValueError, match="Fake"):
        from_nltk(Fake())


def test_an_ngram_tagger_with_n_1_keys_on_the_pair():
    tagger, vocabulary, labels = from_nltk(brill(
        nltk_node("NgramTagger", [1, {"((), 'a')": "V"}, DEFAULT])))
    assert tags_of(tagger, vocabulary, labels, [["a", "b", "a"]]) == [["V", "N", "V"]]


def affix_chain(length, minimum, affixes):
    return brill(nltk_node("AffixTagger", [length, minimum, affixes, DEFAULT]))


def test_a_prefix_and_its_lengths_convert_both_ways():
    # length 2: the first two characters, of words of 3 characters or more
    model = from_nltk(affix_chain(2, 3, {"un": "V"}))
    for converted in (model, from_nltk(to_nltk(*model))):
        assert tags_of(*converted, [["undo", "un", "done", "fun", "unn"]]) == \
            [["V", "N", "N", "N", "V"]]


def test_an_empty_affix_table_is_left_out():
    # NLTK cannot read an AffixTagger with no entry, and it decides nothing.
    text = to_nltk(*from_nltk(affix_chain(-3, 5, {})))
    assert "AffixTagger" not in text
    assert tags_of(*from_nltk(text), [["x"]]) == [["N"]]


def test_the_history_of_a_trigram_and_the_case_of_tags():
    table = {"((), 'a')": "n", "(('n',), 'a')": "N", "(('n', 'N'), 'a')": "V"}
    model = from_nltk(brill(nltk_node(
        "TrigramTagger", [table, {"!nltk.tag.sequential.DefaultTagger": "X"}])))
    assert tags_of(*model, [["a", "a", "a", "a"]]) == [["n", "N", "V", "X"]]


def test_to_nltk_refuses_what_nltk_cannot_hold():
    X = [np.array([[0, 1], [1, 0], [0, 0]])] * 4
    y = [np.array([0, 1, 1])] * 4
    vocabulary, labels = {"a": 0, "b": 1}, ["N", "V"]
    with pytest.raises(ValueError, match="HMMTagger"):
        to_nltk(BrillTagger(base=HMMTagger()).fit(X, y), vocabulary, labels)
    slotted = BrillTagger(templates=(((1, 0),),), min_gain=1).fit(X, y)
    assert slotted.rules_
    with pytest.raises(ValueError, match="slot 1"):
        to_nltk(slotted, vocabulary, labels)
    plain = BrillTagger(min_gain=1).fit(X, y)
    with pytest.raises(ValueError, match="no word for the id"):
        to_nltk(plain, {"a": 0}, labels)
    with pytest.raises(ValueError, match="own id"):
        to_nltk(plain, {"a": 0, "b": 0}, labels)
    with pytest.raises(ValueError, match="labels"):
        to_nltk(plain, vocabulary, ["N"])
