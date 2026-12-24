"""The decision list of Yarowsky (1994): values from the paper and by hand."""
from math import log2

import numpy as np
import pytest

import nupyml
from nupyml.model_selection import cross_val_score
from nupyml.text import YarowskyDecisionList
from nupyml.utils.estimator_checks import check_estimator

A, B = "esta", "está"
TEXTS = ["en esta casa", "en esta calle", "de esta casa",
         "él está aquí", "ella está aquí", "no está en casa"]
FORMS = [A, A, A, B, B, B]


def fitted(**kwargs):
    params = {"target": "esta", "window": 0, "alpha": 1.0, **kwargs}
    return YarowskyDecisionList(**params).fit(TEXTS, FORMS)


def test_list_ranked_by_hand():
    # with alpha 1 a clue seen n times with one form scores log2(n + 1);
    # ties: larger count, then -1, +1, pairs, then the words
    two = log2(3)
    expected = [("-1", ("en",), A, two), ("+1", ("aqui",), B, two),
                ("+1", ("casa",), A, two)]
    expected += [(kind, words, label, 1.0) for kind, words, label in [
        ("-1", ("de",), A), ("-1", ("el",), B), ("-1", ("ella",), B),
        ("-1", ("no",), B), ("+1", ("calle",), A), ("+1", ("en",), B),
        ("-1,+1", ("de", "casa"), A), ("-1,+1", ("el", "aqui"), B),
        ("-1,+1", ("ella", "aqui"), B), ("-1,+1", ("en", "calle"), A),
        ("-1,+1", ("en", "casa"), A), ("-1,+1", ("no", "en"), B),
        ("+1,+2", ("en", "casa"), B)]]
    model = fitted()
    assert model.rules_ == expected
    assert list(model.classes_) == [A, B]


def test_scores_printed_in_the_paper():
    # step 4 of the paper: 31, 15 and 14 counts against 0 give 8.28, 7.24, 7.14
    X = (["preposicion que terminara"] * 31 + ["de que terminara"] * 15
         + ["para que terminara"] * 14 + ["y terminará"] * 3)
    y = ["terminara"] * 60 + ["terminará"] * 3
    model = YarowskyDecisionList(target="terminara", window=0).fit(X, y)
    score = {(kind, words): s for kind, words, _, s in model.rules_}
    assert round(score["-2,-1", ("preposicion", "que")], 2) == 8.28
    assert round(score["-2,-1", ("de", "que")], 2) == 7.24
    assert round(score["-2,-1", ("para", "que")], 2) == 7.14


def test_only_the_strongest_clue_counts():
    # "uno" scores log2(8) = 3 for "a"; "dos" and "tres" score 2 each for "b",
    # so a sum of the scores would pick "b"
    X = ["uno x"] * 7 + ["x dos"] * 3 + ["tres y x"] * 3
    y = ["a"] * 7 + ["b"] * 6
    model = YarowskyDecisionList(target="x", window=2, alpha=1.0).fit(X, y)
    assert list(model.predict(["uno x dos", "tres z x dos"])) == ["a", "b"]
    score = {(kind, words): s for kind, words, _, s in model.rules_}
    assert score["window", ("uno",)] == 3.0
    assert score["window", ("tres",)] == 2.0


def test_predict_proba_and_default():
    model = fitted()
    # "+1 aqui": counts (0, 2) plus alpha 1; no clue at all: priors (3, 3) plus 1
    proba = model.predict_proba(["yo esta aqui", "yo esta lejos", "esta"])
    np.testing.assert_allclose(proba, [[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]])
    assert list(model.predict(["yo está aquí", "yo esta lejos"])) == [B, A]
    skew = YarowskyDecisionList(target="x").fit(["p x", "q x", "r x"], [0, 1, 1])
    assert skew.default_ == 1
    assert list(skew.predict(["x"])) == [1]


def test_more_than_two_classes_pool_the_others():
    X = ["p x"] * 6 + ["q x"] * 3
    y = [0, 0, 0, 0, 1, 2, 0, 1, 2]
    model = YarowskyDecisionList(target="x", window=0, alpha=0.5).fit(X, y)
    # "p": 4 against 1 + 1; "q": 1 of each, which is no evidence for a class
    assert model.rules_ == [("-1", ("p",), 0, log2(4.5 / 2.5))]


@pytest.mark.parametrize("window, found", [(1, set()), (2, {"a", "f"}),
                                           (3, {"a", "f", "z"})])
def test_window_reach(window, found):
    model = YarowskyDecisionList(target="t", window=window).fit(["z a b t c f"], [0])
    near = {words[0] for kind, words, _, _ in model.rules_ if kind == "window"}
    assert near - {"b", "c"} == found


def test_positions_of_every_clue():
    model = YarowskyDecisionList(target="t", window=0).fit(["a b t c d"], [0])
    assert {(kind, words) for kind, words, _, _ in model.rules_} == {
        ("-1", ("b",)), ("+1", ("c",)), ("-2,-1", ("a", "b")),
        ("-1,+1", ("b", "c")), ("+1,+2", ("c", "d"))}


def test_choice_of_occurrence():
    X = [("a t b t c", 0), ("a t b t c", 1)]
    model = YarowskyDecisionList(target="t", window=0).fit(X, ["first", "second"])
    assert list(model.predict(["a t z", "z t c"])) == ["first", "second"]
    for bad in ["a t b t c", ("a t", 1), ("a t", -1), "no target",
                ("a t", 0.0), ("a t", "x"), ("a t", 0, 0), (0, "a t")]:
        with pytest.raises(ValueError):
            model.predict([bad])


def test_accents_of_the_text():
    # decomposed input gives the same word as composed input
    model = fitted()
    assert model.predict(["e\u0301l esta\u0301 lejos"])[0] == B
    exact = YarowskyDecisionList(target="está", strip_accents=False).fit(
        ["él está", "está aquí"], [0, 1])
    with pytest.raises(ValueError, match="0 times"):
        exact.predict(["esta aqui"])
    assert list(exact.predict(["él está", "está aquí"])) == [0, 1]
    # only Latin, Greek and Cyrillic diacritics go: the Hindi virama stays
    hindi = "\u0915\u094d\u092f\u093e"
    model = YarowskyDecisionList().fit([hindi, "x"], [0, 1])
    assert ("window", (hindi,)) in {(k, w) for k, w, _, _ in model.rules_}


def test_without_a_target():
    model = YarowskyDecisionList().fit(["river bank water", "money bank loan"],
                                       ["shore", "finance"])
    assert list(model.predict(["the water", "a loan"])) == ["shore", "finance"]
    assert "bank" not in {words[0] for _, words, _, _ in model.rules_}
    with pytest.raises(ValueError, match="needs a target"):
        model.predict([("water", 0)])


def test_one_sample_and_one_class():
    model = YarowskyDecisionList(target="x").fit(["a x"], ["only"])
    assert list(model.predict(["b x"])) == ["only"]
    assert model.predict_proba(["a x"])[0, 0] == 1.0


def test_order_of_the_training_texts_does_not_matter():
    order = np.random.RandomState(0).permutation(len(TEXTS))
    shuffled = YarowskyDecisionList(target="esta", window=0, alpha=1.0).fit(
        [TEXTS[i] for i in order], [FORMS[i] for i in order])
    assert shuffled.rules_ == fitted().rules_


@pytest.mark.parametrize("params, X, y", [
    ({}, [], []),
    ({}, "a b", [0]),
    ({}, [1], [0]),
    ({}, [np.nan], [0]),
    ({}, ["a"], [0, 1]),
    ({}, ["a"], [[0]]),
    ({}, ["a"], [np.nan]),
    ({"alpha": 0.0}, ["a"], [0]),
    ({"alpha": np.nan}, ["a"], [0]),
    ({"alpha": np.inf}, ["a"], [0]),
    ({"window": -1}, ["a"], [0]),
    ({"target": "two words"}, ["two words"], [0]),
    ({"target": ""}, ["a"], [0]),
])
def test_bad_input(params, X, y):
    with pytest.raises(ValueError):
        YarowskyDecisionList(**params).fit(X, y)


def test_estimator_contract():
    check_estimator(YarowskyDecisionList())


def test_save_and_load(tmp_path):
    model = fitted(window=3)
    nupyml.save(model, tmp_path / "model")
    loaded = nupyml.load(tmp_path / "model")
    assert loaded.rules_ == model.rules_
    texts = TEXTS + ["nada esta"]
    np.testing.assert_array_equal(loaded.predict_proba(texts),
                                  model.predict_proba(texts))


def test_equal_scores_put_the_larger_count_first():
    # log2((3+1)/(0+1)) = log2((7+1)/(1+1)) = 2
    X = ["p x"] * 3 + ["q x"] * 8
    y = [0] * 3 + [1] * 7 + [0]
    model = YarowskyDecisionList(target="x", window=0, alpha=1.0).fit(X, y)
    assert model.rules_ == [("-1", ("q",), 1, 2.0), ("-1", ("p",), 0, 2.0)]


def test_equal_scores_and_counts_follow_the_kind_of_clue():
    model = YarowskyDecisionList(target="t", window=1, alpha=1.0).fit(["a b t c d"], [0])
    assert [(kind, words) for kind, words, _, _ in model.rules_] == [
        ("-1", ("b",)), ("+1", ("c",)), ("-2,-1", ("a", "b")), ("-1,+1", ("b", "c")),
        ("+1,+2", ("c", "d")), ("window", ("b",)), ("window", ("c",))]


def test_a_clue_counts_one_time_for_each_text():
    # "a" is near the target in one text of each class, two times in the first
    model = YarowskyDecisionList(target="x", window=3, alpha=1.0).fit(["a a x", "a x"], [0, 1])
    assert model.rules_ == [("-2,-1", ("a", "a"), 0, 1.0)]
    model = YarowskyDecisionList(alpha=1.0).fit(["a a b", "a c"], [0, 1])
    assert model.rules_ == [("window", ("b",), 0, 1.0), ("window", ("c",), 1, 1.0)]


def test_target_with_an_accent_and_capitals():
    model = YarowskyDecisionList(target="ESTÁ", window=0, alpha=1.0).fit(TEXTS, FORMS)
    assert model.rules_ == fitted().rules_


def test_pairs_as_lists_and_as_rows_of_an_array():
    # a search or a cross-validation turns a list of pairs into an array of strings
    pairs = [("a t b t c", 0), ("a t b t c", 1), ("z t b t z", 0), ("z t b t z", 1)] * 3
    y = ["first", "second"] * 6
    new = YarowskyDecisionList(target="t", window=0)
    rules = new.fit(pairs, y).rules_
    assert rules[:2] == [("-1", ("b",), "second", log2(6.1 / 0.1)),
                         ("+1", ("b",), "first", log2(6.1 / 0.1))]
    assert new.fit(np.asarray(pairs), y).rules_ == rules
    assert new.fit([list(pair) for pair in pairs], y).rules_ == rules
    assert list(new.predict([["a t b", 0], ("b t c", 0)])) == ["first", "second"]
    assert list(cross_val_score(new, pairs, y, cv=3)) == [1.0, 1.0, 1.0]
