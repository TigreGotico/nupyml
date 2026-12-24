"""``BrillTagger`` against a brute-force learner that rescans everything."""
import itertools
import pickle

import numpy as np
import pytest

import nupyml
from nupyml.base import clone
from nupyml.export import to_onnx
from nupyml.sequence import (BrillTagger, HashedLinearTagger, HMMTagger,
                             LinearChainCRF, MEMM, StructuredPerceptron,
                             default_templates)


# ---- the independent oracle -------------------------------------------------

def read(sentence, tags, feature, position):
    if not 0 <= position < len(tags):
        return None
    value = tags[position] if feature == "tag" else int(sentence[position, feature])
    return None if value == -1 else value


def applies(rule, sentence, tags, i):
    source, _, conditions = rule
    return tags[i] == source and all(
        any(read(sentence, tags, feature, i + o) == value for o in offsets)
        for feature, offsets, value in conditions)


def apply_rule(rule, sentence, tags):
    sites = [i for i in range(len(tags)) if applies(rule, sentence, tags, i)]
    for i in sites:
        tags[i] = rule[1]


def slow_lexicon(X, y, weights):
    counts, total = {}, {}
    for sentence, labels, weight in zip(X, y, weights):
        for row, label, w in zip(sentence, labels, weight):
            word = int(row[0])
            total[int(label)] = total.get(int(label), 0) + w
            if word >= 0 and w > 0:
                by = counts.setdefault(word, {})
                by[int(label)] = by.get(int(label), 0) + w

    def best(by):
        return min(by, key=lambda k: (-by[k], k))

    return {word: best(by) for word, by in counts.items()}, best(total)


def slow_learn(X, y, weights, templates, initial, max_rules, min_gain,
               min_accuracy=None):
    tags = [list(t) for t in initial]
    rules = []
    while len(rules) < max_rules:
        candidates = set()
        for sentence, gold, current in zip(X, y, tags):
            for i in range(len(current)):
                if current[i] == gold[i]:
                    continue
                for index, template in enumerate(templates):
                    choices = [{read(sentence, current, f, i + o) for o in offsets}
                               - {None} for f, offsets in template]
                    for values in itertools.product(*choices):
                        candidates.add((index, current[i], values, int(gold[i])))
        best = None
        for index, source, values, to in sorted(candidates):
            conditions = tuple((f, offsets, v) for (f, offsets), v
                               in zip(templates[index], values))
            rule = (source, to, conditions)
            fixed = broken = 0.0
            for sentence, gold, current, weight in zip(X, y, tags, weights):
                for i in range(len(current)):
                    if applies(rule, sentence, current, i):
                        fixed += weight[i] * (gold[i] == to)
                        broken += weight[i] * (gold[i] == source)
            gain = fixed - broken
            if min_accuracy is not None and fixed < min_accuracy * (fixed + broken):
                continue
            if gain > 0 and gain >= min_gain and (best is None or gain > best[0]):
                best = gain, rule
        if best is None:
            break
        gain, rule = best
        for sentence, current in zip(X, tags):
            apply_rule(rule, sentence, current)
        rules.append((*rule, gain))
    return rules


def corpus(seed, n_sentences=12, n_words=5, n_labels=3, max_length=7):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_sentences):
        length = int(rng.integers(1, max_length))
        ids = np.stack([rng.integers(0, n_words, length),
                        rng.integers(0, 3, length)], axis=1)
        ids[rng.uniform(size=ids.shape) < 0.08] = -1
        X.append(ids.astype(np.int64))
        y.append(rng.integers(0, n_labels, length))
    return X, y


def check_against_oracle(X, y, weights, templates, max_rules=25, min_gain=1,
                         min_accuracy=None):
    model = BrillTagger(templates=templates, max_rules=max_rules,
                        min_gain=min_gain, min_accuracy=min_accuracy)
    model.fit(X, y, sample_weight=weights)
    weights = weights or [np.ones(len(s)) for s in y]
    table, default = slow_lexicon(X, y, weights)
    initial = [[table.get(int(row[0]), default) for row in s] for s in X]
    expected = slow_learn(X, y, weights, templates, initial, max_rules, min_gain,
                          min_accuracy)
    assert model.rules_ == expected
    for sentence, tags, predicted in zip(X, initial, model.predict(X)):
        for rule in expected:
            apply_rule(rule[:3], sentence, tags)
        assert predicted.tolist() == tags
    return expected


WINDOWS = (
    (("tag", (-2, -1)),),
    (("tag", (1, 2, 3)), (0, (0,))),
    ((0, (-3, -2, -1)),),
    ((1, (-1, 1)), ("tag", (-1,))),
    ((0, (0,)), (0, (1,)), (0, (2,))),
    (("tag", (-1, 0)),),
)


@pytest.mark.parametrize("seed", range(12))
def test_default_templates_give_the_brute_force_rules(seed):
    X, y = corpus(seed)
    assert check_against_oracle(X, y, None, default_templates())


@pytest.mark.parametrize("template", default_templates())
def test_each_default_template_gives_the_brute_force_rules(template):
    learned = []
    for seed in range(6):
        X, y = corpus(100 + seed, n_words=3)
        learned += check_against_oracle(X, y, None, (template,))
    # The word alone cannot improve on the most frequent label of that word.
    assert bool(learned) == (template != ((0, (0,)),))


@pytest.mark.parametrize("seed", range(12))
def test_weights_windows_and_slots_give_the_brute_force_rules(seed):
    X, y = corpus(200 + seed, n_words=3)
    rng = np.random.default_rng(seed)
    weights = [rng.choice([0.0, 0.25, 1.0, 2.5], len(s)) for s in y]
    assert check_against_oracle(X, y, weights, WINDOWS, min_gain=0.25)


@pytest.mark.parametrize("seed", range(8))
def test_min_accuracy_gives_the_brute_force_rules(seed):
    X, y = corpus(300 + seed, n_sentences=20, n_words=3)
    check_against_oracle(X, y, None, default_templates(), min_accuracy=0.8)


def test_a_tie_takes_the_first_template_then_the_lowest_labels():
    # Word 0 is label 0 except after word 1 or before word 1, where it is 1.
    X = [np.array([[1], [0], [2]]), np.array([[1], [0], [2]]),
         np.array([[2], [0], [2]]), np.array([[2], [0], [2]]),
         np.array([[2], [0], [2]])]
    y = [np.array([2, 1, 2])] * 2 + [np.array([2, 0, 2])] * 3
    for first, second in ((-1, -2), (-2, -1)):
        templates = (((0, (first,)),), ((0, (-1,)),))
        model = BrillTagger(templates=templates, min_gain=1).fit(X, y)
        assert model.rules_ == [(0, 1, ((0, (-1,), 1),), 2.0)]
    # Both "word[-1]" and "tag[-1] and word[-1]" fix two: the first one wins.
    templates = ((("tag", -1), (0, -1)), ((0, -1),))
    model = BrillTagger(templates=templates, min_gain=1).fit(X, y)
    assert model.rules_ == [(0, 1, (("tag", (-1,), 2), (0, (-1,), 1)), 2.0)]


def test_hand_computed_example():
    # "the can rusts" / "I can go" x2: "can" is VERB (2) twice and NOUN (1) once,
    # so the first labels of "can" are VERB. One rule corrects the noun.
    the, can, rusts, i, go = range(5)
    DET, NOUN, VERB, PRON = range(4)
    X = [np.array([[the], [can], [rusts]]), np.array([[i], [can], [go]]),
         np.array([[i], [can], [go]])]
    y = [np.array([DET, NOUN, VERB]), np.array([PRON, VERB, VERB]),
         np.array([PRON, VERB, VERB])]
    model = BrillTagger(templates=((("tag", -1),),), min_gain=1).fit(X, y)
    assert model.default_label_ == VERB
    assert model.rules_ == [(VERB, NOUN, (("tag", (-1,), DET),), 1.0)]
    assert [p.tolist() for p in model.predict(X)] == [s.tolist() for s in y]
    assert model.format_rules(["DET", "NOUN", "VERB", "PRON"]) == \
        "  1. VERB -> NOUN if tag[-1]=DET  (gain 1)"


def test_a_rule_reads_the_labels_from_before_its_own_changes():
    # "change 0 to 1 after a 0": all sites change, not each second one.
    X = [np.zeros((5, 1), np.int64)]
    model = BrillTagger(max_rules=0).fit(X, [np.zeros(5, np.int64)])
    model.n_labels_ = 2
    model.rules_ = [(0, 1, (("tag", (-1,), 0),), 1.0)]
    assert model.predict(X)[0].tolist() == [0, 1, 1, 1, 1]


def test_an_offset_past_the_sentence_never_matches():
    X = [np.zeros((3, 1), np.int64), np.zeros((2, 1), np.int64)]
    model = BrillTagger(max_rules=0).fit(X, [np.zeros(3, np.int64), np.zeros(2, np.int64)])
    model.n_labels_ = 2
    model.rules_ = [(0, 1, (("tag", (-10 ** 9, -3), 0),), 1.0),
                    (0, 1, ((0, (2, 10 ** 9), 0),), 1.0)]
    assert [p.tolist() for p in model.predict(X)] == [[1, 0, 0], [0, 0]]


def test_training_accuracy_goes_up_with_each_rule():
    X, y = corpus(7, n_sentences=200, n_words=8)
    model = BrillTagger(min_gain=2).fit(X, y)
    rules = model.rules_
    assert len(rules) > 5
    accuracy = []
    for n in range(len(rules) + 1):
        model.rules_ = rules[:n]
        accuracy.append(model.score(X, y))
    tokens = sum(map(len, y))
    assert np.allclose(np.diff(accuracy) * tokens, [r[3] for r in rules])


def test_empty_sentence_one_token_unknown_word_and_empty_slot():
    X, y = corpus(3, n_sentences=40)
    model = BrillTagger(min_gain=1).fit(X, y)
    test = [np.empty((0, 2), np.int64), np.array([[999, 999]]), np.array([[-1, -1]])]
    out = model.predict(test)
    assert [len(o) for o in out] == [0, 1, 1]
    assert model.predict([]) == []
    assert model.predict([test[0]])[0].tolist() == []
    with pytest.raises(ValueError, match="no token"):
        model.fit(X + [test[0]], y + [np.empty(0, np.int64)])


def test_bad_input():
    X, y = corpus(3)
    model = BrillTagger().fit(X, y)
    with pytest.raises(TypeError, match="int id rows"):
        model.predict([X[0].astype(float)])
    with pytest.raises(ValueError, match="slots"):
        model.predict([X[0][:, :1]])
    with pytest.raises(ValueError, match="one label"):
        BrillTagger().fit(X, y[:-1])
    with pytest.raises(ValueError, match="word_slot"):
        BrillTagger(word_slot=2).fit(X, y)
    with pytest.raises(ValueError, match="slot"):
        BrillTagger(templates=(((5, 0),),)).fit(X, y)
    with pytest.raises(ValueError, match="feature"):
        BrillTagger(templates=((("word", 0),),)).fit(X, y)
    with pytest.raises(ValueError, match="cv"):
        BrillTagger(cv=1).fit(X, y)
    with pytest.raises(ValueError, match="int64"):
        BrillTagger(templates=((("tag", 1),) * 40,)).fit(X, y)


def test_a_label_that_training_never_has():
    X, y = corpus(3)
    model = BrillTagger(n_labels=6, min_gain=1).fit(X, y)
    assert model.n_labels_ == 6
    assert model.score(X, y) > 0.4
    with pytest.raises(ValueError, match="labels"):
        BrillTagger(n_labels=2).fit(X, y)


BASES = [HMMTagger(), LinearChainCRF(max_iter=5),
         StructuredPerceptron(max_iter=2, random_state=0), MEMM(max_iter=5),
         HashedLinearTagger(max_iter=5), BrillTagger(max_rules=2)]


def learnable(seed, n=60):
    """Word 0 is label 2 after word 1, else label 0; word i is label i % 3."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        words = rng.integers(0, 5, rng.integers(2, 8))
        labels = words % 3
        labels[1:][(words[1:] == 0) & (words[:-1] == 1)] = 2
        X.append(words[:, None].astype(np.int64))
        y.append(labels)
    return X, y


@pytest.mark.parametrize("base", BASES, ids=lambda b: type(b).__name__)
@pytest.mark.parametrize("cv", [None, 3])
def test_rules_correct_each_base(base, cv):
    X, y = learnable(0)
    model = BrillTagger(base=base, cv=cv, min_gain=1).fit(X, y)
    assert not hasattr(base, "n_features_") and not hasattr(base, "rules_")
    alone = clone(base).fit(X, y)
    for fitted, expected in zip(model.base_.predict(X), alone.predict(X)):
        assert np.array_equal(fitted, expected)
    if cv is None:
        initial = [p.tolist() for p in alone.predict(X)]
    else:
        initial = [None] * len(X)
        for fold in range(cv):
            keep = [i for i in range(len(X)) if i % cv != fold]
            other = clone(base).fit([X[i] for i in keep], [y[i] for i in keep])
            for i in range(fold, len(X), cv):
                initial[i] = other.predict([X[i]])[0].tolist()
    weights = [np.ones(len(s)) for s in y]
    assert model.rules_ == slow_learn(X, y, weights, default_templates(), initial,
                                      200, 1)


def test_out_of_fold_labels_show_the_errors_on_unknown_words():
    # Every word occurs once, so a lexicon fitted on all of them has no error.
    X = [np.array([[2 * i], [2 * i + 1]]) for i in range(30)]
    y = [np.array([0, 1])] * 20 + [np.array([1, 0])] * 10
    assert BrillTagger(min_gain=1).fit(X, y).rules_ == []
    assert BrillTagger(min_gain=1, cv=5).fit(X, y).rules_


def test_a_word_of_weight_0_gets_the_default_label():
    model = BrillTagger(max_rules=0).fit(
        [np.array([[0], [1], [1]])], [np.array([0, 1, 1])],
        sample_weight=[np.array([0.0, 1.0, 1.0])])
    assert model.predict([np.array([[0]])])[0].tolist() == [1]


@pytest.mark.parametrize("base", [None, BrillTagger(max_rules=0)], ids=["lexicon", "tagger"])
def test_the_final_base_is_fitted_on_all_sentences(base):
    X = [np.array([[i]]) for i in range(6)]
    y = [np.array([i % 3]) for i in range(6)]
    model = BrillTagger(base=base, cv=3, max_rules=0).fit(X, y)
    assert [int(p[0]) for p in model.predict(X)] == [0, 1, 2, 0, 1, 2]


def fourteen_of_twenty_five():
    """A rule that fixes 14 tokens and breaks 11: a gain of 3, accuracy 0.56."""
    X = [np.array([[1], [0]])] * 25 + [np.array([[0]])] * 100
    y = ([np.array([2, 1])] * 14 + [np.array([2, 0])] * 11
         + [np.array([0])] * 100)
    return X, y


@pytest.mark.parametrize("limit, weight, last_weight, n_rules", [
    ({"min_accuracy": 0.56}, 1.0, 1.0, 1), ({"min_accuracy": 0.5601}, 1.0, 1.0, 0),
    ({"min_gain": 3}, 1.0, 1.0, 1), ({"min_gain": 3.000001}, 1.0, 1.0, 0),
    ({"min_gain": 4}, 1.0, 1.0, 0), ({"min_gain": 0.3}, 0.1, 0.1, 1),
    ({"min_gain": 0.9}, 0.3, 0.3, 1), ({"min_gain": 0.3001}, 0.1, 0.1, 0),
    # one heavy token that the rule does not touch
    ({"min_gain": 0.3}, 0.1, 10.0, 1),
])
def test_a_rule_at_exactly_the_limit_is_taken(limit, weight, last_weight, n_rules):
    X, y = fourteen_of_twenty_five()
    weights = [np.full(len(s), weight) for s in y]
    weights[-1][0] = last_weight
    model = BrillTagger(templates=(((0, -1),),), **limit).fit(
        X, y, sample_weight=weights)
    assert len(model.rules_) == n_rules


def test_clone_pickle_save_and_determinism(tmp_path):
    X, y = corpus(5, n_sentences=60)
    X = [np.maximum(s, 0) for s in X]     # HMMTagger takes no empty word id
    weights = [np.linspace(0.1, 2.0, len(s)) for s in y]
    for base in (None, HMMTagger()):
        model = BrillTagger(base=base, min_gain=0.5).fit(X, y, sample_weight=weights)
        again = clone(model).fit(X, y, sample_weight=weights)
        assert again.rules_ == model.rules_
        nupyml.save(model, tmp_path / "brill.npz")
        for loaded in (nupyml.load(tmp_path / "brill.npz"),
                       pickle.loads(pickle.dumps(model))):
            assert loaded.rules_ == model.rules_
            for a, b in zip(loaded.predict(X), model.predict(X)):
                assert np.array_equal(a, b)
            params = loaded.get_params(deep=False)
            assert {k for k in params} == {k for k in model.get_params(deep=False)}
            assert repr(loaded) == repr(model)


def test_onnx_export_is_refused():
    X, y = corpus(5)
    with pytest.raises(TypeError, match="BrillTagger"):
        to_onnx(BrillTagger().fit(X, y))
