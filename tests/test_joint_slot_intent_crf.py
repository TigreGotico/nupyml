"""TriangularChainCRF against a sum over every intent and label path.

The brute force below writes the score of the docstring term by term, over
sentences of four tokens or fewer.
"""
import itertools

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad

import nupyml
from nupyml.sequence import LinearChainCRF, TriangularChainCRF

PARAMS = ("weights_", "bias_", "intent_weights_", "intent_bias_",
          "intent_label_", "transitions_", "start_", "end_")


def brute_force(model, sentence):
    """``{(z, path): score}`` for a dense sentence, over the allowed labels."""
    scores = {}
    for z in range(len(model.intents_)):
        allowed = np.flatnonzero(model.allowed_labels_[z])
        for path in itertools.product(allowed, repeat=len(sentence)):
            total = model.intent_bias_[z] + model.start_[path[0]] \
                + model.end_[path[-1]]
            for t, label in enumerate(path):
                total += sentence[t] @ model.intent_weights_[:, z]
                total += sentence[t] @ model.weights_[:, label]
                total += model.bias_[label] + model.intent_label_[z, label]
                if t:
                    total += model.transitions_[path[t - 1], label]
            scores[z, path] = total
    return scores


def normalise(scores):
    total = np.log(sum(np.exp(s) for s in scores.values()))
    return {key: np.exp(s - total) for key, s in scores.items()}


def random_model(rng, allowed, n_features=3):
    model = TriangularChainCRF()
    n_intents, n_labels = allowed.shape
    model.intents_ = np.arange(n_intents)
    model.n_features_, model.n_labels_ = n_features, n_labels
    model.allowed_labels_ = allowed
    shapes = [(n_features, n_labels), (n_labels,), (n_features, n_intents),
              (n_intents,), (n_intents, n_labels), (n_labels, n_labels),
              (n_labels,), (n_labels,)]
    for name, shape in zip(PARAMS, shapes):
        setattr(model, name, rng.normal(size=shape))
    return model


ALLOWED = [np.ones((3, 3), dtype=bool),
           np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]], dtype=bool)]


@pytest.mark.parametrize("allowed", ALLOWED)
def test_search_and_probabilities_match_brute_force(allowed):
    rng = np.random.RandomState(0)
    for _ in range(15):
        model = random_model(rng, allowed)
        X = [rng.normal(size=(rng.randint(1, 5), 3)) for _ in range(4)]
        found = model.predict(X)
        intent_proba = model.predict_intent_proba(X)
        label_logs = model.predict_scores(X)
        for s, sentence in enumerate(X):
            probability = normalise(brute_force(model, sentence))
            z, path = max(probability, key=probability.get)
            assert found[s][0] == z
            np.testing.assert_array_equal(found[s][1], path)
            intents = np.zeros(3)
            nodes = np.zeros((len(sentence), 3))
            for (z, path), p in probability.items():
                intents[z] += p
                nodes[np.arange(len(sentence)), list(path)] += p
            np.testing.assert_allclose(intent_proba[s], intents, atol=1e-10)
            np.testing.assert_allclose(np.exp(label_logs[s]), nodes, atol=1e-10)


def test_a_label_that_no_intent_allows_has_no_probability():
    allowed = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    model = random_model(np.random.RandomState(1), allowed)
    scores = model.predict_scores([np.ones((3, 3))])[0]
    assert np.all(scores[:, 2] == -np.inf)
    np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1.0)


def random_data(rng, n_sentences=7, n_features=4, n_intents=3, n_labels=3):
    X = [rng.normal(size=(rng.randint(1, 5), n_features))
         for _ in range(n_sentences)]
    y = [(s % n_intents, rng.randint(0, n_labels, size=len(x)))
         for s, x in enumerate(X)]
    return X, y


@pytest.mark.parametrize("restrict", [False, True])
def test_objective_is_the_penalised_likelihood_and_its_gradient(restrict):
    rng = np.random.RandomState(2)
    X, y = random_data(rng)
    weights = [np.full(len(x), rng.uniform(0.5, 2.0)) for x in X]
    model = TriangularChainCRF(l2=0.7, restrict_labels=restrict, max_iter=0)
    model.fit(X, y, weights)
    data = model._training_set(X, y, weights)
    objective, shapes = model._objective(*data)
    theta = rng.normal(size=sum(int(np.prod(s)) for s in shapes))
    ends = np.cumsum([int(np.prod(s)) for s in shapes])
    for name, shape, part in zip(PARAMS, shapes, np.split(theta, ends[:-1])):
        setattr(model, name, part.reshape(shape))
    expected = 0.5 * 0.7 * sum((getattr(model, name) ** 2).sum() for name in
                               ("weights_", "intent_weights_", "intent_label_",
                                "transitions_"))
    for x, (intent, labels), weight in zip(X, y, weights):
        probability = normalise(brute_force(model, x))
        expected -= weight[0] * np.log(probability[intent, tuple(labels)])
    total = sum(w[0] for w in weights)
    np.testing.assert_allclose(objective(theta)[0], expected / total, rtol=1e-10)
    error = check_grad(lambda t: objective(t)[0], lambda t: objective(t)[1], theta)
    assert error < 1e-5


def test_one_intent_is_the_linear_chain_crf():
    rng = np.random.RandomState(3)
    X, y = random_data(rng, n_intents=1)
    settings = dict(l2=0.5, max_iter=2000, tol=1e-10)
    joint = TriangularChainCRF(restrict_labels=False, **settings).fit(X, y)
    chain = LinearChainCRF(**settings).fit(X, [labels for _, labels in y])
    np.testing.assert_allclose(joint.weights_, chain.weights_, atol=1e-4)
    np.testing.assert_allclose(joint.transitions_, chain.transitions_, atol=1e-4)
    for a, b in zip(joint.predict_scores(X), chain.predict_scores(X)):
        np.testing.assert_allclose(np.exp(a), np.exp(b), atol=1e-4)


def test_weight_two_is_a_copy_and_weight_zero_is_absent():
    rng = np.random.RandomState(4)
    X, y = random_data(rng)
    extra = rng.normal(size=(2, 4))
    weights = [np.ones(len(x)) for x in X] + [np.zeros(2)]
    weights[2] *= 2
    settings = dict(l2=0.5, max_iter=2000, tol=1e-10, n_labels=3)
    weighted = TriangularChainCRF(**settings).fit(
        X + [extra], y + [("unused", np.array([0, 1]))], weights)
    repeated = TriangularChainCRF(**settings).fit(X + [X[2]], y + [y[2]])
    np.testing.assert_array_equal(weighted.intents_, [0, 1, 2])
    for name in ("weights_", "intent_weights_", "intent_label_", "transitions_"):
        np.testing.assert_allclose(getattr(weighted, name),
                                   getattr(repeated, name), atol=1e-4)


def ids(*words):
    return np.array(words, dtype=np.int64)[:, None]


# The first word names the intent. The second word is the same in both, so only
# the intent says which slot it fills.
FLIGHT, MUSIC = ids(0, 2), ids(1, 2)
CORPUS_X = [FLIGHT, MUSIC] * 4
CORPUS_Y = [("flight", np.array([0, 1])), ("music", np.array([0, 2]))] * 4


def test_the_intent_decides_the_slot_of_an_ambiguous_word():
    model = TriangularChainCRF(l2=0.1).fit(CORPUS_X, CORPUS_Y)
    (first, flight), (second, music) = model.predict([FLIGHT, MUSIC])
    assert (first, second) == ("flight", "music")
    np.testing.assert_array_equal(flight, [0, 1])
    np.testing.assert_array_equal(music, [0, 2])
    assert model.score(CORPUS_X, CORPUS_Y) == 1.0
    wrong = [("music", CORPUS_Y[0][1])] + CORPUS_Y[1:]
    assert model.score(CORPUS_X, wrong) == 7 / 8


def test_score_needs_every_label_and_one_frame_for_each_sentence():
    model = TriangularChainCRF(l2=0.1).fit(CORPUS_X, CORPUS_Y)
    wrong = [("flight", np.array([0, 2]))] + CORPUS_Y[1:]
    assert model.score(CORPUS_X, wrong) == 7 / 8
    with pytest.raises(ValueError):
        model.score(CORPUS_X, CORPUS_Y[:-1])


def test_restrict_labels_keeps_the_labels_of_the_training_sentences():
    model = TriangularChainCRF().fit(CORPUS_X, CORPUS_Y)
    np.testing.assert_array_equal(model.allowed_labels_,
                                  [[1, 1, 0], [1, 0, 1]])
    for intent, labels in model.predict([ids(2, 2, 2, 2), ids(0, 1)]):
        assert set(labels) <= ({0, 1} if intent == "flight" else {0, 2})
    free = TriangularChainCRF(restrict_labels=False).fit(CORPUS_X, CORPUS_Y)
    assert free.allowed_labels_.all()


def test_input_forms_agree_and_fit_repeats():
    model = TriangularChainCRF(n_features=3).fit(CORPUS_X, CORPUS_Y)
    again = TriangularChainCRF(n_features=3).fit(CORPUS_X, CORPUS_Y)
    dense = [np.eye(3)[x[:, 0]] for x in CORPUS_X]
    for name in PARAMS:
        np.testing.assert_array_equal(getattr(model, name), getattr(again, name))
    for other in (dense, [sparse.csr_array(d) for d in dense]):
        np.testing.assert_allclose(model.predict_intent_proba(other),
                                   model.predict_intent_proba(CORPUS_X))


def test_save_and_load(tmp_path):
    model = TriangularChainCRF().fit(CORPUS_X, CORPUS_Y)
    nupyml.save(model, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(loaded.predict_intent_proba(CORPUS_X),
                                  model.predict_intent_proba(CORPUS_X))
    for (a, b), (c, d) in zip(loaded.predict(CORPUS_X), model.predict(CORPUS_X)):
        assert a == c
        np.testing.assert_array_equal(b, d)


ONE = [np.zeros((2, 2))]
BAD_FIT = [
    ([], [], "no sentence"),
    (sparse.csr_array(np.ones((2, 2))), [], "list of sentences"),
    ([np.zeros(2)], [(0, [0, 0])], "2-D"),
    ([np.zeros((0, 2))], [(0, [])], "no token"),
    ([np.full((2, 2), np.nan)], [(0, [0, 1])], "NaN"),
    (ONE, [], "y has 0"),
    (ONE, [(0, [0])], "pair"),
    (ONE, [np.array([0, 1])], "pair"),
    (ONE, [(0, [0, -1])], "integers"),
    (ONE, [(0, [0.0, 1.0])], "integers"),
    (ONE, [(np.nan, [0, 1])], "intent is NaN"),
    (ONE * 2, [(0, [0, 1]), ("a", [0, 1])], "mix"),
]


@pytest.mark.parametrize("X, y, message", BAD_FIT)
def test_bad_training_input(X, y, message):
    with pytest.raises(ValueError, match=message):
        TriangularChainCRF().fit(X, y)


def test_bad_labels_weights_and_prediction_input():
    with pytest.raises(ValueError, match="n_labels=2"):
        TriangularChainCRF(n_labels=2).fit(ONE, [(0, [0, 2])])
    with pytest.raises(ValueError, match="sum to 0"):
        TriangularChainCRF().fit(ONE, [(0, [0, 1])], [np.zeros(2)])
    model = TriangularChainCRF().fit(ONE, [(0, [0, 1])])
    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict([np.zeros((2, 3))])
    with pytest.raises(ValueError, match="no token"):
        model.predict([np.zeros((0, 2))])
    with pytest.raises(Exception, match="(?i)fit"):
        TriangularChainCRF().predict(ONE)


@pytest.mark.parametrize("weights", [
    [np.ones(2)], [np.ones(2), np.ones(1)], [np.ones(3), np.ones(1)], np.ones(2)])
def test_sample_weight_of_the_wrong_shape(weights):
    with pytest.raises(ValueError, match="one weight for each token"):
        TriangularChainCRF().fit(ONE * 2, [(0, [0, 1])] * 2, weights)


def test_one_sentence_of_one_token():
    model = TriangularChainCRF().fit([ids(0)], [("only", np.array([0]))])
    [(intent, labels)] = model.predict([ids(0)])
    assert intent == "only"
    np.testing.assert_array_equal(labels, [0])
    np.testing.assert_allclose(model.predict_intent_proba([ids(0)]), [[1.0]])
