"""Sequence taggers: the chain programs against brute force, the three input
forms, sample weights, scikit-learn, the naive average, hand counts, and a
corpus from a known HMM whose own Viterbi decode is the accuracy ceiling.
"""
import itertools
from collections import Counter

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad
from sklearn.linear_model import LogisticRegression

from nupyml.sequence import (HashedLinearTagger, HMMTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron, _chain)


def brute_force(emit, transitions, start, end, local=False):
    """Enumerate every label path of one sentence: log Z, nodes, edges, best."""
    length, n_labels = emit.shape
    paths = list(itertools.product(range(n_labels), repeat=length))
    scores = np.empty(len(paths))
    for p, path in enumerate(paths):
        if local:
            row = start + emit[0]
            total = row[path[0]] - np.log(np.exp(row).sum())
            for t in range(1, length):
                row = transitions[path[t - 1]] + emit[t]
                total += row[path[t]] - np.log(np.exp(row).sum())
        else:
            total = start[path[0]] + end[path[-1]] + sum(
                emit[t, path[t]] for t in range(length)) + sum(
                transitions[path[t - 1], path[t]] for t in range(1, length))
        scores[p] = total
    log_z = np.log(np.exp(scores).sum())
    probability = np.exp(scores - log_z)
    node = np.zeros((length, n_labels))
    edge = np.zeros((n_labels, n_labels))
    for path, prob in zip(paths, probability):
        for t in range(length):
            node[t, path[t]] += prob
        for t in range(1, length):
            edge[path[t - 1], path[t]] += prob
    return log_z, node, edge, np.array(paths[int(scores.argmax())])


def split(flat, lengths):
    return np.split(flat, np.cumsum(lengths)[:-1])


@pytest.mark.parametrize("local", [False, True])
def test_chain_programs_match_brute_force(local):
    rng = np.random.RandomState(0)
    for case in range(60):
        n_labels = rng.randint(2, 4)
        lengths = rng.randint(1, 5, size=rng.randint(2, 7))
        emissions = rng.normal(size=(lengths.sum(), n_labels))
        transitions = rng.normal(size=(n_labels, n_labels))
        start, end = rng.normal(size=n_labels), rng.normal(size=n_labels)
        if local:
            end = np.zeros(n_labels)
        weights = rng.uniform(0.5, 2.0, size=len(lengths))
        log_z, log_node, edge = _chain.forward_backward(
            emissions, lengths, transitions, start, end, weights, local)
        paths = _chain.viterbi(emissions, lengths, transitions, start, end, local)
        partition = _chain.log_partition(emissions, lengths, transitions, start,
                                         end, local)
        expected_edge = np.zeros((n_labels, n_labels))
        for s, sentence in enumerate(split(emissions, lengths)):
            ref_z, ref_node, ref_edge, ref_path = brute_force(
                sentence, transitions, start, end, local)
            at = np.cumsum(lengths)[s] - lengths[s]
            np.testing.assert_allclose(log_z[s], ref_z, atol=1e-9)
            np.testing.assert_allclose(partition[s], ref_z, atol=1e-9)
            np.testing.assert_allclose(np.exp(log_node[at:at + lengths[s]]),
                                       ref_node, atol=1e-9)
            np.testing.assert_array_equal(paths[s], ref_path)
            expected_edge += weights[s] * ref_edge
        np.testing.assert_allclose(edge, expected_edge, atol=1e-9)


def random_ids(rng, n_sentences, n_features, n_slots=3, max_len=6):
    X = []
    for _ in range(n_sentences):
        ids = rng.randint(0, n_features, size=(rng.randint(1, max_len + 1), n_slots))
        ids[rng.uniform(size=ids.shape) < 0.2] = -1
        X.append(ids.astype(np.int64))
    return X


def random_labels(rng, X, n_labels):
    return [rng.randint(0, n_labels, size=len(s)) for s in X]


def test_crf_gradient_matches_finite_differences():
    rng = np.random.RandomState(1)
    X = random_ids(rng, 5, 6)
    y = random_labels(rng, X, 3)
    weights = [rng.uniform(0.5, 2.0, size=len(s)) for s in X]
    crf = LinearChainCRF(l2=0.7, n_features=6, n_labels=3)
    objective, shapes = crf._objective(crf._corpus(X, y, weights, per_sentence=True))
    theta = rng.normal(size=sum(int(np.prod(s)) for s in shapes))
    error = check_grad(lambda t: objective(t)[0], lambda t: objective(t)[1], theta)
    assert error < 1e-5


def dense_counts(X, n_features):
    out = []
    for ids in X:
        rows = np.zeros((len(ids), n_features))
        for t, row in enumerate(ids):
            for i in row[row >= 0]:
                rows[t, i] += 1
        out.append(rows)
    return out


LINEAR_MODELS = [
    lambda: LinearChainCRF(max_iter=5),
    lambda: StructuredPerceptron(max_iter=3, random_state=0),
    lambda: MEMM(max_iter=5),
    lambda: HashedLinearTagger(max_iter=5),
    lambda: HashedLinearTagger(loss="perceptron", max_iter=2, random_state=0),
]


@pytest.mark.parametrize("make", LINEAR_MODELS)
def test_three_input_forms_agree(make):
    rng = np.random.RandomState(2)
    X = random_ids(rng, 12, 9)
    y = random_labels(rng, X, 3)
    model = make().fit(X, y)
    dense = dense_counts(X, 9)
    forms = [dense, [sparse.csr_matrix(d) for d in dense]]
    for other in forms:
        for a, b in zip(model.emissions(X), model.emissions(other)):
            np.testing.assert_allclose(a, b, atol=1e-10)
        for a, b in zip(model.predict_scores(X), model.predict_scores(other)):
            np.testing.assert_allclose(a, b, atol=1e-10)
        for a, b in zip(model.predict(X), model.predict(other)):
            np.testing.assert_array_equal(a, b)
    narrow = [ids[:, :2] for ids in X]
    padded = [np.hstack([ids[:, :2], np.full((len(ids), 1), -1)]) for ids in X]
    for a, b in zip(model.emissions(narrow), model.emissions(padded)):
        np.testing.assert_allclose(a, b, atol=1e-10)


def test_crf_sentence_weight_equals_repeated_sentence():
    rng = np.random.RandomState(3)
    X = random_ids(rng, 6, 7)
    y = random_labels(rng, X, 3)
    weights = [np.ones(len(s)) for s in X]
    weights[2] = np.full(len(X[2]), 2.0)
    settings = dict(l2=0.5, max_iter=1000, tol=1e-11, n_features=7, n_labels=3)
    weighted = LinearChainCRF(**settings).fit(X, y, weights)
    repeated = LinearChainCRF(**settings).fit(X + [X[2]], y + [y[2]])
    for name in ("weights_", "bias_", "transitions_", "start_", "end_"):
        np.testing.assert_allclose(getattr(weighted, name), getattr(repeated, name),
                                   atol=1e-4)


def test_logistic_token_weight_equals_repeated_token():
    rng = np.random.RandomState(4)
    X = random_ids(rng, 6, 7)
    y = random_labels(rng, X, 3)
    weights = [np.ones(len(s)) for s in X]
    weights[1][0] = 2.0
    settings = dict(l2=0.5, max_iter=1000, tol=1e-11, n_features=7, n_labels=3)
    weighted = HashedLinearTagger(**settings).fit(X, y, weights)
    X2 = X + [X[1][:1]]
    y2 = y + [y[1][:1]]
    repeated = HashedLinearTagger(**settings).fit(X2, y2)
    np.testing.assert_allclose(weighted.weights_, repeated.weights_, atol=1e-4)
    np.testing.assert_allclose(weighted.bias_, repeated.bias_, atol=1e-4)


def test_logistic_matches_scikit_learn():
    rng = np.random.RandomState(5)
    features = rng.normal(size=(240, 6))
    labels = (features @ rng.normal(size=(6, 3)) + rng.normal(size=(240, 3))).argmax(1)
    cuts = np.cumsum(rng.randint(1, 8, size=60))
    cuts = cuts[cuts < 240]
    X, y = np.split(features, cuts), np.split(labels, cuts)
    ours = HashedLinearTagger(l2=2.0, max_iter=1000, tol=1e-10).fit(X, y)
    reference = LogisticRegression(C=0.5, tol=1e-10, max_iter=5000).fit(features, labels)
    ours_proba = np.exp(np.vstack(ours.predict_scores(X)))
    np.testing.assert_allclose(ours_proba, reference.predict_proba(features), atol=1e-3)


def test_structured_perceptron_average_equals_naive_average():
    rng = np.random.RandomState(6)
    n_features, n_labels, n_epochs = 12, 3, 3
    X = random_ids(rng, 10, n_features, max_len=4)
    y = random_labels(rng, X, n_labels)
    token_weights = [rng.choice([1.0, 2.0], size=len(s)) for s in X]
    model = StructuredPerceptron(max_iter=n_epochs, n_features=n_features,
                                 n_labels=n_labels, random_state=0)
    model.fit(X, y, token_weights)

    weights = np.zeros((n_features, n_labels))
    bias, start, end = np.zeros(n_labels), np.zeros(n_labels), np.zeros(n_labels)
    transitions = np.zeros((n_labels, n_labels))
    totals = [np.zeros_like(a) for a in (weights, bias, transitions, start, end)]
    order_rng = np.random.RandomState(0)
    steps = 0
    for _ in range(n_epochs):
        for s in order_rng.permutation(len(X)):
            emit = np.array([bias + sum(weights[i] for i in row if i >= 0)
                             for row in X[s]])
            path = _chain.viterbi(emit, [len(emit)], transitions, start, end)[0]
            scale = token_weights[s].mean()
            for t, row in enumerate(X[s]):
                for i in row[row >= 0]:
                    weights[i, y[s][t]] += scale
                    weights[i, path[t]] -= scale
                bias[y[s][t]] += scale
                bias[path[t]] -= scale
                if t:
                    transitions[y[s][t - 1], y[s][t]] += scale
                    transitions[path[t - 1], path[t]] -= scale
            for array, label, sign in ((start, y[s][0], 1), (start, path[0], -1),
                                       (end, y[s][-1], 1), (end, path[-1], -1)):
                array[label] += sign * scale
            for total, array in zip(totals, (weights, bias, transitions, start, end)):
                total += array
            steps += 1
    for name, total in zip(("weights_", "bias_", "transitions_", "start_", "end_"),
                           totals):
        np.testing.assert_allclose(getattr(model, name), total / steps, atol=1e-9)


def test_online_perceptron_average_equals_naive_average():
    rng = np.random.RandomState(7)
    n_features, n_labels, n_epochs = 10, 3, 3
    X = random_ids(rng, 8, n_features, max_len=4)
    y = random_labels(rng, X, n_labels)
    model = HashedLinearTagger(loss="perceptron", max_iter=n_epochs,
                               n_features=n_features, n_labels=n_labels,
                               random_state=0).fit(X, y)
    rows = np.vstack([np.vstack(dense_counts(X, n_features))])
    labels = np.concatenate(y)
    weights, bias = np.zeros((n_features, n_labels)), np.zeros(n_labels)
    total_w, total_b = np.zeros_like(weights), np.zeros_like(bias)
    order_rng = np.random.RandomState(0)
    steps = 0
    for _ in range(n_epochs):
        for i in order_rng.permutation(len(labels)):
            scores = rows[i] @ weights + bias
            wrong = np.where(np.arange(n_labels) == labels[i], -np.inf, scores).argmax()
            if scores[wrong] >= scores[labels[i]]:
                weights[:, labels[i]] += rows[i]
                weights[:, wrong] -= rows[i]
                bias[labels[i]] += 1
                bias[wrong] -= 1
            total_w += weights
            total_b += bias
            steps += 1
    np.testing.assert_allclose(model.weights_, total_w / steps, atol=1e-9)
    np.testing.assert_allclose(model.bias_, total_b / steps, atol=1e-9)


def test_hmm_tagger_matches_hand_counts():
    alpha, n_labels = 0.5, 2
    # word id, then two suffix ids that live above the word ids
    X = [np.array([[0, 5, 6], [1, 6, 7], [2, 7, -1]]),
         np.array([[0, 5, 6], [3, 8, 6]]),
         np.array([[2, 7, -1], [1, 6, 7], [3, 8, 6]])]
    y = [np.array([0, 1, 1]), np.array([0, 1]), np.array([1, 1, 0])]
    model = HMMTagger(alpha=alpha, n_features=9, n_labels=n_labels).fit(X, y)

    pair = Counter(p for ys in y for p in zip(ys[:-1], ys[1:]))
    first, last = Counter(ys[0] for ys in y), Counter(ys[-1] for ys in y)

    def smoothed(counts):
        total = sum(counts[k] + alpha for k in range(n_labels))
        return np.log([(counts[k] + alpha) / total for k in range(n_labels)])

    for i in range(n_labels):
        np.testing.assert_allclose(
            model.transitions_[i],
            smoothed(Counter({j: pair[(i, j)] for j in range(n_labels)})), atol=1e-12)
    np.testing.assert_allclose(model.start_, smoothed(first), atol=1e-12)
    np.testing.assert_allclose(model.end_, smoothed(last), atol=1e-12)

    word_label = Counter((r[0], l) for xs, ys in zip(X, y) for r, l in zip(xs, ys))
    label_count = Counter(l for ys in y for l in ys)
    n_words = len({r[0] for xs in X for r in xs})
    slot_label = Counter((i, l) for xs, ys in zip(X, y) for r, l in zip(xs, ys)
                         for i in r[1:] if i >= 0)
    slot_total = Counter(l for (_, l), c in slot_label.items() for _ in range(c))
    n_slot_ids = len({i for i, _ in slot_label}) + 1

    def known(word):
        return np.array([np.log((word_label[(word, l)] + alpha)
                                / (label_count[l] + alpha * n_words))
                         for l in range(n_labels)])

    def unknown(slots):
        prior = smoothed(Counter(label_count))
        return prior + np.array([
            sum(np.log((slot_label[(i, l)] + alpha)
                       / (slot_total[l] + alpha * n_slot_ids))
                for i in slots if i >= 0) for l in range(n_labels)])

    for xs, emitted in zip(X, model.emissions(X)):
        for row, got in zip(xs, emitted):
            np.testing.assert_allclose(got, known(row[0]), atol=1e-12)
    unseen = np.array([[4, 5, 8], [4, 99, -1]])
    emitted = model.emissions([unseen])[0]
    np.testing.assert_allclose(emitted[0], unknown([5, 8]), atol=1e-12)
    np.testing.assert_allclose(emitted[1], unknown([99]), atol=1e-12)

    test_sentence = np.array([[0, 5, 6], [4, 5, 8], [3, 8, 6]])
    emit = model.emissions([test_sentence])[0]
    expected = emit.copy()
    expected[1] = unknown([5, 8])
    _, _, _, best = brute_force(expected, model.transitions_, model.start_,
                                model.end_)
    np.testing.assert_array_equal(model.predict([test_sentence])[0], best)


def test_hmm_tagger_rejects_other_forms():
    model = HMMTagger(n_features=4, n_labels=2).fit(
        [np.array([[0, 1], [2, 3]])], [np.array([0, 1])])
    with pytest.raises(TypeError):
        model.predict([np.ones((2, 4))])
    with pytest.raises(TypeError):
        model.predict([sparse.csr_matrix(np.ones((2, 4)))])


def test_memm_with_one_token_per_sentence_equals_logistic():
    rng = np.random.RandomState(8)
    X = random_ids(rng, 80, 10, max_len=1)
    y = random_labels(rng, X, 3)
    settings = dict(l2=1.0, max_iter=2000, tol=1e-11, n_features=10, n_labels=3)
    memm = MEMM(**settings).fit(X, y)
    logistic = HashedLinearTagger(**settings).fit(X, y)
    np.testing.assert_allclose(np.vstack(memm.predict_scores(X)),
                               np.vstack(logistic.predict_scores(X)), atol=1e-4)


def test_memm_scores_are_probabilities():
    rng = np.random.RandomState(9)
    X = random_ids(rng, 20, 10)
    y = random_labels(rng, X, 3)
    memm = MEMM(max_iter=20).fit(X, y)
    for scores in memm.predict_scores(X):
        np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1.0, atol=1e-9)


@pytest.mark.parametrize("name", ["MEMM", "HMMTagger", "AveragedPerceptronTagger",
                                  "memm", "hmm_tagger",
                                  "averaged_perceptron_tagger"])
def test_removed_text_names_do_not_import(name):
    import nupyml.text
    with pytest.raises(ImportError):
        exec(f"from nupyml.text import {name}")
    assert not hasattr(nupyml.text, name)


# --- a corpus from a known HMM -------------------------------------------------

N_LABELS, N_WORDS = 5, 200


def make_hmm_corpus():
    rng = np.random.RandomState(0)
    emission = rng.dirichlet(np.full(N_WORDS, 0.3), size=N_LABELS)
    transition = np.full((N_LABELS, N_LABELS), 0.1 / (N_LABELS - 1))
    np.fill_diagonal(transition, 0.9)
    initial = np.full(N_LABELS, 1.0 / N_LABELS)

    def sample(n):
        words, labels = [], []
        for _ in range(n):
            length = rng.randint(5, 16)
            tags = [rng.choice(N_LABELS, p=initial)]
            for _ in range(length - 1):
                tags.append(rng.choice(N_LABELS, p=transition[tags[-1]]))
            tags = np.array(tags)
            words.append(np.array([rng.choice(N_WORDS, p=emission[t]) for t in tags]))
            labels.append(tags)
        return words, labels

    def features(words):
        """Slot 0 is the word id; slot 1 is the previous word id (or a marker)."""
        return [np.stack([w, np.concatenate(([2 * N_WORDS], N_WORDS + w[:-1]))],
                         axis=1).astype(np.int64) for w in words]

    train_words, train_y = sample(2000)
    test_words, test_y = sample(500)
    return (features(train_words), train_y, features(test_words), test_y,
            test_words, emission, transition, initial)


def test_models_learn_a_known_hmm():
    (X_train, y_train, X_test, y_test, test_words, emission, transition,
     initial) = make_hmm_corpus()
    size = 2 * N_WORDS + 1
    gold = np.concatenate(y_test)
    ceiling_paths = _chain.viterbi(
        np.log(emission.T[np.concatenate(test_words)]),
        [len(w) for w in test_words], np.log(transition), np.log(initial),
        np.zeros(N_LABELS))
    ceiling = float((np.concatenate(ceiling_paths) == gold).mean())
    majority = np.bincount(np.concatenate(y_train)).argmax()
    floor = float((gold == majority).mean())

    models = {
        "HMMTagger": HMMTagger(n_features=size, n_labels=N_LABELS),
        "LinearChainCRF lbfgs": LinearChainCRF(l2=0.01, max_iter=300,
                                               n_features=size, n_labels=N_LABELS),
        "LinearChainCRF adagrad": LinearChainCRF(
            solver="adagrad", l2=0.1, max_iter=30, learning_rate=0.3,
            n_features=size, n_labels=N_LABELS, random_state=0),
        "StructuredPerceptron": StructuredPerceptron(
            max_iter=10, n_features=size, n_labels=N_LABELS, random_state=0),
        "MEMM": MEMM(l2=0.1, n_features=size, n_labels=N_LABELS),
        "HashedLinearTagger logistic": HashedLinearTagger(
            l2=0.1, n_features=size, n_labels=N_LABELS),
        "HashedLinearTagger perceptron": HashedLinearTagger(
            loss="perceptron", max_iter=5, n_features=size, n_labels=N_LABELS,
            random_state=0),
        "HashedLinearTagger passive_aggressive": HashedLinearTagger(
            loss="passive_aggressive", max_iter=5, n_features=size,
            n_labels=N_LABELS, random_state=0),
    }
    accuracy = {name: m.fit(X_train, y_train).score(X_test, y_test)
                for name, m in models.items()}
    print(f"\n{'model':40s} accuracy")
    print(f"{'majority label (floor)':40s} {floor:.4f}")
    for name, value in accuracy.items():
        print(f"{name:40s} {value:.4f}")
    print(f"{'generating HMM Viterbi (ceiling)':40s} {ceiling:.4f}")

    for name, value in accuracy.items():
        assert value > floor + 0.10, name
    assert accuracy["LinearChainCRF lbfgs"] > ceiling - 0.03
    assert accuracy["LinearChainCRF lbfgs"] > accuracy["HashedLinearTagger logistic"]


def test_a_large_score_next_to_padding_gives_finite_edge_marginals():
    """A padded position reads the emission of the next sentence. Its
    exponential must not reach the edge sum."""
    lengths = np.array([1, 2])
    emissions = np.zeros((3, 2))
    emissions[1, 0] = 800.0                    # first token of the long sentence
    zeros = np.zeros(2)
    _, _, edge = _chain.forward_backward(emissions, lengths, np.zeros((2, 2)), zeros, zeros)
    # sentence 2: the first label is 0 with probability 1, the second is uniform
    np.testing.assert_allclose(edge, [[0.5, 0.5], [0.0, 0.0]], atol=1e-12)


def test_logsumexp_of_impossible_scores_is_minus_infinity():
    values = np.array([[-np.inf, -np.inf], [0.0, -np.inf]])
    np.testing.assert_array_equal(_chain.logsumexp(values, axis=1), [-np.inf, 0.0])


def rare_feature_corpus():
    rng = np.random.RandomState(0)
    X, y = [], []
    for _ in range(24):
        length = rng.randint(2, 6)
        X.append(np.column_stack([rng.randint(0, 4, length),
                                  4 + rng.randint(0, 50, length)]).astype(np.int64))
        y.append(rng.randint(0, 3, length))
    return X, y


def test_adagrad_in_mini_batches_minimises_the_same_objective_as_lbfgs():
    """Features that occur in few batches get the whole penalty."""
    X, y = rare_feature_corpus()
    options = dict(l2=2.0, n_features=54, n_labels=3)
    reference = LinearChainCRF(solver="lbfgs", max_iter=2000, tol=1e-12, **options).fit(X, y)
    model = LinearChainCRF(solver="adagrad", batch_size=4, max_iter=300, tol=0,
                           random_state=0, **options).fit(X, y)
    rare = slice(4, None)
    ratio = np.linalg.norm(model.weights_[rare]) / np.linalg.norm(reference.weights_[rare])
    assert ratio == pytest.approx(1.0, abs=0.02)        # it was 2.7 with the lazy penalty
    np.testing.assert_allclose(model.weights_, reference.weights_, atol=0.02)


def test_adagrad_accepts_a_batch_with_no_weight():
    X, y = rare_feature_corpus()
    weights = [np.ones(len(labels)) for labels in y]
    weights[3][:] = 0.0
    model = LinearChainCRF(solver="adagrad", batch_size=1, max_iter=3, n_features=54,
                           n_labels=3, random_state=0).fit(X, y, weights)
    assert np.isfinite(model.weights_).all() and np.isfinite(model.transitions_).all()


EVERY_MODEL = [
    lambda: LinearChainCRF(max_iter=5), lambda: LinearChainCRF(solver="adagrad", max_iter=2),
    lambda: StructuredPerceptron(max_iter=2), lambda: MEMM(max_iter=5),
    lambda: HashedLinearTagger(max_iter=5), lambda: HMMTagger()]


@pytest.mark.parametrize("make", EVERY_MODEL)
@pytest.mark.parametrize("position", [0, 5, 10])
def test_fit_refuses_an_empty_sentence(make, position):
    rng = np.random.RandomState(0)
    X = random_ids(rng, 10, 20)
    y = random_labels(rng, X, 3)
    X.insert(position, np.empty((0, X[0].shape[1]), dtype=np.int64))
    y.insert(position, np.empty(0, dtype=np.int64))
    with pytest.raises(ValueError, match=f"sentence {position} has no token"):
        make().fit(X, y)


def test_predict_accepts_an_empty_sentence():
    rng = np.random.RandomState(0)
    X = random_ids(rng, 6, 20)
    model = LinearChainCRF(max_iter=5, n_features=20).fit(X, random_labels(rng, X, 3))
    empty = np.empty((0, X[0].shape[1]), dtype=np.int64)
    predicted = model.predict([X[0], empty, X[1]])
    assert [len(p) for p in predicted] == [len(X[0]), 0, len(X[1])]
    np.testing.assert_array_equal(predicted[2], model.predict([X[1]])[0])


@pytest.mark.parametrize("loss", ["perceptron", "passive_aggressive"])
def test_the_perceptron_loss_does_not_read_l2(loss):
    rng = np.random.RandomState(0)
    X = random_ids(rng, 10, 20)
    y = random_labels(rng, X, 3)
    if loss == "perceptron":
        a = HashedLinearTagger(loss=loss, l2=0.0, max_iter=3, random_state=0).fit(X, y)
        b = HashedLinearTagger(loss=loss, l2=7.0, max_iter=3, random_state=0).fit(X, y)
        np.testing.assert_array_equal(a.weights_, b.weights_)
    else:
        a = HashedLinearTagger(loss=loss, l2=1e-9, max_iter=3, random_state=0).fit(X, y)
        b = HashedLinearTagger(loss=loss, l2=1e9, max_iter=3, random_state=0).fit(X, y)
        assert np.abs(b.weights_).max() < 1e-6 < np.abs(a.weights_).max()


def test_hmm_token_weight_equals_repeated_sentence():
    rng = np.random.RandomState(0)
    X = [np.column_stack([rng.randint(0, 6, n), 6 + rng.randint(0, 4, n)]).astype(np.int64)
         for n in (3, 4, 2, 5)]
    y = random_labels(rng, X, 3)
    weights = [np.ones(len(labels)) for labels in y]
    weights[1][:] = 2.0
    weighted = HMMTagger(n_features=10, n_labels=3).fit(X, y, weights)
    repeated = HMMTagger(n_features=10, n_labels=3).fit(X + [X[1]], y + [y[1]])
    for name in ("transitions_", "start_", "end_", "word_log_prob_", "slot_log_prob_",
                 "prior_log_prob_"):
        np.testing.assert_allclose(getattr(weighted, name), getattr(repeated, name), atol=1e-12)


def test_hmm_end_count_uses_the_weight_of_the_last_token():
    X = [np.array([[0], [1]]), np.array([[1], [0]])]
    y = [np.array([0, 1]), np.array([1, 0])]
    weights = [np.array([1.0, 3.0]), np.array([1.0, 1.0])]
    model = HMMTagger(alpha=1.0, n_features=2, n_labels=2).fit(X, y, weights)
    # ends: label 1 with weight 3, label 0 with weight 1, add-one smoothing
    np.testing.assert_allclose(np.exp(model.end_), [2 / 6, 4 / 6], atol=1e-12)


def test_hmm_unknown_word_model_counts_only_rare_words():
    """Word 0 occurs 7 times, so its slot id 3 does not feed the unknown-word model."""
    alpha = 1.0
    X = [np.array([[0, 3]])] * 7 + [np.array([[1, 4]]), np.array([[2, 4]])]
    y = [np.array([0])] * 7 + [np.array([1]), np.array([0])]
    model = HMMTagger(alpha=alpha, n_features=5, n_labels=2).fit(X, y)
    # rare tokens: (word 1, slot 4, label 1) and (word 2, slot 4, label 0)
    # distinct slot ids of rare tokens: {4}, plus 1 for the unseen id
    slot_4 = np.log([(1 + alpha) / (1 + 2 * alpha), (1 + alpha) / (1 + 2 * alpha)])
    slot_3 = np.log([alpha / (1 + 2 * alpha), alpha / (1 + 2 * alpha)])
    np.testing.assert_allclose(model.slot_log_prob_[4], slot_4, atol=1e-12)
    np.testing.assert_allclose(model.slot_log_prob_[3], slot_3, atol=1e-12)


def test_hmm_refuses_a_word_id_outside_the_table():
    with pytest.raises(ValueError, match="slot 0 is the word id"):
        HMMTagger(n_features=4).fit([np.array([[7, 1]])], [np.array([0])])


def word_first_corpus(seed, n_sentences=30, n_features=40, n_slots=4):
    """Column 0 is a word id from a small set, so that some words are rare."""
    rng = np.random.RandomState(seed)
    X = random_ids(rng, n_sentences, n_features, n_slots)
    for ids in X:
        ids[:, 0] = rng.randint(0, 12, len(ids))
    return X, random_labels(rng, X, 3)


def move_word(X, word_slot):
    """Swap column 0 with column ``word_slot``: the word id lands in ``word_slot``."""
    order = list(range(X[0].shape[1]))
    order[0], order[word_slot] = order[word_slot], order[0]
    return [ids[:, order] for ids in X]


@pytest.mark.parametrize("word_slot", [1, 2, 3])
def test_hmm_word_slot_equals_word_in_column_zero(word_slot):
    X, y = word_first_corpus(0)
    test, _ = word_first_corpus(1, 20)
    for ids in test:
        ids[::2, 0] = 30 + ids[::2, 1] % 5
    base = HMMTagger(n_features=40, n_labels=3).fit(X, y)
    moved = HMMTagger(n_features=40, n_labels=3, word_slot=word_slot).fit(
        move_word(X, word_slot), y)
    for name in ["word_log_prob_", "slot_log_prob_", "prior_log_prob_", "transitions_",
                 "start_", "end_", "seen_"]:
        np.testing.assert_array_equal(getattr(moved, name), getattr(base, name))
    seen = set(base.seen_.tolist())
    assert sum(int(w) not in seen for ids in test for w in ids[:, 0]) >= 5
    test_moved = move_word(test, word_slot)
    for got, want in zip(moved.predict(test_moved), base.predict(test)):
        np.testing.assert_array_equal(got, want)
    for got, want in zip(moved.predict_scores(test_moved), base.predict_scores(test)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("word_slot", [-1, 3, 1.5])
def test_hmm_refuses_a_word_slot_outside_the_slots(word_slot):
    X, y = word_first_corpus(0, n_slots=3)
    with pytest.raises(ValueError, match="word_slot must be in"):
        HMMTagger(n_features=40, word_slot=word_slot).fit(X, y)


def test_hmm_word_slot_error_names_the_slot():
    with pytest.raises(ValueError, match="slot 1 is the word id"):
        HMMTagger(n_features=4, word_slot=1).fit([np.array([[1, 7]])], [np.array([0])])


def test_memm_token_weight_equals_repeated_sentence():
    rng = np.random.RandomState(0)
    X = random_ids(rng, 8, 12)
    y = random_labels(rng, X, 3)
    weights = [np.ones(len(labels)) for labels in y]
    weights[2][:] = 2.0
    options = dict(l2=1.0, max_iter=2000, tol=1e-12, n_features=12, n_labels=3)
    weighted = MEMM(**options).fit(X, y, weights)
    repeated = MEMM(**options).fit(X + [X[2]], y + [y[2]])
    np.testing.assert_allclose(weighted.weights_, repeated.weights_, atol=1e-4)
    np.testing.assert_allclose(weighted.transitions_, repeated.transitions_, atol=1e-4)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_adagrad_in_mini_batches_applies_the_sentence_weights(batch_size):
    """A sentence weight counts against the corpus, not against its batch."""
    X, y = rare_feature_corpus()
    rng = np.random.RandomState(1)
    weights = [np.full(len(labels), rng.choice([0.05, 1.0, 4.0])) for labels in y]
    options = dict(l2=2.0, n_features=54, n_labels=3)
    weighted = LinearChainCRF(solver="lbfgs", max_iter=2000, tol=1e-12, **options).fit(X, y, weights)
    plain = LinearChainCRF(solver="lbfgs", max_iter=2000, tol=1e-12, **options).fit(X, y)
    model = LinearChainCRF(solver="adagrad", batch_size=batch_size, max_iter=600, tol=0,
                           random_state=0, **options).fit(X, y, weights)
    to_weighted = np.abs(model.weights_ - weighted.weights_).max()
    to_plain = np.abs(model.weights_ - plain.weights_).max()
    assert np.abs(plain.weights_ - weighted.weights_).max() > 0.1
    assert to_weighted < 0.05 < to_plain


@pytest.mark.parametrize("loss, l2, step", [
    ("perceptron", 1.0, 1.0),
    ("passive_aggressive", 1.0, 0.25),      # shortfall 1 / (2 * (|x|^2 + 1)), below the cap 1
    ("passive_aggressive", 10.0, 0.1),      # the cap 1 / l2
])
@pytest.mark.parametrize("token_weight", [1.0, 2.0])
def test_one_online_update_has_the_documented_step(loss, l2, step, token_weight):
    X, y = [np.array([[2]])], [np.array([1])]
    model = HashedLinearTagger(loss=loss, l2=l2, max_iter=1, n_features=4, n_labels=3,
                               random_state=0).fit(X, y, [np.array([token_weight])])
    # all scores are 0, so label 0 is the best wrong label
    expected = np.zeros((4, 3))
    expected[2] = [-step * token_weight, step * token_weight, 0.0]
    np.testing.assert_allclose(model.weights_, expected, atol=1e-12)
    np.testing.assert_allclose(model.bias_, expected[2], atol=1e-12)


@pytest.mark.parametrize("make", LINEAR_MODELS + [
    lambda: LinearChainCRF(solver="adagrad", max_iter=2, random_state=0)])
def test_fit_refuses_sample_weights_that_sum_to_zero(make):
    rng = np.random.RandomState(5)
    X = random_ids(rng, 6, 7)
    y = random_labels(rng, X, 3)
    with pytest.raises(ValueError, match="sample weights sum to 0"):
        make().fit(X, y, [np.zeros(len(s)) for s in X])


def test_hmm_refuses_sample_weights_that_sum_to_zero():
    rng = np.random.RandomState(5)
    X = [np.abs(s) for s in random_ids(rng, 6, 7)]
    y = random_labels(rng, X, 3)
    HMMTagger().fit(X, y)
    with pytest.raises(ValueError, match="sample weights sum to 0"):
        HMMTagger().fit(X, y, [np.zeros(len(s)) for s in X])


@pytest.mark.parametrize("make", EVERY_MODEL)
@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_fit_refuses_a_sample_weight_that_is_negative_or_not_finite(make, bad):
    rng = np.random.RandomState(5)
    X = random_ids(rng, 6, 7)
    y = random_labels(rng, X, 3)
    weights = [np.ones(len(s)) for s in X]
    weights[0][0] = bad
    with pytest.raises(ValueError, match="finite number that is 0 or more"):
        make().fit(X, y, weights)
