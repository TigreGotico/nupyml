"""Export of sequence taggers: onnxruntime, numpy arithmetic written here and
brute force over label paths are the oracles; no expected value comes from the
exporters.
"""
import copy
import hashlib
import itertools
import struct
import warnings

import numpy as np
import onnx
import onnxruntime
import pytest

from nupyml.export import (predict_linear_table, read_linear_table, to_linear_table,
                           to_onnx, write_linear_table)
from nupyml.sequence import (HashedLinearTagger, HMMTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron)

N_FEATURES, N_LABELS = 256, 5


def corpus(seed, n_sentences, max_length=12, n_slots=3):
    """Labels follow a Markov chain; slot 0 is a word of the label, the others noisy."""
    rng = np.random.RandomState(seed)
    X, y = [], []
    for _ in range(n_sentences):
        length = rng.randint(1, max_length + 1)
        labels = [rng.randint(N_LABELS)]
        for _ in range(length - 1):
            labels.append(labels[-1] if rng.rand() < 0.4 else rng.randint(N_LABELS))
        labels = np.array(labels)
        ids = np.empty((length, n_slots), dtype=np.int64)
        ids[:, 0] = labels * 50 + rng.randint(0, 50, length)
        for slot in range(1, n_slots):
            ids[:, slot] = np.where(rng.rand(length) < 0.7, labels * 50 + rng.randint(0, 50, length),
                                    rng.randint(0, N_FEATURES, length))
            ids[rng.rand(length) < 0.15, slot] = -1
        X.append(ids)
        y.append(labels)
    return X, y


TRAIN = corpus(0, 300)
TEST = corpus(1, 200)

MODELS = {
    "logistic": lambda: HashedLinearTagger(loss="logistic", max_iter=30, n_features=N_FEATURES),
    "perceptron": lambda: HashedLinearTagger(loss="perceptron", max_iter=3, n_features=N_FEATURES,
                                             random_state=0),
    "passive_aggressive": lambda: HashedLinearTagger(loss="passive_aggressive", max_iter=3,
                                                     n_features=N_FEATURES, random_state=0),
    "crf": lambda: LinearChainCRF(max_iter=30, n_features=N_FEATURES),
    "structured_perceptron": lambda: StructuredPerceptron(max_iter=3, n_features=N_FEATURES,
                                                          random_state=0),
    "memm": lambda: MEMM(max_iter=30, n_features=N_FEATURES),
}
CHAINS = ["crf", "structured_perceptron", "memm"]
_FITTED = {}


def fitted(name):
    if name not in _FITTED:
        _FITTED[name] = MODELS[name]().fit(*TRAIN)
    return _FITTED[name]


def session(model, **options):
    proto = to_onnx(model, **options)
    onnx.checker.check_model(proto, full_check=True)
    return onnxruntime.InferenceSession(proto.SerializeToString()), proto


def numpy_logits(model, ids):
    """Bias plus the table rows of the ids, summed by a loop."""
    out = np.tile(model.bias_, (len(ids), 1))
    for t, row in enumerate(ids):
        for i in row:
            if 0 <= i < len(model.weights_):
                out[t] += model.weights_[i]
    return out


def sentences():
    """Held-out sentences of 1, 2 and 30 tokens, a long one and a batch."""
    rows = TEST[0]
    one = rows[0][:1]
    two = np.concatenate([rows[1][:1], rows[2][:1]])
    thirty = np.concatenate(rows[:10])[:30]
    batch = np.concatenate(rows[:40])
    all_empty = np.full((4, 3), -1, dtype=np.int64)
    assert (len(one), len(two), len(thirty)) == (1, 2, 30)
    return [one, two, thirty, batch], all_empty


def viterbi_reference(logits, transitions, start, end, local=False):
    """Plain loops over positions, with the best path by backpointers."""
    n_tokens, n_labels = logits.shape

    def normalise(row):
        return row - np.log(np.exp(row).sum()) if local else row

    score = normalise(start + logits[0])
    back = []
    for t in range(1, n_tokens):
        cand = np.array([[score[p] + normalise(transitions[p] + logits[t])[n]
                          for n in range(n_labels)] for p in range(n_labels)])
        back.append(cand.argmax(axis=0))
        score = cand.max(axis=0)
    label = int((score + end).argmax())
    path = [label]
    for step in reversed(back):
        label = int(step[label])
        path.append(label)
    return np.array(path[::-1])


# ----------------------------------------------------------------------------
# ONNX: logits, empty slots, chain outputs
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(MODELS))
def test_logits_equal_emissions(name):
    model = fitted(name)
    run, _ = session(model)
    batches, all_empty = sentences()
    for ids in batches:
        logits = run.run(["logits"], {"features": ids})[0]
        assert logits.dtype == np.float32 and logits.shape == (len(ids), N_LABELS)
        np.testing.assert_allclose(logits, model.emissions([ids])[0], atol=1e-5)
        np.testing.assert_allclose(logits, numpy_logits(model, ids), atol=1e-5)
    logits = run.run(["logits"], {"features": all_empty})[0]
    np.testing.assert_array_equal(logits, np.tile(model.bias_.astype(np.float32), (4, 1)))


@pytest.mark.parametrize("name", list(MODELS))
def test_ids_past_the_table_add_nothing(name):
    model = fitted(name)
    run, _ = session(model)
    ids = np.array([[3, N_FEATURES, -1], [N_FEATURES + 9, 4, 5]], dtype=np.int64)
    np.testing.assert_allclose(run.run(["logits"], {"features": ids})[0],
                               model.emissions([ids])[0], atol=1e-5)
    np.testing.assert_allclose(model.emissions([ids])[0], numpy_logits(model, ids), atol=1e-12)


@pytest.mark.parametrize("name", CHAINS)
def test_chain_outputs_and_viterbi(name):
    model = fitted(name)
    run, proto = session(model)
    names = [o.name for o in run.get_outputs()]
    assert names == ["logits", "transitions", "start", "end"]
    assert {i.name for i in proto.graph.initializer} >= {"transitions_", "start_", "end_"}
    batches, _ = sentences()
    ids = batches[0]
    _, transitions, start, end = run.run(None, {"features": ids})
    np.testing.assert_allclose(transitions, model.transitions_, atol=1e-6)
    np.testing.assert_allclose(start, model.start_, atol=1e-6)
    np.testing.assert_allclose(end, model.end_, atol=1e-6)
    checked = 0
    for sentence in TEST[0]:
        logits = run.run(["logits"], {"features": sentence})[0].astype(np.float64)
        expected = viterbi_reference(logits, transitions, start, end, model.local)
        np.testing.assert_array_equal(expected, model.predict([sentence])[0])
        checked += 1
    assert checked == len(TEST[0])


def test_linear_models_have_no_chain_outputs():
    run, _ = session(fitted("logistic"))
    assert [o.name for o in run.get_outputs()] == ["logits"]


@pytest.mark.parametrize("name", CHAINS)
def test_decode_in_the_graph(name):
    model = fitted(name)
    run, _ = session(model, decode=True)
    assert [o.name for o in run.get_outputs()][-1] == "labels"
    for sentence in TEST[0][:60]:
        labels = run.run(["labels"], {"features": sentence})[0]
        assert labels.dtype == np.int64
        np.testing.assert_array_equal(labels, model.predict([sentence])[0])


def test_decode_of_a_long_input_keeps_the_best_path():
    model = fitted("crf")
    run, _ = session(model, decode=True)
    rows, rng = np.concatenate(TEST[0]), np.random.RandomState(4)

    def score(emit, path):
        return (model.start_[path[0]] + emit[np.arange(len(path)), path].sum()
                + model.transitions_[path[:-1], path[1:]].sum() + model.end_[path[-1]])

    for _ in range(10):
        ids = rows[rng.randint(0, len(rows), 6000)]
        emit = model.emissions([ids])[0]
        got = run.run(["labels"], {"features": ids})[0]
        assert score(emit, got) >= score(emit, model.predict([ids])[0]) - 1e-9


def test_decode_needs_a_chain():
    with pytest.raises(ValueError, match="chain"):
        to_onnx(fitted("logistic"), decode=True)


# ----------------------------------------------------------------------------
# int16 weights
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(MODELS))
def test_int16_logits_within_rounding(name):
    model = fitted(name)
    run, proto = session(model, weights="int16")
    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["n_features"] == str(N_FEATURES) and meta["n_labels"] == str(N_LABELS)
    assert meta["nupyml_class"] == type(model).__name__
    scale = float(meta["scale"])
    peak = np.abs(model.weights_).max()
    assert scale == pytest.approx(peak / 32767, rel=1e-6)
    stored = {i.name: i for i in proto.graph.initializer}
    assert stored["table"].data_type == onnx.TensorProto.INT16
    assert stored["bias"].data_type == onnx.TensorProto.FLOAT
    assert float(onnx.numpy_helper.to_array(stored["scale"])) == pytest.approx(scale)
    batches, _ = sentences()
    n_slots = batches[0].shape[1]
    bound = n_slots * scale / 2 + scale / 2 + 1e-5
    for ids in batches:
        logits = run.run(["logits"], {"features": ids})[0]
        assert np.abs(logits - model.emissions([ids])[0]).max() <= bound


def test_int16_labels_agree_with_float_model():
    model = fitted("logistic")
    run, _ = session(model, weights="int16")
    agree = total = 0
    for ids in TEST[0]:
        labels = run.run(["logits"], {"features": ids})[0].argmax(axis=1)
        agree += int((labels == model.predict([ids])[0]).sum())
        total += len(ids)
    rate = agree / total
    print(f"int16 ONNX agreement with the float model: {agree}/{total} = {rate:.4f}")
    assert rate >= 0.995


def test_int16_on_a_file(tmp_path):
    path = tmp_path / "model.onnx"
    to_onnx(fitted("crf"), path=path, weights="int16")
    run = onnxruntime.InferenceSession(str(path))
    assert [o.name for o in run.get_outputs()] == ["logits", "transitions", "start", "end"]


def shrunk_tagger():
    """A fit whose bias is far past int32 at the scale of its tiny weights."""
    rng = np.random.RandomState(0)
    y = [np.where(rng.rand(len(a)) < 0.97, 0, a) for a in TRAIN[1]]
    return HashedLinearTagger(l2=1e6, max_iter=200, n_features=N_FEATURES).fit(TRAIN[0], y)


def test_int16_keeps_a_bias_far_past_the_weights():
    model = shrunk_tagger()
    assert np.abs(model.bias_).max() / (np.abs(model.weights_).max() / 32767) > 2 ** 31
    run, _ = session(model, weights="int16")
    ids = TEST[0][0]
    logits = run.run(["logits"], {"features": ids})[0]
    assert np.abs(logits - model.emissions([ids])[0]).max() < 1e-4


def test_int16_table_of_zeros_keeps_the_bias():
    model = copy.deepcopy(fitted("logistic"))
    model.weights_ = np.zeros_like(model.weights_)
    run, _ = session(model, weights="int16")
    logits = run.run(["logits"], {"features": TEST[0][3]})[0]
    assert np.abs(logits - model.bias_).max() < 1e-6


def test_bad_weights_option():
    with pytest.raises(ValueError, match="weights"):
        to_onnx(fitted("crf"), weights="int8")


# ----------------------------------------------------------------------------
# HMMTagger
# ----------------------------------------------------------------------------

def test_hmm_logits_equal_emissions():
    X, y = TRAIN
    model = HMMTagger(n_features=N_FEATURES).fit(X, y)
    seen = set(model.seen_.tolist())
    run, _ = session(model, decode=True)
    unseen_word = next(w for w in range(N_FEATURES) if w not in seen)
    probes = [np.array([[unseen_word, 3, -1], [unseen_word, 200, 201]], dtype=np.int64),
              np.array([[int(model.seen_[0]), 3, 4]], dtype=np.int64),
              np.array([[N_FEATURES + 5, 9, N_FEATURES + 7]], dtype=np.int64)]
    probes += [sentence for sentence in TEST[0]]
    n_unseen = 0
    for ids in probes:
        n_unseen += sum(int(w) not in seen for w in ids[:, 0])
        out = run.run(["logits", "labels"], {"features": ids})
        np.testing.assert_allclose(out[0], model.emissions([ids])[0], atol=1e-5)
        np.testing.assert_array_equal(out[1], model.predict([ids])[0])
    assert n_unseen >= 3


@pytest.mark.parametrize("word_slot", [1, 2])
def test_hmm_word_slot_logits_equal_word_in_column_zero(word_slot):
    X, y = TRAIN
    order = [1, 2]
    order.insert(word_slot, 0)
    base = HMMTagger(n_features=N_FEATURES).fit(X, y)
    moved = HMMTagger(n_features=N_FEATURES, word_slot=word_slot).fit(
        [ids[:, order] for ids in X], y)
    run_base, _ = session(base, decode=True)
    run_moved, _ = session(moved, decode=True)
    seen = set(base.seen_.tolist())
    probes = [np.array([[w, 3, -1], [w, 200, 201], [N_FEATURES + 5, 9, N_FEATURES + 7]],
                       dtype=np.int64)
              for w in [next(w for w in range(N_FEATURES) if w not in seen),
                        int(base.seen_[0])]]
    probes += list(TEST[0])
    n_unseen = 0
    for ids in probes:
        n_unseen += sum(int(w) not in seen for w in ids[:, 0])
        want = run_base.run(["logits", "labels"], {"features": ids})
        got = run_moved.run(["logits", "labels"], {"features": ids[:, order]})
        np.testing.assert_allclose(got[0], want[0], atol=1e-5)
        np.testing.assert_allclose(got[0], moved.emissions([ids[:, order]])[0], atol=1e-5)
        np.testing.assert_array_equal(got[1], want[1])
    assert n_unseen >= 3


def test_hmm_without_smoothing_has_no_nan_logits():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = HMMTagger(alpha=0.0, n_features=N_FEATURES).fit(*TRAIN)
        want = model.emissions([TEST[0][3]])[0]
    assert np.isneginf(want).any()
    run, _ = session(model)
    got = run.run(["logits"], {"features": TEST[0][3]})[0]
    assert not np.isnan(got).any()
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
    finite = np.isfinite(want)
    np.testing.assert_allclose(got[finite], want[finite], atol=1e-5)


def test_hmm_known_word_ignores_other_slots():
    model = HMMTagger(n_features=N_FEATURES).fit(*TRAIN)
    run, _ = session(model)
    word = int(model.seen_[0])
    a = run.run(["logits"], {"features": np.array([[word, 1, 2]], dtype=np.int64)})[0]
    b = run.run(["logits"], {"features": np.array([[word, 90, -1]], dtype=np.int64)})[0]
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a[0], model.word_log_prob_[word], atol=1e-5)


# ----------------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------------

def test_unfitted_and_unsupported():
    with pytest.raises(RuntimeError, match="not fitted"):
        to_onnx(HashedLinearTagger())
    with pytest.raises(TypeError, match="dict"):
        to_onnx({})
    with pytest.raises(TypeError, match="HMMTagger"):
        to_linear_table(HMMTagger(n_features=N_FEATURES).fit(*TRAIN))
    with pytest.raises(RuntimeError, match="not fitted"):
        to_linear_table(MEMM())


# ----------------------------------------------------------------------------
# the integer table
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["logistic", "crf", "memm"])
def test_table_layout(name):
    model = fitted(name)
    blob, row = to_linear_table(model)
    assert len(blob) == 2 * N_FEATURES * N_LABELS
    scale = row["scale"]
    assert row["kind"] == "linear" and row["dtype"] == "int16" and row["byte_order"] == "little"
    assert (row["n_features"], row["n_labels"]) == (N_FEATURES, N_LABELS)
    assert row["sha256"] == hashlib.sha256(blob).hexdigest()
    rng = np.random.RandomState(3)
    for _ in range(50):
        i, label = rng.randint(N_FEATURES), rng.randint(N_LABELS)
        (value,) = struct.unpack_from("<h", blob, 2 * (i * N_LABELS + label))
        assert value == round(model.weights_[i, label] / scale)
    assert row["bias"] == [round(b / scale) for b in model.bias_]
    assert ("transitions" in row) == (name != "logistic")
    if name != "logistic":
        assert row["transitions"] == [[round(v / scale) for v in r] for r in model.transitions_]
        assert row["start"] == [round(v / scale) for v in model.start_]
        assert row["end"] == [round(v / scale) for v in model.end_]


def test_table_write_and_read(tmp_path):
    model = fitted("crf")
    path = tmp_path / "tagger.bin"
    row = write_linear_table(model, path)
    weights, back = read_linear_table(path)
    blob, expected = to_linear_table(model)
    assert path.read_bytes() == blob
    assert back == row == expected
    np.testing.assert_array_equal(
        weights, np.array([struct.unpack_from("<h", blob, 2 * k)[0]
                           for k in range(N_FEATURES * N_LABELS)]).reshape(N_FEATURES, N_LABELS))
    path.write_bytes(blob[:-2] + b"\x01\x00")
    with pytest.raises(ValueError, match="sha256"):
        read_linear_table(path)


def integer_labels(weights, row, ids):
    """Python-int loops over tokens and slots; the lowest label wins a tie."""
    table = weights.tolist()
    labels = []
    for token in ids:
        scores = list(row["bias"])
        for i in token:
            if 0 <= i < len(table):
                for label in range(len(scores)):
                    scores[label] += table[i][label]
        best = 0
        for label in range(1, len(scores)):
            if scores[label] > scores[best]:
                best = label
        labels.append(best)
    return labels


def test_predict_linear_table_matches_integer_loops():
    blob, row = to_linear_table(fitted("logistic"))
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    predicted = predict_linear_table(weights, row, TEST[0])
    tokens = 0
    for ids, labels in zip(TEST[0], predicted):
        assert labels.tolist() == integer_labels(weights, row, ids)
        tokens += len(ids)
    assert tokens == sum(len(s) for s in TEST[0])


def test_integer_viterbi_equals_brute_force():
    model = fitted("crf")
    blob, row = to_linear_table(model)
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    transitions, start, end = row["transitions"], row["start"], row["end"]
    short = [s for s in TEST[0] if len(s) <= 4]
    assert len(short) >= 20
    for ids in short:
        emit = [[row["bias"][label] + sum(int(weights[i][label]) for i in token if 0 <= i)
                 for label in range(N_LABELS)] for token in ids]

        def total(path):
            return (start[path[0]] + end[path[-1]] + sum(emit[t][p] for t, p in enumerate(path))
                    + sum(transitions[a][b] for a, b in zip(path, path[1:])))

        paths = list(itertools.product(range(N_LABELS), repeat=len(ids)))
        best_score = max(total(p) for p in paths)
        winners = [p for p in paths if total(p) == best_score]
        (labels,) = predict_linear_table(weights, row, [ids])
        assert total(tuple(labels)) == best_score
        if len(winners) == 1:
            assert tuple(labels) == winners[0]


@pytest.mark.parametrize("name", ["logistic", "crf", "structured_perceptron"])
def test_table_labels_agree_with_float_model(name):
    model = fitted(name)
    blob, row = to_linear_table(model)
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    integer = np.concatenate(predict_linear_table(weights, row, TEST[0]))
    floating = np.concatenate(model.predict(TEST[0]))
    rate = float((integer == floating).mean())
    print(f"integer table agreement with the float model ({name}): "
          f"{int((integer == floating).sum())}/{len(floating)} = {rate:.4f}")
    assert rate >= 0.995


def test_tie_goes_to_the_lowest_label():
    weights = np.array([[5, 5, 1], [2, 7, 7]], dtype=np.int16)
    row = {"bias": [0, 0, 0]}
    labels = predict_linear_table(weights, row, [np.array([[0, -1], [1, -1], [0, 1]])])[0]
    assert labels.tolist() == [0, 1, 1]


def test_tie_in_viterbi_goes_to_the_lowest_label():
    weights = np.zeros((1, 3), dtype=np.int16)
    row = {"bias": [0, 0, 0], "transitions": [[0] * 3] * 3, "start": [0] * 3, "end": [0] * 3,
           "local": False}
    (labels,) = predict_linear_table(weights, row, [np.array([[0], [0], [0]])])
    assert labels.tolist() == [0, 0, 0]


@pytest.mark.parametrize("name", ["logistic", "crf"])
def test_table_decoder_returns_nothing_for_an_empty_sentence(name):
    model = fitted(name)
    blob, row = to_linear_table(model)
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    X = [np.zeros((0, 3), np.int64), TEST[0][0], np.zeros((0, 3), np.int64)]
    got = predict_linear_table(weights, row, X)
    want = model.predict(X)
    assert [g.tolist() for g in got] == [w.tolist() for w in want]
    assert got[0].dtype.kind == "i" and len(got[0]) == 0


def test_zero_table_takes_the_scale_from_the_bias():
    model = copy.deepcopy(fitted("crf"))
    model.weights_ = np.zeros_like(model.weights_)
    blob, row = to_linear_table(model)
    biggest = max(np.abs(a).max() for a in (model.bias_, model.transitions_, model.start_,
                                           model.end_))
    assert row["scale"] == pytest.approx(biggest / 32767)
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    got = predict_linear_table(weights, row, TEST[0])
    assert np.concatenate(got).tolist() == np.concatenate(model.predict(TEST[0])).tolist()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("field", ["weights_", "bias_"])
def test_non_finite_weights_are_refused(field, bad):
    model = copy.deepcopy(fitted("logistic"))
    getattr(model, field).flat[3] = bad
    with pytest.raises(ValueError, match="not finite"):
        to_linear_table(model)
    with pytest.raises(ValueError, match="not finite"):
        to_onnx(model)


def test_a_tagger_takes_no_example_input(tmp_path):
    path = tmp_path / "model.onnx"
    with pytest.raises(TypeError, match="path="):
        to_onnx(fitted("crf"), path)
    for name in ("input_names", "output_names", "dynamic_axes"):
        with pytest.raises(TypeError, match=name):
            to_onnx(fitted("crf"), **{name: ["x"]})
    assert not path.exists()
    to_onnx(fitted("crf"), path=path)
    assert path.exists()


def test_memm_table_has_no_integer_decoder():
    blob, row = to_linear_table(fitted("memm"))
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    assert row["local"] is True
    with pytest.raises(NotImplementedError):
        predict_linear_table(weights, row, TEST[0][:1])


def test_a_large_bias_does_not_coarsen_the_weights(tmp_path):
    """The scale comes from the weights alone, and the bias is a wider integer."""
    model = copy.deepcopy(fitted(next(iter(MODELS))))
    peak = np.abs(model.weights_).max()
    model.bias_ = np.linspace(-40.0, 40.0, N_LABELS) * peak
    blob, row = to_linear_table(model)
    assert row["scale"] == pytest.approx(peak / 32767)
    assert max(abs(v) for v in row["bias"]) == round(40.0 * 32767)
    weights = np.frombuffer(blob, dtype="<i2")
    assert np.abs(weights).max() == 32767

    proto = to_onnx(model, weights="int16")
    stored = {i.name: onnx.numpy_helper.to_array(i) for i in proto.graph.initializer}
    assert stored["bias"].dtype == np.float32
    assert np.abs(stored["table"]).max() == 32767


def test_int16_file_and_byte_string_hold_the_same_integers():
    model = copy.deepcopy(fitted("logistic"))
    rng = np.random.default_rng(0)
    for _ in range(20):
        model.weights_ = rng.standard_normal(model.weights_.shape) * rng.uniform(0.01, 100.0)
        blob, row = to_linear_table(model)
        proto = to_onnx(model, weights="int16")
        table = onnx.numpy_helper.to_array(
            next(i for i in proto.graph.initializer if i.name == "table"))
        expected = np.frombuffer(blob, "<i2").reshape(row["n_features"], row["n_labels"])
        np.testing.assert_array_equal(table[:-1], expected)
        assert not table[-1].any()


@pytest.mark.parametrize("part", ["bias_", "transitions_", "start_", "end_"])
def test_table_refuses_a_value_that_does_not_fit_the_scale(part):
    model = copy.deepcopy(fitted("crf"))
    model.weights_ = model.weights_ * 1e-30
    getattr(model, part).flat[1] = 1.0
    with pytest.raises(ValueError, match="above 2\\^53"):
        to_linear_table(model)


def test_table_keeps_a_value_at_the_limit_and_refuses_the_next_one():
    model = copy.deepcopy(fitted("logistic"))
    model.weights_ = np.zeros_like(model.weights_)
    model.weights_[0, 0] = 32767.0
    model.bias_ = np.zeros_like(model.bias_)
    model.bias_[0], model.bias_[1] = 2.0 ** 53, -(2.0 ** 53)
    _, row = to_linear_table(model)
    assert row["scale"] == 1.0
    assert row["bias"][:2] == [2 ** 53, -(2 ** 53)]
    model.bias_[0] = 2.0 ** 53 + 2
    with pytest.raises(ValueError, match="above 2\\^53"):
        to_linear_table(model)


@pytest.mark.parametrize("part", ["transitions_", "start_", "end_"])
def test_table_refuses_a_chain_value_that_is_not_finite(part):
    model = copy.deepcopy(fitted("crf"))
    getattr(model, part).flat[1] = -np.inf
    with pytest.raises(ValueError, match="chain values"):
        to_linear_table(model)
    run, _ = session(model, decode=True)
    ids = TEST[0][0]
    np.testing.assert_array_equal(run.run(["labels"], {"features": ids})[0], model.predict([ids])[0])


def exact_path(weights, row, ids):
    """Viterbi in Python integers: the lowest label wins a tie. Returns the labels and the best score."""
    table = weights.tolist()
    n = len(row["bias"])
    emits = [[row["bias"][k] + sum(table[i][k] for i in token if 0 <= i < len(table))
              for k in range(n)] for token in ids.tolist()]
    best = [row["start"][k] + emits[0][k] for k in range(n)]
    back = []
    for emit in emits[1:]:
        step, new = [], []
        for k in range(n):
            candidates = [best[j] + row["transitions"][j][k] for j in range(n)]
            top = max(candidates)
            step.append(candidates.index(top))
            new.append(top + emit[k])
        back.append(step)
        best = new
    final = [best[k] + row["end"][k] for k in range(n)]
    label = final.index(max(final))
    path = [label]
    for step in reversed(back):
        label = step[label]
        path.append(label)
    return path[::-1], max(final)


def test_table_path_score_past_int64_keeps_the_labels():
    model = copy.deepcopy(fitted("crf"))
    model.weights_ = model.weights_ * 2.5e-12
    blob, row = to_linear_table(model)
    weights = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS)
    ids = np.concatenate(TEST[0] + TRAIN[0])
    want, score = exact_path(weights, row, ids)
    assert score > 2 ** 63
    assert predict_linear_table(weights, row, [ids])[0].tolist() == want
