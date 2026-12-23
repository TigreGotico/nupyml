"""Recurrent lengths, the CRF layer and the neural sequence tagger.

Expected values come from the LSTM, GRU and RNN operators of onnxruntime, from
enumeration of every label path, from ``scipy.signal.correlate``, from finite
differences, and from runs of one unpadded sentence at a time.
"""
from itertools import product

import numpy as np
import pytest
from onnx import TensorProto, helper
from scipy.signal import correlate
from scipy.special import logsumexp

import onnx_models
from nupyml import nn
from nupyml.autograd import Tensor, gradcheck, no_grad
from nupyml.export import load_onnx, to_onnx

N, T, D, H, K = 4, 6, 3, 5, 3
LENGTHS = np.array([6, 1, 4, 5])
LIVE = np.arange(T) < LENGTHS[:, None]
CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
# Gate blocks of a nupyml weight in the order of the ONNX operator:
# LSTM i, f, g, o -> i, o, f, c; GRU r, z, n -> z, r, h.
BLOCKS = {"rnn": [0], "gru": [1, 0, 2], "lstm": [0, 3, 1, 2]}


def rng(seed=0):
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------------
# recurrent layers against onnxruntime
# ----------------------------------------------------------------------------

def _operator(name, layers, x, lengths, direction, initial=None):
    """Y as (N, T, directions * H) and the final states of the ONNX operator ``name``."""
    def blocks(array):
        return np.concatenate([array[b * H:(b + 1) * H] for b in BLOCKS[name]])

    weights = {
        "W": np.stack([blocks(m.W_ih.data.T) for m in layers]),
        "R": np.stack([blocks(m.W_hh.data.T) for m in layers]),
        "B": np.stack([np.concatenate([blocks(m.b.data), np.zeros(m.b.data.size)])
                       for m in layers])}
    feed = {"X": x.transpose(1, 0, 2), **weights}
    states = ["h", "c"] if name == "lstm" else ["h"]
    if initial is not None:
        feed.update({f"{s}0": value[None] for s, value in zip(states, initial)})
    feed = {k: v.astype(np.float32) for k, v in feed.items()}
    feed["lens"] = np.asarray(lengths, dtype=np.int32)
    attrs = {"hidden_size": H, "direction": direction}
    if name == "gru":
        attrs["linear_before_reset"] = 1
    inputs = ["X", "W", "R", "B", "lens"] + [f"{s}0" for s in states if initial is not None]
    outputs = ["Y"] + [f"Y_{s}" for s in states]
    graph = helper.make_graph(
        [helper.make_node(name.upper(), inputs, outputs, **attrs)], "oracle",
        [helper.make_tensor_value_info(k, TensorProto.INT32 if k == "lens" else TensorProto.FLOAT,
                                       v.shape) for k, v in feed.items()],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outputs])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    proto.ir_version = 9
    y, *final = onnx_models.session(proto).run(None, feed)
    # Y is (T, directions, N, H)
    return y.transpose(2, 0, 1, 3).reshape(x.shape[0], x.shape[1], -1), [f[0] for f in final]


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("lengths", [None, LENGTHS])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name", sorted(CELLS))
def test_a_recurrent_layer_equals_the_onnx_operator(name, reverse, lengths, initial):
    layer = CELLS[name](D, H, rng=0)
    layer.b.data = rng(1).normal(size=layer.b.shape)
    x = rng(2).normal(size=(N, T, D))
    states = [rng(3).normal(size=(N, H)), rng(4).normal(size=(N, H))][:2 if name == "lstm" else 1]
    start = None
    if initial:
        start = tuple(Tensor(s) for s in states) if name == "lstm" else Tensor(states[0])
    out, final = layer(Tensor(x), start, lengths=lengths, reverse=reverse)
    want, want_final = _operator(name, [layer], x, [T] * N if lengths is None else lengths,
                                 "reverse" if reverse else "forward",
                                 states if initial else None)
    np.testing.assert_allclose(out.data, want, atol=1e-6)
    final = final if name == "lstm" else (final,)
    assert len(final) == len(want_final)
    for got, expected in zip(final, want_final):
        np.testing.assert_allclose(got.data, expected, atol=1e-6)


@pytest.mark.parametrize("lengths", [None, LENGTHS])
@pytest.mark.parametrize("name", sorted(CELLS))
def test_bidirectional_equals_the_onnx_operator(name, lengths):
    layer = nn.Bidirectional(D, H, cell=name, rng=0)
    x = rng(2).normal(size=(N, T, D))
    want, _ = _operator(name, [layer.fwd, layer.bwd], x, [T] * N if lengths is None else lengths,
                        "bidirectional")
    np.testing.assert_allclose(layer(Tensor(x), lengths=lengths).data, want, atol=1e-6)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("lengths", [None, LENGTHS])
@pytest.mark.parametrize("name", sorted(CELLS))
def test_recurrent_gradients_match_finite_differences(name, lengths, reverse):
    layer = CELLS[name](D, H, rng=0)
    x = Tensor(rng(2).normal(size=(N, T, D)), requires_grad=True)
    h0 = Tensor(rng(3).normal(size=(N, H)), requires_grad=True)
    c0 = Tensor(rng(4).normal(size=(N, H)), requires_grad=True)
    weigh_out, weigh_state = rng(5).normal(size=(N, T, H)), rng(6).normal(size=(N, H))

    def loss(*_):
        start = (h0, c0) if name == "lstm" else h0
        out, final = layer(x, start, lengths=lengths, reverse=reverse)
        total = (out * weigh_out).sum()
        for state in final if name == "lstm" else (final,):
            total = total + (state * weigh_state).sum()
        return total

    inputs = [x, h0, layer.W_ih, layer.W_hh, layer.b] + ([c0] if name == "lstm" else [])
    assert gradcheck(loss, inputs, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name, batch, shapes", [
    ("lstm", N, [(1, H), (1, H)]),
    ("lstm", N, [(H,), (H,)]),
    ("lstm", N, [(1, H), (N, H)]),
    ("lstm", N, [(N, H), (H,)]),
    ("lstm", 1, [(N, H), (N, H)]),
    ("gru", N, [(1, H)]),
    ("rnn", N, [(1, H)]),
    ("rnn", N, [(H,)]),
])
def test_an_initial_state_broadcasts_over_the_batch(name, batch, shapes, reverse):
    layer = CELLS[name](D, H, rng=0)
    x = Tensor(rng(2).normal(size=(batch, T, D)), requires_grad=True)
    states = [Tensor(rng(3 + k).normal(size=shape), requires_grad=True)
              for k, shape in enumerate(shapes)]

    def run():
        out, final = layer(x, tuple(states) if name == "lstm" else states[0], reverse=reverse)
        return out, final if name == "lstm" else (final,)

    out, final = run()
    want, want_final = _operator(
        name, [layer], np.broadcast_to(x.data, (N, T, D)), [T] * N,
        "reverse" if reverse else "forward",
        [np.broadcast_to(state.data, (N, H)) for state in states])
    for actual, expected in zip((out, *final), (want, *want_final)):
        np.testing.assert_allclose(actual.data, expected, atol=1e-5)

    def loss(*_):
        out, final = run()
        total = (out * rng(5).normal(size=out.shape)).sum()
        for state in final:
            total = total + (state * rng(6).normal(size=state.shape)).sum()
        return total

    assert gradcheck(loss, [x, *states, layer.W_ih, layer.W_hh, layer.b], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", sorted(CELLS))
def test_padding_changes_no_output_and_no_gradient(name):
    grads = []
    for padding in (0.0, np.nan):
        layer = nn.Bidirectional(D, H, cell=name, rng=0)
        x = np.where(LIVE[:, :, None], rng(2).normal(size=(N, T, D)), padding)
        x = Tensor(x, requires_grad=True)
        out = layer(x, lengths=LENGTHS)
        assert np.array_equal(out.data[~LIVE], np.zeros((int((~LIVE).sum()), 2 * H)))
        (out * out).sum().backward()
        assert np.array_equal(x.grad[~LIVE], np.zeros((int((~LIVE).sum()), D)))
        grads.append([out.data, x.grad] + [p.grad for p in layer.parameters()])
    assert all(np.array_equal(a, b) for a, b in zip(*grads))


def _tape(tensor):
    nodes, pending = {}, [tensor]
    while pending:
        node = pending.pop()
        if id(node) not in nodes:
            nodes[id(node)] = node
            pending.extend(node._prev)
    return [n._op for n in nodes.values() if n._prev]


@pytest.mark.parametrize("lengths", [False, True])
def test_the_lstm_puts_one_node_on_the_tape_for_each_time_step(lengths):
    counts = {}
    for steps in (4, 9):
        x = Tensor(rng().normal(size=(2, steps, D)))
        out, _ = nn.LSTM(D, H, rng=0)(x, lengths=[steps, 2] if lengths else None)
        counts[steps] = _tape(out)
        assert counts[steps].count("lstm_step") == steps
    assert len(counts[9]) - len(counts[4]) == 9 - 4


@pytest.mark.parametrize("name", sorted(CELLS))
def test_float32_stays_float32_with_lengths(name):
    layer = CELLS[name](D, H, rng=0).astype(np.float32)
    x = Tensor(rng().normal(size=(N, T, D)).astype(np.float32), requires_grad=True)
    out, _ = layer(x, lengths=LENGTHS)
    out.sum().backward()
    assert {out.dtype, x.grad.dtype, layer.W_hh.grad.dtype} == {np.dtype(np.float32)}


@pytest.mark.parametrize("lengths", [[6, 0, 4, 5], [7, 1, 4, 5], [6, 1, 4], [6.0, 1.0, 4.0, 5.0]])
def test_wrong_lengths_are_refused(lengths):
    x = Tensor(np.zeros((N, T, D)))
    with pytest.raises(ValueError, match="lengths"):
        nn.LSTM(D, H, rng=0)(x, lengths=lengths)
    with pytest.raises(ValueError, match="lengths"):
        nn.CRF(D).decode(x, lengths=lengths)


# ----------------------------------------------------------------------------
# CRF against enumeration of every path
# ----------------------------------------------------------------------------

def _crf(seed=0):
    crf = nn.CRF(K)
    for i, p in enumerate((crf.transitions, crf.start, crf.end)):
        p.data = rng(seed + i).normal(size=p.shape)
    return crf


def _path_scores(crf, emissions):
    """``{path: score}`` over every label path of one sentence, one term at a time."""
    scores = {}
    for path in product(range(K), repeat=len(emissions)):
        score = crf.start.data[path[0]] + crf.end.data[path[-1]]
        score += sum(emissions[t][label] for t, label in enumerate(path))
        score += sum(crf.transitions.data[a][b] for a, b in zip(path, path[1:]))
        scores[path] = score
    return scores


def _crf_batch():
    return rng(10).normal(size=(N, T, K)), rng(11).integers(0, K, size=(N, T))


@pytest.mark.parametrize("lengths", [None, LENGTHS])
def test_crf_loss_equals_the_enumeration_of_every_path(lengths):
    crf, (emissions, labels) = _crf(), _crf_batch()
    losses = []
    for row, size in enumerate([T] * N if lengths is None else lengths):
        scores = _path_scores(crf, emissions[row, :size])
        losses.append(logsumexp(list(scores.values())) - scores[tuple(labels[row, :size])])
    np.testing.assert_allclose(crf(Tensor(emissions), labels, lengths).data, np.mean(losses),
                               rtol=1e-12)
    crf.reduction = "sum"
    np.testing.assert_allclose(crf(Tensor(emissions), labels, lengths).data, np.sum(losses),
                               rtol=1e-12)


@pytest.mark.parametrize("lengths", [None, LENGTHS])
def test_crf_decode_equals_the_best_enumerated_path(lengths):
    crf, (emissions, _) = _crf(), _crf_batch()
    want = []
    for row, size in enumerate([T] * N if lengths is None else lengths):
        scores = _path_scores(crf, emissions[row, :size])
        want.append(list(max(scores, key=scores.get)))
    assert [path.tolist() for path in crf.decode(Tensor(emissions), lengths)] == want


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_crf_gradients_match_finite_differences(reduction):
    crf, (emissions, labels) = _crf(), _crf_batch()
    crf.reduction = reduction
    emissions = Tensor(emissions, requires_grad=True)
    assert gradcheck(lambda *_: crf(emissions, labels, LENGTHS) * 1.7,
                     [emissions, crf.transitions, crf.start, crf.end], rtol=1e-6, atol=1e-8)


def test_crf_reads_neither_padded_emissions_nor_padded_labels():
    crf, (emissions, labels) = _crf(), _crf_batch()
    want = crf(Tensor(emissions), labels, LENGTHS).data
    emissions[~LIVE], labels[~LIVE] = np.nan, -100
    assert crf(Tensor(emissions), labels, LENGTHS).data == want


def test_crf_refuses_a_label_outside_the_label_set_and_an_unknown_reduction():
    crf, (emissions, labels) = _crf(), _crf_batch()
    for wrong in (-1, K):
        labels[0, 2] = wrong
        with pytest.raises(ValueError, match="label"):
            crf(Tensor(emissions), labels, LENGTHS)
    with pytest.raises(ValueError, match="reduction"):
        nn.CRF(K, reduction="none")


def test_crf_keeps_float32():
    crf, (emissions, labels) = _crf().astype(np.float32), _crf_batch()
    emissions = Tensor(emissions.astype(np.float32), requires_grad=True)
    loss = crf(emissions, labels, LENGTHS)
    loss.backward()
    assert {loss.dtype, emissions.grad.dtype, crf.transitions.grad.dtype} == {np.dtype(np.float32)}


# ----------------------------------------------------------------------------
# SequenceTagger
# ----------------------------------------------------------------------------

CHARS = {"num_chars": 9, "char_dim": 4, "char_filters": 6}


def _tagger(**kwargs):
    settings = {"num_words": 12, "num_labels": K, "embed_dim": 4, "hidden_size": 5, "rng": 0}
    return nn.SequenceTagger(**{**settings, **kwargs})


def _word_batch():
    words = rng(20).integers(0, 12, size=(N, T))
    chars = rng(21).integers(1, 9, size=(N, T, 7))
    chars[np.arange(7) >= rng(22).integers(1, 8, size=(N, T))[:, :, None]] = 0
    return words, chars


def test_the_character_features_equal_a_scipy_correlation():
    tagger = _tagger(**CHARS, char_kernel=3)
    _, chars = _word_batch()
    got = tagger.char_features(chars).data
    table, conv = tagger.char_embedding.weight.data, tagger.char_conv
    kernels = conv.weight.data.reshape(3, 4, 6)
    for n, t in product(range(N), range(T)):
        letters = table[chars[n, t][chars[n, t] > 0]]
        padded = np.vstack([np.zeros(4), letters, np.zeros(4)])
        want = [max(0.0, correlate(padded, kernels[:, :, f], mode="valid").max()
                    + conv.bias.data[f]) for f in range(6)]
        np.testing.assert_allclose(got[n, t], want, atol=1e-12)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("crf", [True, False])
@pytest.mark.parametrize("chars", [False, True])
def test_a_padded_batch_equals_one_sentence_at_a_time(cell, crf, chars):
    tagger = _tagger(cell=cell, crf=crf, num_layers=2, **(CHARS if chars else {}))
    words, letters = _word_batch()
    letters = letters if chars else None
    scores = tagger(words, letters, LENGTHS).data
    paths = tagger.predict(words, letters, LENGTHS)
    for row, size in enumerate(LENGTHS):
        one = words[row:row + 1, :size], None if letters is None else letters[row:row + 1, :size]
        np.testing.assert_allclose(tagger(*one).data[0], scores[row, :size], atol=1e-12)
        assert tagger.predict(*one)[0].tolist() == paths[row].tolist()
        assert len(paths[row]) == size


@pytest.mark.parametrize("crf", [True, False])
def test_every_parameter_of_the_tagger_has_the_gradient_of_its_loss(crf):
    tagger = _tagger(crf=crf, **CHARS)
    words, chars = _word_batch()
    labels = rng(23).integers(0, K, size=(N, T))
    labels[~LIVE] = -100
    assert gradcheck(lambda *_: tagger.loss(words, labels, chars, LENGTHS), tagger.parameters(),
                     rtol=1e-5, atol=1e-7)


def test_the_loss_without_a_crf_is_the_mean_cross_entropy_of_the_real_tokens():
    tagger = _tagger(crf=False)
    words, _ = _word_batch()
    labels = rng(23).integers(0, K, size=(N, T))
    scores = tagger(words, lengths=LENGTHS).data
    want = np.mean([logsumexp(scores[n, t]) - scores[n, t, labels[n, t]]
                    for n in range(N) for t in range(LENGTHS[n])])
    np.testing.assert_allclose(tagger.loss(words, labels, lengths=LENGTHS).data, want, rtol=1e-12)


@pytest.mark.parametrize("bad", [-100, -1, 12])
def test_a_word_id_outside_the_table_is_named(bad):
    words, _ = _word_batch()
    words[1, T - 1] = bad  # a padded place: the model looks it up too
    with pytest.raises(ValueError, match=f"word id {bad} "):
        _tagger()(words, lengths=LENGTHS)


def test_characters_and_the_setting_must_agree():
    words, chars = _word_batch()
    with pytest.raises(ValueError, match="chars"):
        _tagger()(words, chars)
    with pytest.raises(ValueError, match="chars"):
        _tagger(**CHARS)(words)


def _train(tagger, words, labels, chars, lengths, epochs):
    opt = nn.Adam(tagger.parameters(), lr=0.01)
    order = np.random.RandomState(0)
    tagger.train()
    for _ in range(epochs):
        for batch in np.array_split(order.permutation(len(words)), len(words) // 25):
            opt.zero_grad()
            tagger.loss(words[batch], labels[batch], None if chars is None else chars[batch],
                        lengths[batch]).backward()
            nn.clip_grad_norm(tagger.parameters(), 5.0)
            opt.step()
    tagger.eval()


def _accuracy(tagger, words, labels, chars, lengths):
    got = np.concatenate(tagger.predict(words, chars, lengths))
    return np.mean(got == np.concatenate([y[:n] for y, n in zip(labels, lengths)]))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_the_tagger_learns_labels_that_depend_on_the_next_word(cell):
    r = np.random.RandomState(1)
    words, lengths = r.randint(0, 8, size=(400, 8)), r.randint(3, 9, size=400)
    # The label is the parity of the next word: a word says nothing about its own label.
    labels = np.zeros_like(words)
    labels[:, :-1] = words[:, 1:] % 2
    labels[np.arange(400), lengths - 1] = 2
    tagger = _tagger(num_words=8, embed_dim=8, hidden_size=12, cell=cell, dropout=0.1)
    _train(tagger, words[:300], labels[:300], None, lengths[:300], epochs=12)
    assert _accuracy(tagger, words[300:], labels[300:], None, lengths[300:]) > 0.95


def test_the_character_cnn_reads_the_ending_of_an_unknown_word():
    r = np.random.RandomState(2)
    sizes, lengths = r.randint(3, 8, size=(400, 5)), np.full(400, 5)
    chars = r.randint(1, 9, size=(400, 5, 7))
    chars[np.arange(7) >= sizes[:, :, None]] = 0
    last = np.take_along_axis(chars, sizes[:, :, None] - 1, axis=2)[:, :, 0]
    labels, words = last % 3, np.zeros((400, 5), dtype=int)
    tagger = _tagger(num_words=1, num_chars=9, char_dim=8, char_filters=24, hidden_size=8)
    _train(tagger, words[:300], labels[:300], chars[:300], lengths[:300], epochs=12)
    assert _accuracy(tagger, words[300:], labels[300:], chars[300:], lengths[300:]) > 0.95


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_the_exported_tagger_gives_the_emissions_in_onnxruntime(cell):
    tagger = _tagger(cell=cell, num_layers=2, **CHARS)
    words, chars = _word_batch()
    proto = to_onnx(tagger, (words, chars), input_names=["words", "chars"],
                    output_names=["emissions"],
                    dynamic_axes={"words": {0: "batch"}, "chars": {0: "batch"}})
    fresh = rng(30).integers(0, 12, size=(2, T)), rng(31).integers(0, 9, size=(2, T, 7))
    (got,) = onnx_models.run(proto, fresh)
    with no_grad():
        want = tagger(*fresh).data
    np.testing.assert_allclose(got, want, atol=1e-5)
    np.testing.assert_allclose(load_onnx(proto)(*fresh).data, want, atol=1e-5)


@pytest.mark.parametrize("reverse", [False, True])
def test_export_of_an_lstm_with_fixed_lengths(reverse):
    class Fixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(D, H, rng=0)

        def forward(self, x):
            return self.lstm(x, lengths=LENGTHS, reverse=reverse)

    model, x = Fixed(), rng(2).normal(size=(N, T, D))
    want, states = _operator("lstm", [model.lstm], x, LENGTHS, "reverse" if reverse else "forward")
    got = onnx_models.run(to_onnx(model, rng(3).normal(size=x.shape)), (x,))
    assert len(got) == 3
    for actual, expected in zip(got, [want, *states]):
        np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_export_refuses_lengths_as_an_input():
    class WithLengths(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(D, H, rng=0)

        def forward(self, x, lengths):
            return self.lstm(x, lengths=np.maximum(lengths, 1))[0]

    with pytest.raises(ValueError, match="outside the tape"):
        to_onnx(WithLengths(), (rng(2).normal(size=(N, T, D)), LENGTHS))


def test_save_and_load_give_the_same_labels(tmp_path):
    words, chars = _word_batch()
    first, second = _tagger(**CHARS), _tagger(**CHARS, rng=1)
    first.crf.transitions.data = rng(40).normal(size=(K, K))
    first.save(tmp_path / "tagger.npz")
    second.load(tmp_path / "tagger.npz")
    for a, b in zip(first.predict(words, chars, LENGTHS), second.predict(words, chars, LENGTHS)):
        assert np.array_equal(a, b)
    assert {"crf.transitions", "crf.start", "crf.end"} <= set(first.state_dict())
