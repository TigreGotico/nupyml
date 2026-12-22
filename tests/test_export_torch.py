"""Parity of ``nupyml.export.to_torch``: the torch twin against nupyml itself."""
import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, no_grad
from nupyml.export import predict_linear_table, to_linear_table, to_torch
from nupyml.sequence import (MEMM, HashedLinearTagger, HMMTagger, LinearChainCRF,
                             StructuredPerceptron)
from nupyml.sequence._chain import viterbi

torch = pytest.importorskip("torch")

N_FEATURES, N_LABELS, N_SLOTS = 40, 5, 6
TOL = 1e-5


def sentences(rng, lengths, low=0, high=N_FEATURES):
    return [rng.randint(low, high, size=(n, N_SLOTS)) for n in lengths]


def hard_sentences(rng):
    """Lengths unlike the training set, with -1 and ids outside the table."""
    X = sentences(rng, (1, 2, 9, 23), low=-4, high=N_FEATURES + 30)
    X.append(np.full((3, N_SLOTS), -1))
    X.append(np.full((2, N_SLOTS), N_FEATURES))
    X.append(np.full((2, N_SLOTS), 10 ** 9))
    return X


def fitted(cls, seed=0):
    rng = np.random.RandomState(seed)
    X = sentences(rng, rng.randint(2, 7, size=20))
    y = [rng.randint(0, N_LABELS, size=len(s)) for s in X]
    return cls(n_features=N_FEATURES).fit(X, y)


def randomise(module, rng):
    """Give each parameter a value of its own: a zero bias would test nothing."""
    for p in module.parameters():
        p.data = rng.normal(scale=0.5, size=p.data.shape)
    return module


def assert_close(twin_out, expected):
    got = twin_out.detach().numpy()
    assert got.dtype == np.float32
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=TOL)


@pytest.mark.parametrize("cls", [HashedLinearTagger, StructuredPerceptron, LinearChainCRF, MEMM])
def test_table_tagger_scores(cls):
    tagger = fitted(cls)
    twin = to_torch(tagger)
    X = hard_sentences(np.random.RandomState(1))
    for ids, expected in zip(X, tagger.emissions(X)):
        assert_close(twin(torch.from_numpy(ids)), expected)
    padded = np.full((len(X), 23, N_SLOTS), -1)
    for i, ids in enumerate(X):
        padded[i, :len(ids)] = ids
    out = twin(torch.from_numpy(padded))
    for i, expected in enumerate(tagger.emissions(X)):
        assert_close(out[i, :len(expected)], expected)
    if cls is HashedLinearTagger:
        assert not hasattr(twin, "transitions")
    else:
        assert_close(twin.transitions, tagger.transitions_)
        assert_close(twin.start, tagger.start_)
        assert_close(twin.end, tagger.end_)


def integer_scores(table, bias, ids):
    """The integer sums, written out token by token."""
    return np.array([bias + sum((table[i] for i in row if 0 <= i < len(table)),
                                np.zeros_like(bias)) for row in ids])


@pytest.mark.parametrize("cls", [HashedLinearTagger, StructuredPerceptron, LinearChainCRF])
def test_exact_twin_equals_the_integer_decoder(cls):
    tagger = fitted(cls)
    blob, row = to_linear_table(tagger)
    table = np.frombuffer(blob, "<i2").reshape(N_FEATURES, N_LABELS).astype(np.int64)
    twin = to_torch(tagger, exact=True)
    X = hard_sentences(np.random.RandomState(2))
    labels = predict_linear_table(table, row, X)
    for ids, expected in zip(X, labels):
        scores = twin(torch.from_numpy(ids)).detach().numpy()
        np.testing.assert_array_equal(scores, integer_scores(table, np.array(row["bias"]), ids))
        if cls is HashedLinearTagger:
            got = scores.argmax(axis=1)
        else:  # the host decodes, with the integers that the twin holds
            chain = [p.detach().numpy().astype(np.float64)
                     for p in (twin.transitions, twin.start, twin.end)]
            got = viterbi(scores.astype(np.float64), np.array([len(ids)]), *chain)[0]
        np.testing.assert_array_equal(got, expected)


def test_exact_twin_takes_the_integer_tie_and_not_the_float_order():
    tagger = fitted(HashedLinearTagger)
    tagger.weights_ = np.zeros((N_FEATURES, N_LABELS))
    tagger.weights_[3, 0], tagger.weights_[3, 1] = 1.0, 1.0 + 1e-6
    tagger.bias_ = np.zeros(N_LABELS)
    ids = np.full((1, N_SLOTS), -1)
    ids[0, 0] = 3
    table, row = to_linear_table(tagger)
    table = np.frombuffer(table, "<i2").reshape(N_FEATURES, N_LABELS)
    assert tagger.predict([ids])[0][0] == 1
    assert predict_linear_table(table, row, [ids])[0][0] == 0
    assert to_torch(tagger, exact=True)(torch.from_numpy(ids)).argmax(dim=1).item() == 0


def test_exact_twin_is_exact_near_2_to_the_24():
    tagger = fitted(HashedLinearTagger)
    tagger.weights_ = np.zeros((N_FEATURES, N_LABELS))
    tagger.weights_[0, 0] = 32767.0  # the scale is 1
    tagger.weights_[1, 1] = 1.0
    tagger.bias_ = np.array([0.0, 2 ** 24 - 40000.0, 0, 0, 0])
    ids = np.full((1, N_SLOTS), 1)
    got = to_torch(tagger, exact=True)(torch.from_numpy(ids))[0, 1].item()
    assert got == 2 ** 24 - 40000 + N_SLOTS
    tagger.bias_[1] = 2.0 ** 24
    with pytest.raises(ValueError, match="2\\^24"):
        to_torch(tagger, exact=True)


def test_table_tagger_gradients():
    twin = to_torch(fitted(StructuredPerceptron))
    ids = np.array([[1, 1, 7, -1, N_FEATURES + 5, -1]])
    twin(torch.from_numpy(ids))[:, 2].sum().backward()
    expected = np.zeros((N_FEATURES + 1, N_LABELS))
    expected[1, 2], expected[7, 2] = 2.0, 1.0  # one for each use; the zero row stays
    np.testing.assert_array_equal(twin.table.weight.grad.numpy(), expected)
    np.testing.assert_array_equal(twin.bias.grad.numpy(), np.eye(N_LABELS)[2])


def neural(cell, num_chars, crf=True):
    model = nn.SequenceTagger(30, N_LABELS, embed_dim=7, hidden_size=6, num_layers=2, cell=cell,
                              num_chars=num_chars, char_dim=4, char_filters=5, dropout=0.3,
                              crf=crf, rng=0)
    return randomise(model, np.random.RandomState(3)).eval()


def batch(num_chars):
    rng = np.random.RandomState(4)
    lengths = np.array([9, 1, 4, 12])
    words = rng.randint(1, 30, size=(4, 12))
    words[np.arange(12) >= lengths[:, None]] = 0
    chars = None
    if num_chars is not None:
        chars = rng.randint(1, num_chars, size=(4, 12, 8))
        chars[np.arange(8) >= rng.randint(1, 9, size=(4, 12, 1))] = 0
        chars[np.arange(12) >= lengths[:, None]] = 0
    return words, chars, lengths


@pytest.mark.parametrize("cell, num_chars", [("lstm", None), ("lstm", 20), ("gru", None),
                                             ("rnn", 20)])
@pytest.mark.parametrize("with_lengths", [True, False])
def test_neural_tagger_emissions(cell, num_chars, with_lengths):
    model = neural(cell, num_chars)
    twin = to_torch(model)
    words, chars, lengths = batch(num_chars)
    lengths = lengths if with_lengths else None
    with no_grad():
        expected = model(words, chars, lengths).data
    args = [torch.from_numpy(words), None if chars is None else torch.from_numpy(chars)]
    assert_close(twin(*args, lengths=lengths), expected)
    assert_close(twin.transitions, model.crf.transitions.data)
    assert_close(twin.start, model.crf.start.data)
    assert_close(twin.end, model.crf.end.data)


def test_neural_tagger_without_crf_has_no_chain():
    assert not hasattr(to_torch(neural("lstm", None, crf=False)), "transitions")


@pytest.mark.parametrize("cell", ["lstm", "gru", "rnn"])
def test_neural_tagger_gradients_equal_those_of_nupyml(cell):
    model = neural(cell, 20)
    twin = to_torch(model)
    words, chars, lengths = batch(20)
    seed = np.random.RandomState(5).normal(size=(4, 12, N_LABELS))
    model.zero_grad()
    (model(words, chars, lengths) * Tensor(seed)).sum().backward()
    out = twin(torch.from_numpy(words), torch.from_numpy(chars), lengths)
    (out * torch.from_numpy(seed).float()).sum().backward()
    first = model.layers[0]
    for got, expected in (
            (twin.embedding.weight, model.embedding.weight.grad),
            (twin.char_conv.weight, model.char_conv.weight.grad.T),
            (twin.layers[0].weight_ih_l0, first.fwd.W_ih.grad.T),
            (twin.layers[0].weight_hh_l0_reverse, first.bwd.W_hh.grad.T),
            (twin.layers[0].bias_ih_l0, first.fwd.b.grad),
            (twin.output.weight, model.output.weight.grad.T)):
        assert np.abs(expected).max() > 1e-3
        np.testing.assert_allclose(got.grad.numpy(), expected, rtol=1e-4, atol=1e-5)


FEED_FORWARD = {
    "linear and activations": (lambda: nn.Sequential(
        nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 8), nn.LeakyReLU(0.2), nn.GELU(), nn.Tanh(),
        nn.Sigmoid(), nn.SiLU(), nn.Mish(), nn.ELU(0.7), nn.SELU(), nn.Softplus(),
        nn.Sequential(nn.Linear(8, 3, bias=False), nn.Softmax())), (6,)),
    "embedding": (lambda: nn.Sequential(nn.Embedding(11, 4), nn.Flatten(), nn.Linear(12, 3)), None),
    "norms": (lambda: nn.Sequential(nn.Linear(6, 5), nn.BatchNorm1d(5), nn.LayerNorm(5),
                                    nn.Dropout(0.5)), (6,)),
    "images": (lambda: nn.Sequential(
        nn.Conv2d(2, 4, (3, 2), padding=1), nn.BatchNorm2d(4), nn.MaxPool2d(2), nn.ReLU(),
        nn.Conv2d(4, 3, 2, stride=2, bias=False), nn.AvgPool2d(2, 1), nn.Flatten()), (2, 14, 14)),
}


@pytest.mark.parametrize("name", FEED_FORWARD)
def test_feed_forward_stack(name):
    build, shape = FEED_FORWARD[name]
    rng = np.random.RandomState(6)
    model = randomise(build(), rng)
    for module in model.modules():
        for buffer in module.buffers:
            setattr(module, buffer, rng.uniform(0.3, 2.0, size=getattr(module, buffer).shape))
    model.eval()
    twin = to_torch(model)
    for n in (1, 7):
        if shape is None:
            x = rng.randint(0, 11, size=(n, 3))
            out, expected = twin(torch.from_numpy(x)), model(x)
        else:
            x = rng.normal(size=(n, *shape))
            out, expected = twin(torch.from_numpy(x).float()), model(Tensor(x))
        assert_close(out, expected.data)
    out.sum().backward()
    assert all(p.grad is not None for p in twin.parameters())
    assert any(p.grad.abs().max() > 0 for p in twin.parameters())


def test_every_feed_forward_layer_is_in_a_case():
    from nupyml.export._torch_layers import _LAYERS

    seen = {type(m) for build, _ in FEED_FORWARD.values() for m in build().modules()}
    assert set(_LAYERS) <= seen


@pytest.mark.parametrize("build, name", [
    (lambda: nn.LSTM(3, 4), "LSTM"),
    (lambda: nn.Sequential(nn.Linear(3, 3), nn.Sequential(nn.MultiHeadAttention(4, 2))),
     "MultiHeadAttention"),
    (lambda: nn.MaskedLinear(3, 3), "MaskedLinear"),
    (HMMTagger, "HMMTagger"),
])
def test_a_layer_with_no_twin_is_named(build, name):
    with pytest.raises(TypeError, match=name):
        to_torch(build())


def test_exact_is_refused_where_it_has_no_meaning():
    with pytest.raises(TypeError, match="Linear"):
        to_torch(nn.Linear(2, 2), exact=True)
    with pytest.raises(ValueError, match="locally normalised"):
        to_torch(fitted(MEMM), exact=True)


def review(finding):
    return pytest.mark.xfail(strict=True, reason=f"review of #79, {finding}")


@review("finding 2")
@pytest.mark.parametrize("name", ["transitions_", "start_", "end_"])
def test_exact_refuses_a_chain_value_that_float32_does_not_hold(name):
    tagger = fitted(LinearChainCRF)
    tagger.weights_ = np.zeros((N_FEATURES, N_LABELS))
    tagger.weights_[0, 0] = 32767.0  # the scale is 1
    tagger.bias_ = np.zeros(N_LABELS)
    for part in (tagger.transitions_, tagger.start_, tagger.end_):
        part[...] = 0.0
    getattr(tagger, name).flat[1] = -(2.0 ** 24 + 1)
    with pytest.raises(ValueError, match=r"2\^24"):
        to_torch(tagger, exact=True)


class DoubledNeural(nn.SequenceTagger):
    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs) * 2


class DoubledLinear(HashedLinearTagger):
    def _emit(self, X):
        scores, lengths = super()._emit(X)
        return 2 * scores, lengths


class DoubledOutput(nn.Linear):
    def forward(self, x):
        return super().forward(x) * 2


def neural_with_own_output():
    model = neural("lstm", None)
    model.output = DoubledOutput(12, N_LABELS)
    return model


@review("finding 6")
@pytest.mark.parametrize("build, name", [
    (lambda: nn.Softmax(axis=None), "Softmax"),
    (lambda: nn.Softmax(axis=(0, 1)), "Softmax"),
    (lambda: DoubledNeural(9, 3, embed_dim=3, hidden_size=2), "DoubledNeural"),
    (lambda: fitted(DoubledLinear), "DoubledLinear"),
    (neural_with_own_output, "DoubledOutput"),
], ids=["axis-none", "axis-tuple", "neural", "linear", "sublayer"])
def test_an_object_that_the_twin_would_compute_wrong_is_refused(build, name):
    with pytest.raises(TypeError, match=name):
        to_torch(build())


def one_layer(layer, x, train=False):
    """The twin of one layer against the layer itself, in one mode."""
    twin = to_torch(layer)
    layer.train(train)
    twin.train(train)
    assert_close(twin(torch.from_numpy(x).float()), layer(Tensor(x)).data)
    return twin


@pytest.mark.parametrize("layer", [
    nn.ReLU(), nn.LeakyReLU(0.3), nn.GELU(), nn.Tanh(), nn.Sigmoid(), nn.SiLU(), nn.Mish(),
    nn.ELU(0.3), nn.SELU(), nn.Softplus(), nn.Softmax(axis=0), nn.Softmax(axis=1),
], ids=lambda layer: f"{type(layer).__name__}-{getattr(layer, 'axis', '')}")
def test_each_activation_alone(layer):
    one_layer(layer, np.linspace(-4, 4, 60).reshape(3, 4, 5))


def normalised(cls, shape, **options):
    rng = np.random.RandomState(7)
    layer = randomise(cls(shape, **options), rng)
    for name in layer.buffers:
        setattr(layer, name, rng.uniform(0.3, 2.0, size=shape))
    return layer


@pytest.mark.parametrize("cls, x_shape", [
    (nn.BatchNorm1d, (4, 3)), (nn.BatchNorm2d, (4, 3, 2, 5)), (nn.LayerNorm, (4, 3))])
def test_eps_is_the_eps_of_the_layer(cls, x_shape):
    x = np.random.RandomState(8).normal(scale=0.3, size=x_shape)
    one_layer(normalised(cls, 3, eps=0.5), x)


def train_and_compare(layer, x_shape):
    """Three steps in train mode, then one in eval mode."""
    twin = to_torch(layer)
    rng = np.random.RandomState(9)
    layer.train()
    twin.train()
    for _ in range(3):
        x = rng.normal(loc=1.0, size=x_shape)
        assert_close(twin(torch.from_numpy(x).float()), layer(Tensor(x)).data)
    for name in layer.buffers:
        np.testing.assert_allclose(getattr(twin, name).numpy(), getattr(layer, name), rtol=1e-5)
    layer.eval()
    twin.eval()
    x = rng.normal(size=x_shape)
    assert_close(twin(torch.from_numpy(x).float()), layer(Tensor(x)).data)


@review("finding 7")
@pytest.mark.parametrize("cls, x_shape", [
    (nn.BatchNorm1d, (4, 3)), (nn.BatchNorm2d, (4, 3, 2, 5))])
def test_batch_norm_in_train_mode(cls, x_shape):
    train_and_compare(normalised(cls, 3, momentum=0.3), x_shape)


@review("low: BatchNorm1d on (N, L, C)")
@pytest.mark.parametrize("x_shape", [(4, 5, 3), (4, 3, 3)])
def test_batch_norm_1d_takes_the_last_axis(x_shape):
    one_layer(normalised(nn.BatchNorm1d, 3), np.random.RandomState(10).normal(size=x_shape))


@review("low: BatchNorm1d on (N, L, C)")
def test_batch_norm_1d_trains_as_nupyml_on_three_axes():
    train_and_compare(normalised(nn.BatchNorm1d, 3, momentum=0.3), (4, 5, 3))


@review("low: shared layer")
def test_a_layer_used_twice_stays_one_layer():
    shared = nn.Linear(4, 4, rng=0)
    model = nn.Sequential(shared, nn.Tanh(), shared, nn.Sequential(shared))
    twin = to_torch(model)
    assert len(list(twin.parameters())) == len(model.parameters()) == 2
    x = np.random.RandomState(11).normal(size=(3, 4))
    assert_close(twin(torch.from_numpy(x).float()), model(Tensor(x)).data)
