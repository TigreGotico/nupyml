import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, functional, gradcheck
from nupyml.nn.module import Module, Parameter


def test_tensor_preserves_float32_input():
    x = Tensor(np.ones((2, 3), dtype=np.float32))

    assert x.dtype == np.dtype(np.float32)


def test_float32_scalar_arithmetic_and_gradient_match_numpy():
    data = np.array([[0.5, -1.0], [2.0, 0.25]], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result = (x + 2.0) * 3.0
    result.sum().backward()

    expected = (data + 2.0) * 3.0
    assert result.dtype == np.dtype(np.float32)
    assert np.array_equal(result.data, expected)
    assert x.grad.dtype == np.dtype(np.float32)
    assert np.array_equal(x.grad, np.full(data.shape, 3.0, dtype=np.float32))


def test_float32_scalar_subtraction_and_division_match_numpy():
    data = np.array([[0.5, -1.0], [2.0, 0.25]], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result = (1.0 - x) / 2.0
    result.sum().backward()

    expected = (1.0 - data) / 2.0
    assert result.dtype == np.dtype(np.float32)
    assert np.array_equal(result.data, expected)
    assert x.grad.dtype == np.dtype(np.float32)
    assert np.array_equal(x.grad, np.full(data.shape, -0.5, dtype=np.float32))


def test_module_astype_casts_nested_parameters_and_buffers():
    model = nn.Sequential(
        nn.Linear(2, 3, rng=np.random.RandomState(0)),
        nn.BatchNorm1d(3),
    )
    expected_parameters = {
        name: parameter.data.astype(np.float32)
        for name, parameter in model.named_parameters()
    }
    expected_buffers = {
        name: buffer.astype(np.float32)
        for name, buffer in model.named_buffers()
    }

    result = model.astype(np.float32)

    assert result is model
    for name, parameter in model.named_parameters():
        assert parameter.data.dtype == np.dtype(np.float32)
        assert np.array_equal(parameter.data, expected_parameters[name])
    for name, buffer in model.named_buffers():
        assert buffer.dtype == np.dtype(np.float32)
        assert np.array_equal(buffer, expected_buffers[name])


def test_float32_sigmoid_matches_numpy_and_preserves_gradient_dtype():
    data = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result = x.sigmoid()
    result.sum().backward()

    expected = 1.0 / (1.0 + np.exp(-data))
    assert result.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(result.data, expected, rtol=1e-6, atol=0)
    assert x.grad.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(x.grad, expected * (1.0 - expected), rtol=1e-6, atol=0)


def test_float32_lstm_state_and_output_match_numpy():
    lstm = nn.LSTM(2, 3, rng=0).astype(np.float32)
    data = np.array([[[0.5, -1.0], [0.25, 2.0]]], dtype=np.float32)
    x = Tensor(data, requires_grad=True)

    result, (h, c) = lstm(x)

    assert result.dtype == np.dtype(np.float32)
    assert h.dtype == np.dtype(np.float32)
    assert c.dtype == np.dtype(np.float32)

    # Independent NumPy evaluation of the same two LSTM steps.
    hidden = np.zeros((1, 3), dtype=np.float32)
    cell = np.zeros((1, 3), dtype=np.float32)
    expected_steps = []
    for t in range(data.shape[1]):
        gates = data[:, t, :] @ lstm.W_ih.data + hidden @ lstm.W_hh.data + lstm.b.data
        i = 1.0 / (1.0 + np.exp(-gates[:, :3]))
        f = 1.0 / (1.0 + np.exp(-gates[:, 3:6]))
        g = np.tanh(gates[:, 6:9])
        o = 1.0 / (1.0 + np.exp(-gates[:, 9:]))
        cell = f * cell + i * g
        hidden = o * np.tanh(cell)
        expected_steps.append(hidden)
    expected = np.stack(expected_steps, axis=1)
    np.testing.assert_allclose(result.data, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(h.data, hidden, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(c.data, cell, rtol=1e-6, atol=1e-6)

    result.sum().backward()
    assert x.grad.dtype == np.dtype(np.float32)
    assert lstm.W_ih.grad.dtype == np.dtype(np.float32)


def test_gradcheck_uses_float64_without_changing_input_dtype():
    x = Tensor(np.array([0.0, 0.5, -0.5], dtype=np.float32), requires_grad=True)
    checked_dtypes = []

    def fn(a):
        checked_dtypes.append(a.dtype)
        return a.tanh()

    assert gradcheck(fn, [x])
    assert checked_dtypes
    assert all(dtype == np.dtype(np.float64) for dtype in checked_dtypes)
    assert x.dtype == np.dtype(np.float32)


def test_module_astype_keeps_integer_buffers():
    class Counter(Module):
        buffers = ("steps",)

        def __init__(self):
            self.steps = np.array([2**60 + 1], dtype=np.int64)
            self.weight = Parameter(np.ones(3))

    model = Counter()
    model.astype(np.float32)

    assert model.steps.dtype == np.int64
    assert int(model.steps[0]) == 2**60 + 1
    assert model.weight.data.dtype == np.dtype(np.float32)


def test_module_astype_casts_buffers_inside_containers():
    class Masked(Module):
        buffers = ("masks",)

        def __init__(self):
            self.masks = [np.ones(3), {"inner": np.zeros(2)}]
            self.weight = Parameter(np.ones(2))

    model = Masked()
    model.astype(np.float32)

    assert model.masks[0].dtype == np.dtype(np.float32)
    assert model.masks[1]["inner"].dtype == np.dtype(np.float32)
    state = model.state_dict()
    assert state["masks.0"].dtype == np.dtype(np.float32)
    assert state["masks.1.inner"].dtype == np.dtype(np.float32)
    assert model.weight.data.dtype == np.dtype(np.float32)


def test_gradcheck_rejects_a_wrong_backward_through_a_closure():
    w = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    original = w.data

    def wrong_square(a):
        return Tensor._make(
            a.data * a.data,
            (a,),
            lambda g: a._accumulate(g * 3.0 * a.data),
            "wrong_square",
        )

    assert not gradcheck(lambda _a: wrong_square(w).sum(), [w], raise_on_fail=False)
    assert w.data is original
    assert w.dtype == np.dtype(np.float32)


def test_gradcheck_sets_the_caller_gradient_and_restores_float32_data():
    w = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    original = w.data

    assert gradcheck(lambda a: (a * a).sum(), [w])

    np.testing.assert_allclose(w.grad, np.array([2.0, 4.0]))
    assert w.data is original
    assert w.dtype == np.dtype(np.float32)


def test_float32_save_load_round_trip_preserves_dtypes(tmp_path):
    a = nn.Sequential(
        nn.Linear(2, 3, rng=np.random.RandomState(0)),
        nn.BatchNorm1d(3),
    ).astype(np.float32)
    b = nn.Sequential(
        nn.Linear(2, 3, rng=np.random.RandomState(1)),
        nn.BatchNorm1d(3),
    ).astype(np.float32)
    x = Tensor(np.ones((4, 2), dtype=np.float32))
    a.eval()
    expected = a(x).data
    path = tmp_path / "float32-model.npz"
    a.save(path)

    b.load(path)
    b.eval()

    assert all(parameter.data.dtype == np.dtype(np.float32) for parameter in b.parameters())
    assert all(buffer.dtype == np.dtype(np.float32) for _, buffer in b.named_buffers())
    assert b(x).dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(b(x).data, expected)


@pytest.mark.parametrize("dtype", [np.int32, np.float16])
def test_module_astype_rejects_unsupported_dtypes(dtype):
    model = nn.Linear(2, 2, rng=np.random.RandomState(0))

    with pytest.raises(ValueError, match="float32.*float64"):
        model.astype(dtype)


def test_gradcheck_restores_the_input_gradient_dtype():
    w = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)

    assert gradcheck(lambda a: (a * a).sum(), [w])

    assert w.data.dtype == np.float32
    assert w.grad is not None
    np.testing.assert_allclose(w.grad, np.array([2.0, 4.0]))
    assert w.grad.dtype == np.float32


@pytest.mark.parametrize("scalar", [np.float64(1.5), np.float32(1.5), np.int64(2), np.sqrt(2.25)])
def test_a_numpy_scalar_follows_the_dtype_of_the_tensor(scalar):
    data = np.array([0.5, 2.0, 3.0])
    for dtype in (np.float32, np.float64):
        x = Tensor(data.astype(dtype), requires_grad=True)
        for f in (lambda a: a + scalar, lambda a: scalar - a, lambda a: a * scalar,
                  lambda a: scalar / a, lambda a: a ** scalar, lambda a: a.clip(0, scalar),
                  lambda a: Tensor.where(a > scalar, a, scalar)):
            assert f(x).dtype == dtype
            if not isinstance(scalar, np.float32):
                np.testing.assert_allclose(f(x).data, np.asarray(f(Tensor(data)).data), rtol=1e-6)


def test_a_float64_array_promotes_a_float32_tensor():
    x, y = Tensor(np.ones(3, np.float32), requires_grad=True), np.zeros(3)
    for target in (y, Tensor(y)):
        loss = nn.MSELoss()(x, target)
        loss.backward()
        assert loss.dtype == np.float64 and x.grad.dtype == np.float32
    assert (x + y).dtype == np.float64


@pytest.mark.parametrize("loss", [
    nn.MSELoss(), nn.BCELoss(), nn.BCEWithLogitsLoss(), nn.DiceLoss(), nn.TverskyLoss(), nn.IoULoss(),
    nn.FocalTverskyLoss(), nn.AsymmetricLoss(), nn.GHMLoss(), nn.lovasz_hinge, nn.MSLELoss(),
    nn.CharbonnierLoss(), nn.PoissonNLLLoss(), nn.SMAPELoss(), nn.WingLoss(),
    nn.region_mutual_information, lambda p, t: nn.RankNetLoss()(p, p * 2, t)])
def test_booleans_do_not_promote(loss):
    p, target = np.array([0.2, 0.7, 0.6, 0.1]), np.array([False, True, True, False])
    single = loss(Tensor(p.astype(np.float32)), target)
    assert single.dtype == np.float32
    double = loss(Tensor(p), target)
    assert double.dtype == np.float64 and double.item() == loss(Tensor(p), target.astype(float)).item()
    assert single.item() == pytest.approx(double.item(), rel=1e-5, abs=1e-6)
    x = Tensor(p.astype(np.float32))
    for out in (x * target, x @ target, target @ x, Tensor.where(target, x, target),
                Tensor.where(target, target, x)):
        assert out.dtype == np.float32


def test_a_probability_of_0_or_1_has_a_finite_loss_in_float32():
    p, target = Tensor(np.array([1, 0, 1, 0], np.float32), requires_grad=True), [1, 0, 0, 1]
    loss = nn.BCELoss()(p, np.array(target, np.float32))
    loss.backward()
    eps = np.finfo(np.float32).eps
    assert loss.item() == pytest.approx(-(np.log(eps) + np.log(1e-12)) / 4, rel=1e-5)
    np.testing.assert_array_equal(p.grad, 0)


@pytest.mark.parametrize("dtype, z", [(np.float32, -200.0), (np.float64, -1500.0)])
def test_tweedie_of_a_target_of_zero_at_a_small_mean(dtype, z):
    log_mean = Tensor(np.array([z], dtype), requires_grad=True)
    loss = nn.TweedieLoss(1.5)(log_mean, np.zeros(1, dtype))
    loss.backward()
    assert loss.dtype == dtype
    np.testing.assert_allclose([loss.item(), log_mean.grad[0]], np.exp(z / 2) * np.array([4, 2]),
                               rtol=1e-4, atol=1e-40)


@pytest.mark.parametrize("augment", [nn.GaussianNoiseAugment, nn.MaskingAugment])
def test_an_augmentation_keeps_the_dtype(augment):
    x = np.random.RandomState(0).normal(size=(3, 4))
    single, double = augment(rng=0)(x.astype(np.float32)), augment(rng=0)(x)
    assert single.dtype == np.float32 and double.dtype == np.float64
    np.testing.assert_allclose(single, double, rtol=1e-5)


def test_tensor_takes_a_dtype():
    assert Tensor([1.0, 2.0], dtype=np.float32).dtype == np.float32
    assert Tensor(np.ones(2, np.float32), dtype=np.float64).dtype == np.float64
    values = np.ones(2)
    assert Tensor(values, dtype=np.float64).data is values


@pytest.mark.parametrize("model, sample", [
    (lambda: nn.VAE(4, 2, (5,), rng=0), lambda m: m.sample(3, rng=0)),
    (lambda: nn.ConditionalVAE(4, 2, 3, (5,), rng=0), lambda m: m.sample([0, 1, 2], rng=0)),
    (lambda: nn.Generator(2, 4, (5,), rng=0), lambda m: m.sample(3, rng=0)),
    (lambda: nn.Generator(2, 4, (5,), rng=0), lambda m: m(m.sample_latent(3)).data),
    (lambda: nn.RealNVP(4, 2, (5,), rng=0), lambda m: m.sample(3, rng=0)),
    (lambda: nn.Glow(4, 2, 5, rng=0), lambda m: m.sample(3, rng=0)),
    (lambda: nn.MADE(4, (5,), rng=0), lambda m: m.sample(3, rng=0)),
    (lambda: nn.DDPM(4, 6, (5,), rng=0), lambda m: m.sample(3, rng=0)),
    (lambda: nn.DDPM(4, 6, (5,), rng=0), lambda m: nn.ddim_sample(m, 3, 3, rng=0)),
    (lambda: nn.EnergyBasedModel(4, 5, rng=0), lambda m: m.sample(3, rng=0)),
])
def test_samples_have_the_dtype_of_the_model(model, sample):
    double, single = sample(model()), sample(model().astype(np.float32))
    assert double.dtype == np.float64 and single.dtype == np.float32
    np.testing.assert_allclose(single, double, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("optimizer", [nn.SGD, nn.Adam, nn.RMSprop])
def test_training_in_float32_stays_in_float32(optimizer):
    """A dropout or a clip of the gradients does not make the later layers float64."""
    rng, seen = np.random.RandomState(0), set()
    model = nn.Sequential(nn.Linear(4, 8, rng=0), nn.ReLU(), nn.Dropout(0.5, rng=0),
                          nn.Linear(8, 3, rng=1)).astype(np.float32)
    opt = optimizer(model.parameters(), lr=0.01)
    X, y = rng.normal(size=(16, 4)).astype(np.float32), rng.randint(0, 3, 16)
    for _ in range(3):
        opt.zero_grad()
        h = Tensor(X)
        for layer in model.layers:
            h = layer(h)
            seen.add(h.dtype)
        nn.CrossEntropyLoss()(h, y).backward()
        nn.clip_grad_norm(model.parameters(), 0.1)
        seen |= {p.grad.dtype for p in model.parameters()}
        opt.step()
        seen |= {p.dtype for p in model.parameters()}
    assert seen == {np.dtype(np.float32)}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gap", [17.0, 60.0])
@pytest.mark.parametrize("loss, binary", [
    (nn.FocalLoss(gamma=0.5), False),
    (nn.ClassBalancedLoss([5, 5], gamma=0.5), False),
    (nn.AsymmetricLoss(gamma_pos=0.5, gamma_neg=0.5), True),
    (nn.FocalTverskyLoss(gamma=0.5), True),
])
def test_a_sure_and_right_prediction_has_a_finite_gradient(loss, binary, gap, dtype):
    """The slope of (1 - p) ** 0.5 is infinite where 1 - p rounds to 0."""
    def run(margins):
        margins = np.array(margins, dtype)
        logits = np.stack([margins, 0 * margins], axis=1) if not binary else margins
        logits = Tensor(logits, requires_grad=True)
        target = np.zeros(len(margins), int) if not binary else (margins > 0).astype(dtype)
        out = loss(logits, target)
        out.backward()
        return out.item(), logits.grad

    # the sample with the margin of 1 keeps its loss and gradient beside sure samples
    (value, grad), (alone, alone_grad) = run([1, gap] + [-gap] * binary), run([1])
    share = 1 if isinstance(loss, nn.FocalTverskyLoss) else len(grad)
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(grad[1:], 0, atol=1e-3)
    if share > 1:
        assert value * share == pytest.approx(alone, rel=1e-5)
        np.testing.assert_allclose(grad[0] * share, alone_grad[0], rtol=1e-5)
    value, grad = run([gap, gap])
    assert value == pytest.approx(0, abs=1e-3) and np.isfinite(grad).all()


def test_a_power_below_1_has_its_formula_and_a_slope_of_0_at_0():
    data = np.array([0.0, 0.04, 0.25, 4.0])
    x = Tensor(data, requires_grad=True)
    out = functional._power(x, 0.5)
    out.sum().backward()
    np.testing.assert_array_equal(out.data, np.sqrt(data))
    np.testing.assert_allclose(x.grad, [0, 2.5, 1, 0.25], rtol=1e-15)
    np.testing.assert_array_equal(functional._power(x, 0).data, 1)
    np.testing.assert_array_equal(functional._power(x, 2).data, data ** 2)


@pytest.mark.parametrize("dtype, logit", [(np.float32, -99), (np.float64, -740)])
@pytest.mark.parametrize("target", [0, 1])
def test_asymmetric_loss_is_finite_for_a_subnormal_probability(target, dtype, logit):
    logits = Tensor(np.array([logit], dtype), requires_grad=True)
    nn.AsymmetricLoss(gamma_neg=0.01, clip=0)(logits, np.array([target], dtype)).backward()
    np.testing.assert_allclose(logits.grad, 0, atol=1e-30)


OPTIMIZERS = sorted({c for c in vars(nn).values() if isinstance(c, type)
                     and issubclass(c, nn.Optimizer) and c is not nn.Optimizer},
                    key=lambda c: c.__name__)


def _arrays(state):
    if isinstance(state, np.ndarray):
        return [state]
    if isinstance(state, dict):
        state = state.values()
    elif not isinstance(state, (list, tuple)):
        return []
    return [a for part in state for a in _arrays(part)]


@pytest.mark.parametrize("optimizer", OPTIMIZERS, ids=lambda c: c.__name__)
def test_the_state_of_an_optimizer_has_the_dtype_of_the_parameters(optimizer):
    """A matrix and a vector, 20 steps with the same gradients in both dtypes."""
    rng = np.random.RandomState(0)
    start, grads = [rng.normal(size=(4, 3)), rng.normal(size=4)], []
    for _ in range(20):
        grads.append([rng.normal(size=p.shape) for p in start])
    results = []
    for dtype in (np.float32, np.float64):
        params = [Parameter(p.astype(dtype)) for p in start]
        opt = optimizer(params)
        for step in grads:
            for p, g in zip(params, step):
                p.grad = g.astype(dtype)
            opt.step()
        assert {a.dtype for a in _arrays(vars(opt)) + params} == {np.dtype(dtype)}
        results.append([p.data for p in params])
    for single, double in zip(*results):
        np.testing.assert_allclose(single, double, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("size", [1e-12, 1e-6, 1e11, 1e15])
def test_adafactor_takes_very_small_and_very_large_gradients_in_float32(size):
    """The product of a row mean and a column mean leaves the range of float32 before they do."""
    p, moved = np.random.RandomState(0).normal(size=(4, 3)), []
    for dtype in (np.float32, np.float64):
        w = Parameter(np.zeros((4, 3), dtype))
        opt = nn.Adafactor([w])
        for _ in range(3):
            w.grad = (size * p).astype(dtype)
            opt.step()
        moved.append(w.data)
    assert np.isfinite(moved[0]).all() and (moved[0] != 0).all()
    np.testing.assert_allclose(*moved, rtol=1e-4)
