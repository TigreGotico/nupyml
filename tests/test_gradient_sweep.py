"""Every module, loss and function of the tape against differences of its value."""
import copy
import inspect
import zlib

import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor, functional
from nupyml.autograd.tensor import _graph
from nupyml.registry import all_modules

from gradient_cases import ARRAYS_ONLY, CASES, NO_GRADIENT, NOT_FINITE_WHEN_LARGE, Fixed
from test_seeding import build


class Run:
    """One case as a scalar function of its parameters and its float inputs."""

    def __init__(self, name, zero=False):
        case = CASES[name]
        self.call = case.call or (lambda model, *inputs: model(*inputs))
        self.model = case.model() if case.model else build(name.split("/")[0], 0)
        self.inputs = [x if isinstance(x, Fixed) else np.array(x) * (not zero)
                       for x in case.inputs]
        self.seed = zlib.crc32(name.encode())
        self.leaves = dict(self.model.named_parameters())
        if not zero:        # a bias that starts at 0 can put a ReLU exactly on its kink
            noise = np.random.RandomState(self.seed)
            for p in self.leaves.values():
                p.data = p.data + 0.05 * noise.normal(size=p.shape)
        self.leaves |= {f"input {i}": x for i, x in enumerate(self.inputs)
                        if not isinstance(x, Fixed)}

    def __call__(self):
        """The output times random weights, and the leaves of this call."""
        model = copy.deepcopy(self.model)            # with the same random state and buffers
        inputs = [x.value if isinstance(x, Fixed) else Tensor(x.copy(), requires_grad=True)
                  for x in self.inputs]
        outputs = self.call(model, *inputs)
        weights = np.random.RandomState(self.seed)
        parts = _flat(outputs)
        assert all(isinstance(out, Tensor) for out in parts), "an output is not a tensor"
        total = sum((out * weights.choice([-1, 1], out.shape) * weights.uniform(1, 2, out.shape)
                     ).sum() for out in parts)
        leaves = dict(model.named_parameters())
        leaves |= {f"input {i}": x for i, x in enumerate(inputs) if isinstance(x, Tensor)}
        return total, leaves

    def moved(self, leaf, step):
        data = self.leaves[leaf]
        data = data.data if isinstance(data, Tensor) else data
        old = data.copy()
        data += step
        try:
            return self()[0].item()
        finally:
            data[...] = old


def _flat(outputs):
    if isinstance(outputs, (tuple, list)):
        return [x for out in outputs for x in _flat(out)]
    return [outputs]


@pytest.mark.parametrize("name", sorted(CASES))
def test_gradient(name):
    """Random directions: a wrong gradient of any size of tensor shows in one or two slopes."""
    run = Run(name)
    total, leaves = run()
    total.backward()
    rng = np.random.RandomState(run.seed)
    wrong = {}
    for leaf, tensor in leaves.items():
        gradient = np.zeros(tensor.shape) if tensor.grad is None else tensor.grad
        pairs = []
        for _ in range(2):
            direction = rng.normal(size=tensor.shape)
            low, high = (run.moved(leaf, h * direction) for h in (-1e-6, 1e-6))
            pairs.append((float((gradient * direction).sum()), (high - low) / 2e-6))
        if not all(abs(a - b) <= 1e-5 * (abs(a) + abs(b)) + 1e-7 for a, b in pairs):
            wrong[leaf] = pairs
        elif all(a == 0 and abs(b) < 1e-8 for a, b in pairs):
            wrong[leaf] = "no effect on the output"
    by_design = CASES[name].by_design
    unknown = {leaf: why for leaf, why in wrong.items() if not leaf.startswith(tuple(by_design))}
    assert not unknown, f"(tape, difference): {unknown}"
    old = [start for start in by_design if not any(leaf.startswith(start) for leaf in wrong)]
    assert not old, f"the gradient is right, so remove from by_design: {old}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_gradient_at_zero_input(name):
    """Zero is where formulas with abs or relu break: activations, losses and functions.

    Each kink is left out: only a slope that is the same on both sides and for two steps is
    compared. A model with weights has nothing to check: the kinks of two ReLUs can cancel.
    """
    run = Run(name, zero=True)
    if run.model.parameters():
        return
    total, leaves = run()
    total.backward()
    rng, value, wrong = np.random.RandomState(run.seed), total.item(), {}
    for leaf, tensor in leaves.items():
        if leaf.startswith(tuple(CASES[name].by_design)):
            continue
        gradient = np.zeros(tensor.shape) if tensor.grad is None else tensor.grad
        for i in rng.permutation(tensor.data.size)[:4]:
            step = np.zeros(tensor.shape)
            step.flat[i] = 1
            sides = [(run.moved(leaf, h * step) - value) / h for h in (-1e-5, -1e-6, 1e-6, 1e-5)]
            mean, tape = np.mean(sides), gradient.flat[i]
            if np.ptp(sides) < 1e-3 * (1 + abs(mean)) < abs(tape - mean) or np.isnan(tape):
                wrong[leaf, int(i)] = (tape, mean)
    assert np.isfinite(value) and not wrong, f"value {value}, (tape, difference): {wrong}"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", sorted(CASES))
def test_large_inputs(name):
    """Activations, losses and functions stay finite, and so do their gradients.

    A case runs with all inputs large and with the first one large, which is the prediction.
    """
    if Run(name).model.parameters() and "Loss" not in name:
        return
    bad = []
    for scale in (1e3, -1e3, 1e30, -1e30):
        for only_first in (False, True):
            run = Run(name)
            large = [i for i, x in enumerate(run.inputs) if not isinstance(x, Fixed)]
            for i in large[:1] if only_first else large:
                run.inputs[i] = run.inputs[i] * scale
            total, leaves = run()
            total.backward()
            if not all(np.isfinite(x).all() for x in (total.data, *(
                    t.grad for t in leaves.values() if t.grad is not None))):
                bad.append((scale, "first input" if only_first else "all inputs"))
    assert bool(bad) == (name in NOT_FINITE_WHEN_LARGE), bad


@pytest.mark.parametrize("name", sorted(
    n for n, c in CASES.items()
    if n.split("/")[0] not in ARRAYS_ONLY
    and any(isinstance(x, Fixed) and isinstance(x.value, np.ndarray) for x in c.inputs)))
def test_data_can_be_a_tensor(name):
    """Data without a gradient, such as a target, gives the same value as an array or a Tensor."""
    run = Run(name)
    value = run()[0].item()
    run.inputs = [Fixed(Tensor(x.value)) if isinstance(x, Fixed) and isinstance(x.value, np.ndarray)
                  else x for x in run.inputs]
    assert run()[0].item() == value


def _in_dtype(name, dtype):
    """Outputs and gradients of a case whose parameters, inputs and data all have ``dtype``."""
    def cast(x):
        return x.astype(dtype) if isinstance(x, np.ndarray) and x.dtype == np.float64 else x

    run = Run(name)
    model = run.model.astype(dtype)
    inputs = [cast(x.value) if isinstance(x, Fixed) else Tensor(cast(x), requires_grad=True)
              for x in run.inputs]
    outputs = _flat(run.call(model, *inputs))
    # an intermediate float32 value inside a float64 model loses digits without a trace in the output
    assert dtype == np.float32 or {t.dtype for out in outputs for t in _graph(out)} == {np.dtype(dtype)}
    sum(out.sum() for out in outputs).backward()
    leaves = dict(model.named_parameters())
    leaves |= {f"input {i}": x for i, x in enumerate(inputs) if isinstance(x, Tensor)}
    return outputs, {k: x.grad for k, x in leaves.items() if x.grad is not None}


@pytest.mark.parametrize("name", sorted(CASES))
def test_float32_stays_float32(name):
    """float32 in gives float32 out, with the values of float64 to the precision of float32."""
    single, single_gradients = _in_dtype(name, np.float32)
    double, gradients = _in_dtype(name, np.float64)
    assert {out.dtype for out in single} == {g.dtype for g in single_gradients.values()} \
        == {np.dtype(np.float32)}
    assert {out.dtype for out in double} == {g.dtype for g in gradients.values()} \
        == {np.dtype(np.float64)}
    for a, b in zip(single, double):
        np.testing.assert_allclose(a.data, b.data, rtol=1e-4, atol=1e-5)
    assert single_gradients.keys() == gradients.keys()
    for leaf, b in gradients.items():
        np.testing.assert_allclose(single_gradients[leaf], b, err_msg=leaf,
                                   rtol=1e-3, atol=1e-4 * max(1, np.abs(b).max()))


def test_data_of_other_calls_can_be_a_tensor():
    x = np.random.RandomState(0).normal(size=(3, 4))
    memory = nn.ModernHopfieldNetwork(Tensor(x))
    np.testing.assert_array_equal(memory.retrieve(Tensor(x[0])),
                                  nn.ModernHopfieldNetwork(x).retrieve(x[0]))
    for augment in (nn.GaussianNoiseAugment, nn.MaskingAugment):
        np.testing.assert_array_equal(augment(rng=0)(Tensor(x)), augment(rng=0)(x))
    mask = x > 0
    model = nn.MaskedAutoEncoder(4, rng=0)
    np.testing.assert_array_equal(model.reconstruct(Tensor(x), mask), model.reconstruct(x, mask))


def test_simsiam_keeps_the_projection_of_the_other_view_constant():
    """The gradient is the slope of the loss with the projections of the start as targets."""
    rng = np.random.RandomState(0)
    model, (x, y) = nn.SimSiam(4, 12, 6, rng=0), rng.normal(size=(2, 5, 4))
    for p in model.parameters():        # biases of 0 put a ReLU on its kink
        p.data = p.data + 0.05 * rng.normal(size=p.shape)
    targets = [model._proj(v).data for v in (y, x)]

    def value():
        total = 0
        for v, target in zip((x, y), targets):
            h = model._proj(v).data
            for i, layer in enumerate(model.predictor):
                h = h @ layer.weight.data + layer.bias.data
                h = np.maximum(h, 0) if i == 0 else h
            cosine = (h * target).sum(1) / np.linalg.norm(h, axis=1) / np.linalg.norm(target, axis=1)
            total -= cosine.mean() / 2
        return total

    model.loss(x, y).backward()
    for name, p in model.named_parameters():
        old, direction = p.data, rng.normal(size=p.shape)
        sides = []
        for h in (-1e-6, 1e-6):
            p.data = old + h * direction
            sides.append(value())
        p.data = old
        assert (p.grad * direction).sum() == pytest.approx(
            (sides[1] - sides[0]) / 2e-6, rel=1e-5, abs=1e-7), name


def test_every_public_name_has_a_case():
    public = {name for name, _ in all_modules()}
    for prefix, package, module, names in [
            ("nn", "nn", nn, nn.__all__),
            ("functional", "autograd", functional, vars(functional))]:
        public |= {f"{prefix}.{n}" for n in names if inspect.isfunction(getattr(module, n))
                   and not n.startswith("_")
                   and getattr(module, n).__module__.startswith(f"nupyml.{package}")}
    public |= {"nn.RotaryPositionalEmbedding", "nn.ModernHopfieldNetwork"}       # no modules
    listed = {name.split("/")[0] for name in CASES} | NO_GRADIENT
    assert not public - listed, f"add to tests/gradient_cases.py: {sorted(public - listed)}"
    assert not listed - public, f"remove from tests/gradient_cases.py: {sorted(listed - public)}"
