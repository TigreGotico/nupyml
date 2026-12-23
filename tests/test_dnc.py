"""DifferentiableNeuralComputer against the equations of the paper.

``by_hand`` is the Methods section of Graves et al. (Nature 538, 2016), one slot at a
time and with no tensor code: the interface vector, content weighting, usage and
allocation, the temporal links, and the read modes (backward, content, forward).
"""
import math
import pickle

import numpy as np
import pytest

from nupyml.autograd import Tensor
from nupyml.nn import Adam, DifferentiableNeuralComputer


def inputs(steps=9, batch=2, seed=0):
    return list(np.random.RandomState(seed).randn(steps, batch, 3))


def network(**changes):
    params = dict(n_slots=4, slot_dim=3, input_dim=3, controller_dim=6, rng=0) | changes
    net = DifferentiableNeuralComputer(**params)
    # large weights, so that the gates open and close
    for name, p in net.named_parameters():
        if name.startswith("control."):
            p.data = p.data * 6
    return net


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def softmax(x):
    e = [math.exp(v - max(x)) for v in x]
    return [v / sum(e) for v in e]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def by_hand(net, xs):
    """Outputs and states for ONE example, given as a list of vectors."""
    N, D = net.n_slots, net.slot_dim
    slots = range(N)

    def linear(layer, v):
        return list(np.asarray(v) @ layer.weight.data + layer.bias.data)

    M = [[1e-3] * D for _ in slots]
    L = [[0.0] * N for _ in slots]
    u, p, ww, wr, read = [0.0] * N, [0.0] * N, [0.0] * N, [0.0] * N, [0.0] * D
    outputs, states = [], []
    for x in xs:
        h = [math.tanh(v) for v in linear(net.controller, list(x) + read)]
        xi = linear(net.control, h)
        read_strength, write_strength = (1 + math.log(1 + math.exp(v)) for v in xi[:2])
        free, g_alloc, g_write = map(sigmoid, xi[2:5])
        backward, content, forward = softmax(xi[5:])

        u = [(u[i] + ww[i] - u[i] * ww[i]) * (1 - free * wr[i]) for i in slots]
        a, product = [0.0] * N, 1.0
        for j in sorted(slots, key=lambda i: u[i]):
            used = 1e-6 + (1 - 1e-6) * u[j]              # the floor of the class
            a[j] = (1 - used) * product
            product *= used
        key = linear(net.write_key, h)
        c = softmax([write_strength * cosine(M[i], key) for i in slots])
        ww = [g_write * (g_alloc * a[i] + (1 - g_alloc) * c[i]) for i in slots]
        erase, add = [sigmoid(v) for v in linear(net.erase, h)], linear(net.write, h)
        M = [[M[i][d] * (1 - ww[i] * erase[d]) + ww[i] * add[d] for d in range(D)] for i in slots]
        L = [[0.0 if i == j else (1 - ww[i] - ww[j]) * L[i][j] + ww[i] * p[j]
              for j in slots] for i in slots]
        p = [(1 - sum(ww)) * p[i] + ww[i] for i in slots]

        key = linear(net.key, h)
        c = softmax([read_strength * cosine(M[i], key) for i in slots])
        f = [sum(L[i][j] * wr[j] for j in slots) for i in slots]
        b = [sum(L[j][i] * wr[j] for j in slots) for i in slots]
        wr = [backward * b[i] + content * c[i] + forward * f[i] for i in slots]
        read = [sum(wr[i] * M[i][d] for i in slots) for d in range(D)]
        outputs.append(linear(net.out, h + read))
        states.append((M, L, u, p, ww, wr))
    return outputs, states


@pytest.mark.parametrize("seed", range(3))
def test_outputs_equal_the_equations_of_the_paper(seed):
    net, xs = network(rng=seed), inputs(seed=seed)
    outputs = net([Tensor(x) for x in xs])
    for example in range(2):
        expected, _ = by_hand(net, [x[example] for x in xs])
        assert np.array([o.data[example] for o in outputs]) == pytest.approx(
            np.array(expected), abs=5e-6)


def test_the_gradient_is_the_slope_of_the_output():
    net, xs = network(), [Tensor(x) for x in inputs(steps=6)]
    weights = np.random.RandomState(1).randn(6, 2, 3)

    def loss():
        return sum((o * Tensor(w)).sum() for o, w in zip(net(xs), weights))

    loss().backward()
    for name, p in net.named_parameters():
        for index in list(np.ndindex(p.data.shape))[::5]:
            old, slope = p.data[index], []
            for step in (1e-5, -1e-5):
                p.data[index] = old + step
                slope.append(loss().data)
            p.data[index] = old
            assert p.grad[index] == pytest.approx((slope[0] - slope[1]) / 2e-5,
                                                  rel=1e-4, abs=1e-6), name


def controlled(net, *controls):
    """The states of steps whose controller gives these control values directly."""
    states, state = [], None
    net.control.weight.data[:] = 0
    for control in controls:
        net.control.bias.data[:] = control
        _, state = net._dynamic_step(Tensor(np.ones((1, 6))), state)
        states.append([s.data[0] for s in state])
    return states


ON, OFF = 50.0, -50.0
#           strengths  free allocate write  backward content forward
STORE = [0, 0, OFF, ON, ON, 0, ON, 0]
WAIT = [0, 0, OFF, ON, OFF, 0, ON, 0]
NEXT = [0, 0, OFF, ON, OFF, 0, 0, ON]
BACK = [0, 0, OFF, ON, OFF, ON, 0, 0]


def test_each_store_takes_a_free_slot_and_a_wait_writes_nothing():
    states = controlled(network(), STORE, WAIT, WAIT, WAIT, WAIT, STORE, STORE, STORE)
    written = [states[step][4] for step in (0, 5, 6, 7)]
    slots = [w.argmax() for w in written]
    assert sorted(slots) == [0, 1, 2, 3]
    assert np.array(written) == pytest.approx(np.eye(4)[slots], abs=1e-4)
    for step in range(1, 5):
        assert states[step][4] == pytest.approx(np.zeros(4), abs=1e-9)
        assert states[step][0] == pytest.approx(states[0][0], abs=1e-9)
    link = np.zeros((4, 4))
    link[slots[1:], slots[:-1]] = 1                      # each slot follows the one before
    assert states[-1][1] == pytest.approx(link, abs=1e-4)


def continue_from(net, states, last_read, *controls):
    """Go on from the last of ``states``, as if slot ``last_read`` was read there."""
    state = [Tensor(s[None]) for s in states[-1]]
    state[5] = Tensor(np.eye(4)[[last_read]])
    for control in controls:
        net.control.bias.data[:] = control
        read, state = net._dynamic_step(Tensor(np.ones((1, 6))), state)
        yield read.data[0], [s.data[0] for s in state]


def test_reads_follow_the_order_of_the_writes():
    net = network()
    states = controlled(net, STORE, STORE, STORE)
    first, second, third = (s[4].argmax() for s in states)
    steps = continue_from(net, states, first, NEXT, NEXT, BACK, BACK)
    for slot, (read, state) in zip((second, third, second, first), steps):
        assert state[5] == pytest.approx(np.eye(4)[slot], abs=1e-4)
        assert read == pytest.approx(state[0][slot], abs=1e-4)


@pytest.mark.parametrize("slot", range(4))
def test_a_freed_slot_is_the_next_one_to_be_written(slot):
    net = network()
    states = controlled(net, STORE, STORE, STORE, STORE)
    free_and_store = [0, 0, ON, ON, ON, 0, ON, 0]
    (_, state), = continue_from(net, states, slot, free_and_store)
    assert state[4] == pytest.approx(np.eye(4)[slot], abs=1e-4)


@pytest.mark.parametrize("addressing", ["dynamic", "ring"])
def test_a_blank_first_step_has_a_finite_gradient(addressing):
    net = DifferentiableNeuralComputer(4, 3, 3, 6, rng=0, addressing=addressing)
    outputs = net([Tensor(np.zeros((2, 3))), Tensor(np.ones((2, 3)))])
    sum((o ** 2).sum() for o in outputs).backward()
    assert all(np.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_float32_stays_float32():
    net = DifferentiableNeuralComputer(4, 3, 3, 6, rng=0).astype(np.float32)
    outputs = net([Tensor(x.astype(np.float32)) for x in inputs()])
    assert {o.dtype for o in outputs} == {np.dtype(np.float32)}


def ring_by_hand(net, xs):
    memory, read, outputs = np.full((4, 3), 1e-3), np.zeros(3), []
    for t, x in enumerate(xs):
        h = np.tanh(net.controller(Tensor(np.r_[x, read][None])).data)
        erase = 1 / (1 + np.exp(-net.erase(Tensor(h)).data[0]))
        memory[t % 4] = memory[t % 4] * (1 - erase) + np.tanh(net.write(Tensor(h)).data[0])
        key = net.key(Tensor(h)).data[0]
        scores = np.exp([cosine(m, key) for m in memory])
        read = scores / scores.sum() @ memory
        outputs.append(net.out(Tensor(np.r_[h[0], read][None])).data[0])
    return np.array(outputs)


def test_ring_writes_the_slots_in_turn():
    net = DifferentiableNeuralComputer(4, 3, 3, 6, rng=0, addressing="ring")
    xs = inputs()
    outputs = net([Tensor(x) for x in xs])
    assert np.array([o.data[0] for o in outputs]) == pytest.approx(
        ring_by_hand(net, [x[0] for x in xs]), abs=1e-5)
    del net.__dict__["addressing"]                       # a pickle without the parameter
    old = pickle.loads(pickle.dumps(net))
    assert all((a.data == b.data).all() for a, b in zip(old([Tensor(x) for x in xs]), outputs))


def test_ring_weights_need_a_ring_network(tmp_path):
    ring = DifferentiableNeuralComputer(4, 3, 3, 6, rng=0, addressing="ring")
    ring.save(tmp_path / "ring.npz")
    with pytest.raises(KeyError, match="create the module with addressing='ring'"):
        DifferentiableNeuralComputer(4, 3, 3, 6).load(tmp_path / "ring.npz")
    other = DifferentiableNeuralComputer(4, 3, 3, 6, rng=1, addressing="ring")
    other.load(tmp_path / "ring.npz")
    xs = [Tensor(x) for x in inputs()]
    assert all((a.data == b.data).all() for a, b in zip(ring(xs), other(xs)))


def test_an_unknown_addressing_raises():
    with pytest.raises(ValueError, match="ring"):
        DifferentiableNeuralComputer(addressing="stack")


def test_copy_after_a_delay():
    """The default network learns to store two patterns and to repeat them after a wait.

    This checks that training works, not that the addressing helps: a network with
    ``addressing="ring"`` learns this small task too.
    """
    def task(batch):
        items = rng.randint(0, 2, (batch, 2, 4)).astype(float)
        blank, off, on = np.zeros((batch, 4)), np.zeros((batch, 1)), np.ones((batch, 1))
        steps = [np.hstack([items[:, i], on, off]) for i in range(2)]
        steps += [np.hstack([blank, off, off])] * 5 + [np.hstack([blank, off, on])] * 2
        return items, [Tensor(s) for s in steps]

    rng = np.random.RandomState(0)
    net = DifferentiableNeuralComputer(n_slots=4, slot_dim=8, input_dim=6,
                                       controller_dim=32, rng=0)
    optimizer = Adam(net.parameters(), lr=0.01)
    for _ in range(300):
        items, steps = task(16)
        outputs = net(steps)[-2:]
        loss = sum(((o[:, :4] - Tensor(items[:, i])) ** 2).mean() for i, o in enumerate(outputs))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    items, steps = task(100)
    recalled = np.stack([o.data[:, :4] > 0.5 for o in net(steps)[-2:]], axis=1)
    assert (recalled == items).mean() > 0.95
