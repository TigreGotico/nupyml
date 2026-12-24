"""Off-policy estimators against exact values of small problems.

The expected numbers come from closed forms over a population that is written
out in full, and from a brute-force loop over rounds, actions and thresholds.
"""
import numpy as np
import pytest

from nupyml.causal import self_normalized_ips, switch_estimator

# two contexts, three actions; each context is half of the traffic
MU = np.array([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]])
PI = np.array([[0.1, 0.3, 0.6], [0.6, 0.2, 0.2]])
Q = np.array([[0.1, 0.5, 0.9], [0.7, 0.4, 0.2]])
TRUE_VALUE = 0.5 * np.sum(PI * Q)


def population():
    """A log where each (context, action) occurs exactly in proportion to MU."""
    context, actions = [], []
    for x in range(2):
        for a in range(3):
            count = int(round(10 * MU[x, a]))
            context += [x] * count
            actions += [a] * count
    context, actions = np.array(context), np.array(actions)
    return context, actions, Q[context, actions]


def random_log(seed, n=30, k=4):
    rng = np.random.default_rng(seed)
    mu = rng.dirichlet(np.ones(k), size=n)
    pi = rng.dirichlet(np.ones(k), size=n)
    actions = np.array([rng.choice(k, p=row) for row in mu])
    rewards = rng.random(n)
    model = rng.random((n, k))
    return rewards, actions, mu, pi, model


def brute_rounds(rewards, actions, mu, pi, model, tau, dr):
    out = []
    for i in range(len(rewards)):
        y = 0.0
        for a in range(mu.shape[1]):
            w = pi[i, a] / mu[i, a] if pi[i, a] > 0 else 0.0
            logged = actions[i] == a
            if dr:
                y += pi[i, a] * model[i, a]
                if logged and w <= tau:
                    y += w * (rewards[i] - model[i, a])
            elif w > tau:
                y += pi[i, a] * model[i, a]
            elif logged:
                y += w * rewards[i]
        out.append(y)
    return np.array(out)


def brute_tau(rewards, actions, mu, pi, model, bound, dr):
    """Equation 8 and 9 of the paper, one candidate at a time."""
    w = np.divide(pi, mu, out=np.zeros_like(pi), where=mu > 0)
    best = None
    for tau in np.unique(np.r_[0.0, w.ravel()]):
        y = brute_rounds(rewards, actions, mu, pi, model, tau, dr)
        variance = np.sum((y - y.mean()) ** 2) / len(y) ** 2
        bias = np.mean(np.sum(pi * bound * (w > tau), axis=1))
        score = variance + bias ** 2
        if best is None or score <= best[0]:
            best = (score, tau)
    return best[1]


def test_snips_hand_example():
    # weights 2, 1, 0.5 -> (2*1 + 1*0 + 0.5*1) / 3.5
    value = self_normalized_ips([1.0, 0.0, 1.0], [0.25, 0.5, 0.8],
                                [0.5, 0.5, 0.4])
    assert value == pytest.approx(2.5 / 3.5)


def test_snips_is_exact_on_the_population_log():
    context, actions, rewards = population()
    value = self_normalized_ips(rewards, MU[context, actions],
                                PI[context, actions])
    assert value == pytest.approx(TRUE_VALUE)


def test_snips_is_equivariant_and_bounded():
    rewards, actions, mu, pi, _ = random_log(1)
    rows = np.arange(len(rewards))
    logged, target = mu[rows, actions], pi[rows, actions]
    value = self_normalized_ips(rewards, logged, target)
    assert rewards.min() <= value <= rewards.max()
    assert self_normalized_ips(rewards - 7.0, logged, target) == \
        pytest.approx(value - 7.0)


def test_snips_one_round_and_constant_reward():
    assert self_normalized_ips([3.0], [0.1], [0.9]) == pytest.approx(3.0)
    assert self_normalized_ips([2.0, 2.0], [0.5, 0.1], [0.2, 0.9]) == \
        pytest.approx(2.0)


@pytest.mark.parametrize("args, message", [
    (([], [], []), "empty"),
    (([1.0], [0.5, 0.5], [0.5]), "one length"),
    (([[1.0]], [[0.5]], [[0.5]]), "one length"),
    (([1.0], [0.0], [0.5]), "logged_propensity"),
    (([1.0], [1.5], [0.5]), "logged_propensity"),
    (([1.0], [0.5], [-0.1]), "target_propensity"),
    (([1.0], [0.5], [1.1]), "target_propensity"),
    (([1.0], [0.5], [0.0]), "zero"),
    (([np.nan], [0.5], [0.5]), "NaN"),
])
def test_snips_rejects_bad_input(args, message):
    with pytest.raises(ValueError, match=message):
        self_normalized_ips(*args)


@pytest.mark.parametrize("dr", [False, True])
@pytest.mark.parametrize("tau", [0.0, 0.4, 1.0, 1.5, 3.0, 100.0])
def test_switch_expectation_on_the_population_log(tau, dr):
    """On the population log the mean equals the expectation in closed form."""
    context, actions, rewards = population()
    mu, pi = MU[context], PI[context]
    model = np.array([[0.3, 0.3, 0.3], [0.8, 0.1, 0.5]])
    low = PI / MU <= tau
    if dr:
        expected = 0.5 * np.sum(PI * model + low * PI * (Q - model))
    else:
        expected = 0.5 * np.sum(PI * np.where(low, Q, model))
    value, used = switch_estimator(rewards, actions, mu, pi, model[context],
                                   tau=tau, doubly_robust=dr)
    assert value == pytest.approx(expected)
    assert used == tau


def test_switch_limits_and_threshold_is_inclusive():
    context, actions, rewards = population()
    mu, pi, model = MU[context], PI[context], np.full((20, 3), 0.25)
    direct, _ = switch_estimator(rewards, actions, mu, pi, model, tau=0.0)
    assert direct == pytest.approx(0.25)
    ips, _ = switch_estimator(rewards, actions, mu, pi, model, tau=np.inf)
    assert ips == pytest.approx(TRUE_VALUE)
    # a weight equal to tau stays on the weighted side
    value, _ = switch_estimator([1.0], [0], [[0.25, 0.75]], [[0.5, 0.5]],
                                tau=2.0)
    assert value == pytest.approx(2.0)


def test_switch_without_model_is_trimmed_ips():
    rewards, actions, mu, pi, _ = random_log(2)
    rows = np.arange(len(rewards))
    w = pi[rows, actions] / mu[rows, actions]
    value, _ = switch_estimator(rewards, actions, mu, pi, tau=1.3)
    assert value == pytest.approx(np.mean(rewards * w * (w <= 1.3)))


@pytest.mark.parametrize("dr", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_switch_selected_tau_matches_brute_force(seed, dr):
    rewards, actions, mu, pi, model = random_log(seed, n=2 + seed % 25,
                                                 k=2 + seed % 3)
    bound = 1.0 if seed % 2 else np.ones_like(mu) * 1.5
    # small bounds favour a small tau, large bounds a large one
    bound = bound * (1.0 if seed % 4 < 2 else 3.0)
    value, tau = switch_estimator(rewards, actions, mu, pi, model,
                                  max_reward=bound, doubly_robust=dr)
    expected_tau = brute_tau(rewards, actions, mu, pi, model, bound, dr)
    assert tau == expected_tau
    assert value == pytest.approx(
        brute_rounds(rewards, actions, mu, pi, model, tau, dr).mean())


def test_switch_selected_tau_with_ties_and_zero_probabilities():
    """Equal weights, zero target probabilities and an exact model."""
    mu = np.array([[0.5, 0.25, 0.25]] * 6)
    pi = np.array([[0.5, 0.5, 0.0]] * 6)
    actions = np.array([0, 0, 1, 1, 2, 0])
    rewards = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    model = np.full((6, 3), 0.5)
    _, tau = switch_estimator(rewards, actions, mu, pi, model, max_reward=1.0)
    assert tau == brute_tau(rewards, actions, mu, pi, model, 1.0, False)


def test_switch_selection_prefers_unbiased_side_and_direct_method():
    # one round: the variance is 0 for each tau, so only the bias decides
    _, tau = switch_estimator([1.0], [0], [[0.01, 0.99]], [[0.99, 0.01]],
                              max_reward=1.0)
    assert tau == pytest.approx(99.0)
    # huge weights on rare logged actions and a small bound: use the model
    mu = np.array([[0.001, 0.999]] * 2)
    pi = np.array([[1.0, 0.0]] * 2)
    model = np.full((2, 2), 0.5)
    value, tau = switch_estimator([1.0, 0.0], [0, 1], mu, pi, model,
                                  max_reward=1.0)
    assert (value, tau) == (pytest.approx(0.5), 0.0)


def test_switch_is_deterministic_and_leaves_input_alone():
    log = random_log(3)
    copies = [a.copy() for a in log]
    first = switch_estimator(*log, max_reward=1.0)
    assert switch_estimator(*log, max_reward=1.0) == first
    for before, after in zip(copies, log):
        np.testing.assert_array_equal(before, after)


def test_switch_recovers_a_known_policy_from_simulated_logs():
    rng = np.random.default_rng(0)
    n = 40000
    context = rng.integers(2, size=n)
    mu, pi = MU[context], PI[context]
    actions = (rng.random(n)[:, None] > np.cumsum(mu, axis=1)).sum(axis=1)
    rewards = (rng.random(n) < Q[context, actions]).astype(float)
    value, _ = switch_estimator(rewards, actions, mu, pi, max_reward=1.0)
    assert value == pytest.approx(TRUE_VALUE, abs=0.02)
    rows = np.arange(n)
    snips = self_normalized_ips(rewards, mu[rows, actions], pi[rows, actions])
    assert snips == pytest.approx(TRUE_VALUE, abs=0.02)


GOOD = dict(rewards=[1.0, 0.0], actions=[0, 1],
            logging_policy=[[0.5, 0.5], [0.5, 0.5]],
            target_policy=[[1.0, 0.0], [0.0, 1.0]], max_reward=1.0)


@pytest.mark.parametrize("change, message", [
    (dict(rewards=[1.0]), "one value per row"),
    (dict(actions=[0]), "one value per row"),
    (dict(actions=[0, 2]), "integers"),
    (dict(actions=[0, -1]), "integers"),
    (dict(actions=[0.0, 1.0]), "integers"),
    (dict(target_policy=[[1.0, 0.0]]), "shape"),
    (dict(target_policy=[1.0, 0.0]), "2D"),
    (dict(target_policy=[[0.6, 0.6], [0.0, 1.0]]), "distribution"),
    (dict(logging_policy=[[1.5, -0.5], [0.5, 0.5]]), "distribution"),
    (dict(logging_policy=[[0.0, 1.0], [0.5, 0.5]]), "probability 0"),
    (dict(logging_policy=[[1.0, 0.0], [1.0, 0.0]],
          target_policy=[[1.0, 0.0], [1.0, 0.0]]), "probability 0"),
    # the logged action has support, another action of the target has none
    (dict(logging_policy=[[1.0, 0.0], [0.5, 0.5]],
          target_policy=[[0.5, 0.5], [0.0, 1.0]]), "probability 0"),
    (dict(rewards=[np.nan, 0.0]), "NaN"),
    (dict(reward_predictions=[[0.5, 0.5]]), "reward_predictions"),
    (dict(max_reward=None), "max_reward"),
    (dict(max_reward=0.5), "lie in"),
    (dict(rewards=[-1.0, 0.0]), "lie in"),
    (dict(reward_predictions=[[2.0, 0.0], [0.0, 0.0]]), "lie in"),
    (dict(tau=-1.0), "tau"),
    (dict(tau=np.nan), "tau"),
])
def test_switch_rejects_bad_input(change, message):
    with pytest.raises(ValueError, match=message):
        switch_estimator(**{**GOOD, **change})


def test_switch_rejects_an_empty_log():
    with pytest.raises(ValueError):
        switch_estimator([], [], np.empty((0, 2)), np.empty((0, 2)), tau=1.0)


def test_switch_fixed_tau_allows_losses():
    value, _ = switch_estimator(**{**GOOD, "rewards": [-1.0, -3.0],
                                   "max_reward": None, "tau": 5.0})
    assert value == pytest.approx((-2.0 - 6.0) / 2)


@pytest.mark.parametrize("seed", range(60))
def test_switch_selected_tau_with_many_equal_weights(seed):
    """A tau cannot put only some of the equal weights on the weighted side."""
    rng = np.random.default_rng(seed)
    n = 2 + seed % 7
    rows = np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]])
    mu, pi = rows[rng.integers(3, size=n)], rows[rng.integers(3, size=n)]
    actions = rng.integers(3, size=n)
    rewards = rng.integers(2, size=n).astype(float)
    model = rng.integers(3, size=(n, 3)) / 2
    bound = [1.0, 3.0][seed % 2]
    _, tau = switch_estimator(rewards, actions, mu, pi, model,
                              max_reward=bound)
    assert tau == brute_tau(rewards, actions, mu, pi, model, bound, False)


def test_switch_takes_the_largest_of_equal_thresholds():
    # a bound of 0 makes variance and bias 0 for each tau
    _, tau = switch_estimator([0.0], [0], [[0.25, 0.75]], [[0.5, 0.5]],
                              max_reward=0.0)
    assert tau == 2.0


def test_switch_reward_bound_is_the_bound_of_the_logged_action():
    """R_max(x, a) of the paper: a reward is checked against its own action."""
    policy = [[0.5, 0.5], [0.5, 0.5]]
    bound = np.array([[1.0, 5.0], [1.0, 5.0]])
    value, tau = switch_estimator([3.0, 0.5], [1, 0], policy, policy,
                                  max_reward=bound)
    # all weights are 1, so the only unbiased choice is IPS: (3 + 0.5) / 2
    assert (value, tau) == (pytest.approx(1.75), 1.0)
    with pytest.raises(ValueError, match="lie in"):
        switch_estimator([3.0, 0.5], [0, 0], policy, policy, max_reward=bound)
    with pytest.raises(ValueError, match="lie in"):
        switch_estimator([0.5, 0.5], [0, 0], policy, policy,
                         [[2.0, 0.0], [0.0, 0.0]], max_reward=bound)
