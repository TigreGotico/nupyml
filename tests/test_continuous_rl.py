"""H6: continuous-control RL (DDPG, TD3, SAC), GAE, and MCTS.

The three actor-critic agents are trained on a 1-D reacher (move a point to a
goal, continuous action) and must beat a random policy; GAE must match its
recursive definition; MCTS must pick the winning arm of a two-armed tree.
"""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from nupyml.nn import Linear
from nupyml.rl import DDPG, TD3, SAC, generalized_advantage_estimation, MCTS


class Reacher:
    """Continuous control: move a point to a goal; reward = -distance."""

    def __init__(self, goal=0.7, rng=None):
        self.goal = goal
        self.rng = rng or np.random.RandomState(0)

    def reset(self):
        self.s = np.array([self.rng.uniform(-1, 1)])
        self.t = 0
        return self.s.copy()

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.s = np.clip(self.s + 0.15 * a, -1.5, 1.5)
        self.t += 1
        return self.s.copy(), float(-abs(self.s[0] - self.goal)), self.t >= 15


def _train_eval(agent, is_off_policy, episodes=60, seed=0):
    rng = np.random.RandomState(seed)
    for _ in range(episodes):
        env = Reacher(rng=rng); s = env.reset(); done = False
        while not done:
            a = agent.act(s, 0.2) if is_off_policy else agent.act(s)
            s2, r, done = env.step(a)
            agent.remember(s, a, r, s2, done)
            agent.update(32)
            s = s2
    rets = []
    for _ in range(15):
        env = Reacher(rng=rng); s = env.reset(); done = False; R = 0.0
        while not done:
            a = agent.act(s, 0.0) if is_off_policy else agent.act(s, deterministic=True)
            s, r, done = env.step(a); R += r
        rets.append(R)
    return np.mean(rets)


def _random_return(seed=0):
    rng = np.random.RandomState(seed + 99)
    rets = []
    for _ in range(15):
        env = Reacher(rng=rng); env.reset(); done = False; R = 0.0
        while not done:
            _, r, done = env.step(rng.uniform(-1, 1, 1)); R += r
        rets.append(R)
    return np.mean(rets)


@pytest.mark.parametrize("make,off", [
    (lambda: DDPG(1, 1, hidden=16, random_state=0), True),
    (lambda: TD3(1, 1, hidden=16, random_state=0), True),
    (lambda: SAC(1, 1, hidden=16, random_state=0), False),
], ids=["ddpg", "td3", "sac"])
def test_continuous_agent_beats_random(make, off):
    learned = _train_eval(make(), off)
    assert learned > _random_return()


def test_td3_has_twin_critics():
    td3 = TD3(1, 1, hidden=8, random_state=0)
    assert hasattr(td3, "critic") and hasattr(td3, "critic2")   # the twin critics


def test_gae_matches_recursive_definition():
    rewards = [1.0, 1.0, 1.0]
    values = [0.5, 0.5, 0.5, 0.0]
    dones = [0, 0, 1]
    adv = generalized_advantage_estimation(rewards, values, dones,
                                           gamma=0.99, lam=0.95)
    # last step: delta = 1 + 0 - 0.5 = 0.5 (terminal) -> adv[-1] = 0.5
    assert adv[-1] == pytest.approx(0.5)
    assert len(adv) == 3 and adv[0] > adv[1] > adv[2]   # advantage accumulates back


def test_mcts_picks_the_winning_arm():
    class TwoArm:
        def legal_actions(self, s):
            return [0, 1] if s == 0 else []
        def step(self, s, a):
            return (1 if a == 1 else 2), (1.0 if a == 1 else 0.0), True
    m = MCTS(TwoArm(), n_simulations=80, random_state=0)
    assert m.search(0) == 1                            # the arm that returns reward 1


class ShortWin:
    """Move 0 ends the game with 1.0. Move 1 opens a long line that pays 0.3."""

    def legal_actions(self, s):
        return [0, 1]

    def step(self, s, a):
        if s == 0:
            return (-1, 1.0, True) if a == 0 else (1, 0.0, False)
        s = 2 * s + a
        return s, 0.3 * (s >= 64), s >= 64


def test_mcts_counts_a_move_that_ends_the_game_on_each_visit():
    picks = [MCTS(ShortWin(), 200, random_state=i).search(0) for i in range(10)]
    assert picks == [0] * 10


class RewardTree:
    """Each move of a tree with 3 moves a level pays a random reward."""

    depth = 4

    def __init__(self, seed):
        rng = np.random.RandomState(seed)
        self.pay = {}
        level = [()]
        for _ in range(self.depth):
            level = [s + (a,) for s in level for a in range(3)]
            self.pay.update((s, rng.rand() / self.depth) for s in level)

    def legal_actions(self, s):
        return [] if len(s) == self.depth else [0, 1, 2]

    def step(self, s, a):
        s = tuple(s) + (a,)
        return s, self.pay[s], len(s) == self.depth

    def best_return(self, s):
        """Exhaustive search from the move that led to ``s``."""
        return self.pay[s] + max((self.best_return(s + (a,))
                                  for a in self.legal_actions(s)), default=0.0)


def test_mcts_adds_the_rewards_on_the_way():
    loss = []
    for seed in range(15):
        env = RewardTree(seed)
        values = [env.best_return((a,)) for a in range(3)]
        move = MCTS(env, 1000, random_state=seed).search(())
        loss.append(max(values) - values[move])
    assert np.mean(loss) < 0.01


class TwoCorridors:
    """Two corridors of 40 forced moves. Only the end of the second one pays."""

    def legal_actions(self, s):
        return [0, 1] if s == (0, 0) else [0]

    def step(self, s, a):
        lane, place = (a, 1) if s == (0, 0) else (s[0], s[1] + 1)
        return (lane, place), float(lane == 1 and place == 40), place == 40


def test_mcts_playouts_see_past_the_tree():
    """Ten simulations add ten states to the tree, far from either end."""
    assert MCTS(TwoCorridors(), 10, random_state=0).search((0, 0)) == 1


LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6)]


def _wins(board, player):
    return any(all(board[i] == player for i in line) for line in LINES)


def _put(board, square, player):
    return board[:square] + (player,) + board[square + 1:]


class TicTacToe:
    """The agent plays 1. The environment answers with a random move of 2."""

    def __init__(self, seed):
        self.rng = np.random.RandomState(seed)

    def legal_actions(self, board):
        return [i for i in range(9) if board[i] == 0]

    def step(self, board, a):
        board = _put(board, a, 1)
        free = self.legal_actions(board)
        if _wins(board, 1) or not free:
            return board, float(_wins(board, 1)), True
        board = _put(board, free[self.rng.randint(len(free))], 2)
        lost = _wins(board, 2)
        return board, -float(lost), lost or not self.legal_actions(board)

    def value(self, board, a):
        """Expected result of a move, with perfect play after it."""
        board = _put(board, a, 1)
        free = self.legal_actions(board)
        if _wins(board, 1) or not free:
            return float(_wins(board, 1))
        total = 0.0
        for o in free:
            after = _put(board, o, 2)
            total += -1.0 if _wins(after, 2) else max(
                (self.value(after, b) for b in self.legal_actions(after)), default=0.0)
        return total / len(free)


@pytest.mark.parametrize("board", [
    (1, 1, 0, 2, 2, 0, 0, 0, 0),
    (1, 2, 0, 0, 2, 0, 0, 0, 1),
    (2, 1, 0, 0, 1, 0, 0, 2, 0),
    (0, 2, 1, 0, 1, 0, 2, 0, 0),
])
def test_mcts_agrees_with_expectimax_on_tic_tac_toe(board):
    env = TicTacToe(0)
    values = {a: env.value(board, a) for a in env.legal_actions(board)}
    for seed in range(5):
        move = MCTS(TicTacToe(seed), 600, random_state=seed).search(board)
        assert values[move] > max(values.values()) - 0.05


def test_mcts_without_a_legal_move_says_so():
    with pytest.raises(ValueError, match="no legal action"):
        MCTS(RewardTree(0), 5).search((0, 0, 0, 0))


@pytest.mark.parametrize("act_limit", [1.0, 2.5])
def test_sac_log_probability_is_the_density_of_the_action(act_limit):
    agent = SAC(2, 2, act_limit=act_limit, random_state=0)
    states = np.tile([0.3, -0.7], (200, 1))
    out = agent.actor(states).data[0]
    mean, std = out[:2], np.exp(np.clip(out[2:], -5, 2))
    actions, logp = agent._sample_action(states)
    a = actions.data

    def cdf(x):
        return norm.cdf((np.arctanh(x / act_limit) - mean) / std)

    h = 1e-5 * (act_limit - np.abs(a))
    density = (cdf(a + h) - cdf(a - h)) / (2 * h)
    assert np.allclose(logp.data, np.log(density).sum(axis=1), atol=1e-3)


def test_sac_log_probability_is_finite_at_the_bound():
    agent = SAC(1, 1, random_state=0)
    list(agent.actor.parameters())[-1].data[...] = [50.0, 0.0]    # mean, log std
    a, logp = agent._sample_action(np.zeros((5, 1)))
    assert np.all(a.data == 1.0) and np.all(np.isfinite(logp.data))


def test_sac_without_reward_spreads_over_the_action_range():
    """With no reward the best policy has the largest entropy on [-1, 1]. The
    best squashed Gaussian has the variance that quadrature and scipy give here."""
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()

    def negative_entropy(log_std):
        u = z * np.exp(log_std)
        return -(log_std + w @ (2 * (np.log(2) - u - np.logaddexp(0, -2 * u))))

    std = np.exp(minimize_scalar(negative_entropy, bounds=(-3, 2), method="bounded").x)
    variance = w @ np.tanh(z * std) ** 2

    agent = SAC(1, 1, hidden=16, lr=1e-2, random_state=0)
    for _ in range(64):
        agent.remember([0.0], agent.act([0.0]), 0.0, [0.0], True)
    for _ in range(400):
        agent.update(64)
    actions = agent._sample_action(np.zeros((4000, 1)))[0].data
    assert actions.var() == pytest.approx(variance, abs=0.05)


def test_sac_deterministic_action_is_the_squashed_mean():
    agent = SAC(2, 1, act_limit=2.0, random_state=0)
    state = np.array([0.4, -1.0])
    expected = 2.0 * np.tanh(agent.actor(state[None]).data[0, :1])
    assert np.allclose(agent.act(state, deterministic=True), expected)
    assert np.allclose(agent.act(state, deterministic=True), expected)
    assert not np.allclose(agent.act(state), agent.act(state))


def test_sac_actor_follows_the_smaller_critic():
    """min(10 + a, -a) falls with a, although the first critic rises."""
    agent = SAC(1, 1, hidden=8, alpha=0.0, lr=1e-2, random_state=0)
    for name, slope, bias in [("q1", 1.0, 10.0), ("q2", -1.0, 0.0)]:
        critic = Linear(2, 1)
        critic.weight.data[...] = np.reshape([0.0, slope], critic.weight.data.shape)
        critic.bias.data[...] = bias
        setattr(agent, name, critic)
        setattr(agent, "t" + name, critic)
    for _ in range(32):
        agent.remember([0.0], [0.0], 0.0, [0.0], True)
    for _ in range(100):
        agent.update(32)
    assert agent.act([0.0], deterministic=True)[0] < -0.5


@pytest.mark.parametrize("act_limit", [1.0, 100.0])
def test_exploration_noise_is_a_share_of_the_action_range(act_limit):
    agent = DDPG(1, 1, act_limit=act_limit, random_state=0)
    actions = np.array([agent.act([0.0], noise=0.1) for _ in range(2000)])
    assert actions.std() == pytest.approx(0.1 * act_limit, rel=0.1)


def _target_actions(agent, count):
    """The smoothed actions that one update gives to the target critic."""
    seen, critic = [], agent.t_critic
    agent.t_critic = lambda sa: (seen.append(sa.data[:, 1]), critic(sa))[1]
    for _ in range(count):
        agent.remember([0.0], [0.0], 0.0, [0.0], False)
    agent.update(count)                      # the first update leaves the actor alone
    return seen[0]


@pytest.mark.parametrize("act_limit", [1.0, 100.0])
def test_td3_smoothing_noise_is_clipped_and_scaled(act_limit):
    agent = TD3(1, 1, act_limit=act_limit, target_noise=0.2, noise_clip=0.3, random_state=0)
    for p in agent.t_actor.parameters():
        p.data[...] = 0.0                                          # the target action is 0
    noise = _target_actions(agent, 3000) / act_limit
    z = 1.5                                                        # noise_clip / target_noise
    inside = norm.cdf(z) - norm.cdf(-z)
    assert np.abs(noise).max() == pytest.approx(0.3, abs=1e-6)
    assert np.mean(np.abs(noise) < 0.2999) == pytest.approx(inside, abs=0.02)


def test_td3_saved_without_a_noise_clip_uses_the_default():
    agent = TD3(1, 1, random_state=0)
    del agent.__dict__["noise_clip"]
    assert np.abs(_target_actions(agent, 200)).max() <= 1.0
    assert agent.noise_clip == 0.5
