# Reinforcement Learning & Bandits

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.rl` — tested in `test/test_deep_rl.py`

- `EpsilonGreedy` — Pull the best arm, except explore at random with probability epsilon.
- `UCB1` — Optimism under uncertainty: pull the arm with the highest UPPER bound.
- `ThompsonSampling` — Probability matching: pull each arm as often as it is probably the best.
- `LinUCB` — Contextual bandit: UCB when the reward is linear in arm FEATURES.
- `EXP3` — The ADVERSARIAL bandit: rewards chosen by an opponent, not by chance.
- `QLearning` — Off-policy TD control: learn the value of the GREEDY policy while exploring.
- `SARSA` — On-policy TD control: learn the value of the policy you ACTUALLY follow.
- `ExpectedSARSA` — SARSA using the EXPECTED next value under the policy, not a sample of it.
- `value_iteration` — Plan the optimal values when the dynamics are known.
- `policy_iteration` — Plan by alternating exact evaluation and greedy improvement.
- `REINFORCE` — Monte-Carlo policy gradient: the theorem, applied episode by episode.
- `ActorCritic` — Two heads: an actor that acts, a critic that judges -- a LEARNED baseline.
- `DQN` — Deep Q-Network: a neural Q-function with replay and a target net (Mnih, 2015).
- `PPO` — Proximal Policy Optimization -- take the biggest SAFE policy step
- `DDPG` — Deep Deterministic Policy Gradient -- continuous control (Lillicrap, 2016).
- `TD3` — Twin Delayed DDPG -- fix DDPG's overestimation (Fujimoto et al., 2018).
- `SAC` — Soft Actor-Critic -- maximum-ENTROPY continuous control (Haarnoja, 2018).
- `generalized_advantage_estimation` — GAE: a bias-variance knob for the advantage estimate (Schulman, 2016).
- `MCTS` — Monte Carlo Tree Search -- planning by selective look-ahead (UCT).
- `LinearThompsonSampling` — Contextual bandit by POSTERIOR SAMPLING of a linear reward model
- `CombinatorialBandit` — Choose a SUBSET of arms each round (semi-bandit feedback).
- `SleepingBandit` — A bandit where only a SUBSET of arms is AVAILABLE each round.
- `DynaQ` — Dyna-Q: interleave real experience with PLANNING on a learned model

## `nupyml.streaming` — tested in `test/test_bandits2_online.py`

- `FTRLProximal` — Follow-The-Regularized-Leader: sparse online logistic regression.
- `Hedge` — Combine expert predictions online, with a regret guarantee.
- `OnlineGradientDescent` — Plain SGD as a streaming baseline, with a decaying step size.
- `HoeffdingTree` — A streaming decision tree (a.k.a. VFDT -- Very Fast Decision Tree).
- `OnlineCovariance` — Mean and covariance in ONE PASS, numerically stably (Welford, 1962).
- `OnlineQuantile` — Estimate a quantile from a stream in O(1) memory (the P^2 algorithm).

## `nupyml.active` — tested in `test/test_multilabel_active.py`

- `uncertainty_sampling` — Query where the model's TOP prediction is least confident.
- `margin_sampling` — Query where the top TWO classes are closest -- the smallest margin.
- `entropy_sampling` — Query where the full predictive distribution is most uncertain (highest
- `query_by_committee` — Query where a COMMITTEE of models disagrees most (vote entropy).
- `expected_model_change` — Query the point whose label would most CHANGE the model.
- `core_set` — Greedy k-center: pick points that best COVER the space, model-free.

_Total public names on this page: 35._
