# nupyml.rl
<!-- agent-hint
covers: public classes and functions of nupyml.rl, with signatures
source: nupyml/rl/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

20 classes and 3 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ActorCritic` | class | `(n_features, n_actions, hidden=(32,), gamma=0.99, learning_rate=0.01, value_coef=0.5, random_state=None)` | Two heads: an actor that acts, a critic that judges -- a LEARNED baseline. |
| `CombinatorialBandit` | class | `(n_arms, k, random_state=None)` | Choose a SUBSET of arms each round (semi-bandit feedback). |
| `DDPG` | class | `(state_dim, action_dim, hidden=64, gamma=0.99, tau=0.01, lr=0.001, act_limit=1.0, random_state=None)` | Deep Deterministic Policy Gradient -- continuous control (Lillicrap, 2016). |
| `DQN` | class | `(n_features, n_actions, hidden=(64,), gamma=0.99, lr=0.001, buffer_size=10000, batch_size=64, target_sync=100, random_state=None)` | Deep Q-Network: a neural Q-function with replay and a target net (Mnih, 2015). |
| `DynaQ` | class | `(n_states, n_actions, gamma=0.95, lr=0.1, epsilon=0.1, n_planning=10, random_state=None)` | Dyna-Q: interleave real experience with PLANNING on a learned model |
| `EXP3` | class | `(n_arms, gamma=0.1, random_state=None)` | The ADVERSARIAL bandit: rewards chosen by an opponent, not by chance. |
| `EpsilonGreedy` | class | `(n_arms, epsilon=0.1, epsilon_decay=1.0, random_state=None)` | Pull the best arm, except explore at random with probability epsilon. |
| `ExpectedSARSA` | class | `(n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, epsilon_decay=1.0, random_state=None)` | SARSA using the EXPECTED next value under the policy, not a sample of it. |
| `LinUCB` | class | `(n_arms, n_features, alpha=1.0, random_state=None)` | Contextual bandit: UCB when the reward is linear in arm FEATURES. |
| `LinearThompsonSampling` | class | `(n_features, alpha=1.0, v=1.0, random_state=None)` | Contextual bandit by POSTERIOR SAMPLING of a linear reward model |
| `MCTS` | class | `(env, n_simulations=200, c=1.4, max_depth=50, random_state=None)` | Monte Carlo Tree Search -- planning by selective look-ahead (UCT). |
| `PPO` | class | `(n_features, n_actions, hidden=(64,), gamma=0.99, lr=0.003, clip_eps=0.2, epochs=6, random_state=None)` | Proximal Policy Optimization -- take the biggest SAFE policy step |
| `QLearning` | class | `(n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, epsilon_decay=1.0, random_state=None)` | Off-policy TD control: learn the value of the GREEDY policy while exploring. |
| `REINFORCE` | class | `(n_features, n_actions, hidden=(32,), gamma=0.99, learning_rate=0.01, normalize_returns=True, random_state=None)` | Monte-Carlo policy gradient: the theorem, applied episode by episode. |
| `SAC` | class | `(state_dim, action_dim, hidden=64, gamma=0.99, tau=0.01, lr=0.001, alpha=0.2, act_limit=1.0, random_state=None)` | Soft Actor-Critic -- maximum-ENTROPY continuous control (Haarnoja, 2018). |
| `SARSA` | class | `(n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, epsilon_decay=1.0, random_state=None)` | On-policy TD control: learn the value of the policy you ACTUALLY follow. |
| `SleepingBandit` | class | `(n_arms, random_state=None)` | A bandit where only a SUBSET of arms is AVAILABLE each round. |
| `TD3` | class | `(state_dim, action_dim, hidden=64, gamma=0.99, tau=0.01, lr=0.001, act_limit=1.0, policy_delay=2, target_noise=0.2, random_state=None, noise_clip=0.5)` | Twin Delayed DDPG -- fix DDPG's overestimation (Fujimoto et al., 2018). |
| `ThompsonSampling` | class | `(n_arms, random_state=None)` | Probability matching: pull each arm as often as it is probably the best. |
| `UCB1` | class | `(n_arms, c=2.0, random_state=None)` | Optimism under uncertainty: pull the arm with the highest UPPER bound. |
| `generalized_advantage_estimation` | function | `(rewards, values, dones, gamma=0.99, lam=0.95)` | GAE: a bias-variance knob for the advantage estimate (Schulman, 2016). |
| `policy_iteration` | function | `(P, R, gamma=0.9, max_iter=1000)` | Plan by alternating exact evaluation and greedy improvement. |
| `value_iteration` | function | `(P, R, gamma=0.9, tol=1e-06, max_iter=1000)` | Plan the optimal values when the dynamics are known. |

---
[← nupyml.registry](registry.md) · [Home](../index.md) · [nupyml.search →](search.md)
