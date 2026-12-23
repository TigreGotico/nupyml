# Other families
<!-- agent-hint
covers: the packages that have no page of their own: time series, causal, explain, fairness, rl, evolutionary, optimize, signal, tensor, search, streaming and patterns
source: nupyml/timeseries/, nupyml/causal/, nupyml/explain/, nupyml/fairness/, nupyml/rl/, nupyml/evolutionary/, nupyml/optimize/, nupyml/signal/, nupyml/tensor/, nupyml/search/, nupyml/streaming/, nupyml/patterns/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: index.md
-->

Each family has a short summary here. The [API reference](../api/index.md) lists every name.

## Example

```python
import numpy as np
from nupyml.optimize import nelder_mead

x, fx = nelder_mead(lambda p: (p[0] - 1.0) ** 2 + (p[1] + 2.0) ** 2, np.array([0.0, 0.0]))
print(x.round(3), round(float(fx), 6))
# [ 1. -2.] 0.0
```

## Families

| Package | Contents |
| :--- | :--- |
| `timeseries` | `KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, `ParticleFilter`, `ARIMA`, `SARIMA`, `VECM`, `DynamicFactorModel`, `HoltWinters`, `STL`, `Croston`, `CrostonSBA`, `CrostonTSB`, `Theta`, `SSA`, `sax`, `GARCH`, `VAR`, `AutoETS`, `ProphetForecaster`, `MSTL`, `TBATS`, `BayesianStructuralTimeSeries`, `KalmanEM`, `reconcile_forecasts` (MinT), `NBeats`, `DeepAR`, `KShape`, `SPOT`, `BayesianVAR` |
| `tsclass` | `Rocket`, `BOSS`, `ShapeletTransform`, `KNeighborsTimeSeriesClassifier`, `matrix_profile` with `motif` and `discord` |
| `sequence` | `dtw_distance`, `dtw_path`, edit distances, and the taggers of [Sequence labelling](../09-sequence-labelling.md) |
| `causal` | `InversePropensityWeighting`, `DoublyRobust`, `InstrumentalVariables`, `DoubleML`, `TLearner`, `XLearner`, `RLearner`, `CausalForest`, `RegressionDiscontinuity`, `SyntheticControl`, `difference_in_differences`, `notears_linear`, `self_normalized_ips`, `switch_estimator` |
| `explain` | `KernelSHAP`, `TreeSHAP`, `LIME`, `partial_dependence`, `ice`, `integrated_gradients`, `accumulated_local_effects`, `h_statistic`, `Anchors`, `counterfactual`, `surrogate_tree`, `ExplainableBoostingClassifier` |
| `fairness` | Group metrics (demographic parity, equal opportunity, equalised odds, predictive parity), `Reweighing`, `CorrelationRemover`, `ExponentiatedGradientReduction`, `ThresholdOptimizer` |
| `rl` | Bandits (`EpsilonGreedy`, `UCB1`, `ThompsonSampling`, `LinUCB`, `EXP3`), tabular RL (`QLearning`, `SARSA`), `DQN`, `PPO`, `DDPG`, `TD3`, `SAC`, `MCTS`, `DynaQ` |
| `evolutionary` | `CMAES`, `EvolutionStrategy`, `DifferentialEvolution`, `SHADE`, `ParticleSwarm`, `GeneticProgram`, `CartesianGP`, `SymbolicRegressor`, `NSGA2`, `SPEA2`, `MOEAD`, `NEAT`, `MAPElites`, `NoveltySearch`, `IslandModelGA`, `AntColonyOptimization`, `HarmonySearch`, `MemeticAlgorithm`, `UMDA`, `CompactGA`, `GreyWolfOptimizer` |
| `optimize` | `linprog_simplex`, `quadratic_program`, `conjugate_gradient`, `fista`, `admm_lasso`, `nelder_mead`, `lbfgs`, `levenberg_marquardt`, `frank_wolfe`, `powell`, `cross_entropy_method`, `trust_region_newton_cg`, `interior_point_qp`, `slsqp`, `augmented_lagrangian`, `spsa`, `svrg`, `saga`, `mirror_descent`, `owlqn`, `proximal_newton`, `basin_hopping`, `simulated_annealing`, `particle_swarm` |
| `signal` | `dwt`, `idwt`, `wavelet_denoise`, `stft`, `spectrogram`, `mel_spectrogram`, `mfcc`, `emd`, `find_peaks`, `envelope`, `zero_crossing_rate` |
| `tensor`, `matrix` | `cp_decomposition`, `tucker_decomposition`, `tensor_train`, `non_negative_cp`, `RobustPCA`, `SoftImpute`, `singular_value_threshold` |
| `ordinal`, `nonparametric` | `OrdinalLogistic`, `OrdinalRidge`, `GAM`, `LOESS`, `MARS`, `RuleFit`, `KernelRidge`, `NadarayaWatson`, `ConditionalKDE`, `SplineTransformer` |
| `search`, `streaming`, `patterns` | `LSHForest`, `IVFIndex`, `ProductQuantizer`, `BloomFilter`, `CountMinSketch`, `HyperLogLog`, `TDigest`, `FTRLProximal`, `Hedge`, `HoeffdingTree`, `OnlineCovariance`, `OnlineQuantile`, `apriori`, `fpgrowth`, `eclat`, `prefixspan`, `gsp` |

`TBATS` fits a state space model by maximum likelihood, so its level, slope and seasons adapt over time. `method="regression"` fits one line and fixed waves by least squares, which is faster. `aic_` compares numbers of waves and ARMA orders on one series.

## Value of a policy from logs

A log has, for each round, the action that the logging policy chose, the probability of that choice and the reward. These two functions estimate the mean reward that a different policy would get, so you can test a dialogue rule before a user sees it. See [`causal`](../api/causal.md).

`self_normalized_ips` weights each logged reward by the target probability divided by the logging probability, and divides by the sum of the weights. `switch_estimator` uses the weights only up to a threshold `tau`. Above it, a reward model that you supply takes their place. With `tau=None` the function picks the threshold, and then needs `max_reward`.

```python
import numpy as np
from nupyml.causal import self_normalized_ips, switch_estimator

rng = np.random.default_rng(0)
n = 4000
context = rng.integers(2, size=n)
logging = np.full((n, 2), 0.5)                 # the old rule chooses at random
actions = rng.integers(2, size=n)
rewards = (rng.random(n) < np.where(actions == context, 0.8, 0.2)).astype(float)
target = np.eye(2)[context]                    # the new rule: action = context

logged = logging[np.arange(n), actions]
print(round(self_normalized_ips(rewards, logged, target[np.arange(n), actions]), 2))
value, tau = switch_estimator(rewards, actions, logging, target, max_reward=1.0)
print(round(value, 2), tau)
# 0.79
# 0.81 2.0
```

The logging policy must give a positive probability to each action that the target policy can choose. Both estimates trust the logged probabilities, so record them when you make the choice.

## How the solvers and planners end

| Name | Result |
| :--- | :--- |
| `linprog_simplex` | Accepts bounds of any sign. `ValueError` for a problem with no solution or no lower bound, `RuntimeError` when `max_iter` pivots are not enough |
| `interior_point_qp` | `ValueError` when no point satisfies `G x < h`, `RuntimeError` when `max_iter` steps do not reach the tolerance, as with no lower bound |
| `MCTS` | Plans for one agent and maximises the sum of the rewards. For a game with an opponent, `step` must also play the reply |
| `DynaQ`, `REINFORCE`, `ActorCritic` | `update` takes the end of an episode as `done` or `dones`, so that no value passes from one episode to the next |
| `MOEAD` | For three goals or more, the population is the largest regular grid of weights with at most `pop_size` points |

---
[← AutoML searchers and meta-learning](automl-and-meta.md) · [Home](../index.md)
