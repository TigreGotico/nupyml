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
| `causal` | `InversePropensityWeighting`, `DoublyRobust`, `InstrumentalVariables`, `DoubleML`, `TLearner`, `XLearner`, `RLearner`, `CausalForest`, `RegressionDiscontinuity`, `SyntheticControl`, `difference_in_differences`, `notears_linear` |
| `explain` | `KernelSHAP`, `TreeSHAP`, `LIME`, `partial_dependence`, `ice`, `integrated_gradients`, `accumulated_local_effects`, `h_statistic`, `Anchors`, `counterfactual`, `surrogate_tree`, `ExplainableBoostingClassifier` |
| `fairness` | Group metrics (demographic parity, equal opportunity, equalised odds, predictive parity), `Reweighing`, `CorrelationRemover`, `ExponentiatedGradientReduction`, `ThresholdOptimizer` |
| `rl` | Bandits (`EpsilonGreedy`, `UCB1`, `ThompsonSampling`, `LinUCB`, `EXP3`), tabular RL (`QLearning`, `SARSA`), `DQN`, `PPO`, `DDPG`, `TD3`, `SAC`, `MCTS`, `DynaQ` |
| `evolutionary` | `CMAES`, `EvolutionStrategy`, `DifferentialEvolution`, `SHADE`, `ParticleSwarm`, `GeneticProgram`, `CartesianGP`, `SymbolicRegressor`, `NSGA2`, `SPEA2`, `MOEAD`, `NEAT`, `MAPElites`, `NoveltySearch`, `IslandModelGA`, `AntColonyOptimization`, `HarmonySearch`, `MemeticAlgorithm`, `UMDA`, `CompactGA`, `GreyWolfOptimizer` |
| `optimize` | `linprog_simplex`, `quadratic_program`, `conjugate_gradient`, `fista`, `admm_lasso`, `nelder_mead`, `lbfgs`, `levenberg_marquardt`, `frank_wolfe`, `powell`, `cross_entropy_method`, `trust_region_newton_cg`, `interior_point_qp`, `slsqp`, `augmented_lagrangian`, `spsa`, `svrg`, `saga`, `mirror_descent`, `owlqn`, `proximal_newton`, `basin_hopping`, `simulated_annealing`, `particle_swarm` |
| `signal` | `dwt`, `idwt`, `wavelet_denoise`, `stft`, `spectrogram`, `mel_spectrogram`, `mfcc`, `emd`, `find_peaks`, `envelope`, `zero_crossing_rate` |
| `tensor`, `matrix` | `cp_decomposition`, `tucker_decomposition`, `tensor_train`, `non_negative_cp`, `RobustPCA`, `SoftImpute`, `singular_value_threshold` |
| `ordinal`, `nonparametric` | `OrdinalLogistic`, `OrdinalRidge`, `GAM`, `LOESS`, `MARS`, `RuleFit`, `KernelRidge`, `NadarayaWatson`, `ConditionalKDE`, `SplineTransformer` |
| `search`, `streaming`, `patterns` | `LSHForest`, `IVFIndex`, `ProductQuantizer`, `BloomFilter`, `CountMinSketch`, `HyperLogLog`, `TDigest`, `FTRLProximal`, `Hedge`, `HoeffdingTree`, `OnlineCovariance`, `OnlineQuantile`, `apriori`, `fpgrowth`, `eclat`, `prefixspan`, `gsp`, `rulegrowth` |

`TBATS` fits a state space model by maximum likelihood, so its level, slope and seasons adapt over time. `method="regression"` fits one line and fixed waves by least squares, which is faster. `aic_` compares numbers of waves and ARMA orders on one series.

## Sequential rules

`rulegrowth` finds rules of the form "after A and B comes C" in many ordered logs, for example one log for each day. The order inside each side of a rule is free. All items of the left side come before all items of the right side. `support` is the fraction of the logs where the rule holds. `confidence` is the fraction of the logs with the left side where the rule holds. An element of a log is one event, or a set of events at the same time.

```python
from nupyml.patterns import rulegrowth

days = [["door", "lights", "radio"], ["lights", "door", "radio"], ["door", "lights"]]
rules = rulegrowth(days, min_support=0.6, min_confidence=0.6, max_consequent=1)
for r in rules:
    if len(r["antecedent"]) == 2:
        print(sorted(r["antecedent"]), "=>", sorted(r["consequent"]), round(r["confidence"], 2))
# ['door', 'lights'] => ['radio'] 0.67
```

The number of rules can grow exponentially when `min_support` is low and the logs are long. Set `max_antecedent` and `max_consequent`, or raise `min_support`.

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
