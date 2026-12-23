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
| `search`, `streaming`, `patterns` | `LSHForest`, `IVFIndex`, `ProductQuantizer`, `BloomFilter`, `CountMinSketch`, `HyperLogLog`, `TDigest`, `FTRLProximal`, `Hedge`, `HoeffdingTree`, `OnlineCovariance`, `OnlineQuantile`, `apriori`, `fpgrowth`, `eclat`, `prefixspan`, `gsp` |

## Stream sketches

A sketch reads a stream once and keeps a summary of bounded size. `nupyml.search` has these sketches also.

| Question | Sketch |
| :--- | :--- |
| Which items are frequent? | `MisraGries`, `SpaceSaving` |
| How often did an item occur, with no bias? | `CountSketch` |
| How skewed is the stream? | `AMSSketch` |
| What is a quantile? | `GKQuantiles` (guaranteed rank error), `KLLSketch` (mergeable) |
| Which items make a weighted sample? | `WeightedReservoirSampler` |
| Is an item in the set, with deletion? | `CuckooFilter` |
| How many events, in very few bits? | `MorrisCounter` |
| Which directions hold most of the rows? | `FrequentDirections` |

A hashed sketch reads a NumPy scalar (also inside a tuple or a frozenset) as the Python value that it holds. It tells other items apart by type and value: `1`, `1.0` and `True` are three items. `nupyml.save` takes estimators only; use `pickle` to keep a sketch.

```python
from nupyml.search import SpaceSaving

sketch = SpaceSaving(k=3)
for word in "a b a c a b d a".split():
    sketch.add(word)
print(sketch.top(2))
# [('a', 4), ('b', 2)]
```

---
[← AutoML searchers and meta-learning](automl-and-meta.md) · [Home](../index.md)
