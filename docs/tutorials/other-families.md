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
| `sequence` | `dtw_distance`, `dtw_path`, `SPRING` (a template in a stream), edit distances, and the taggers of [Sequence labelling](../09-sequence-labelling.md) |
| `causal` | `InversePropensityWeighting`, `DoublyRobust`, `InstrumentalVariables`, `DoubleML`, `TLearner`, `XLearner`, `RLearner`, `CausalForest`, `RegressionDiscontinuity`, `SyntheticControl`, `difference_in_differences`, `notears_linear` |
| `explain` | `KernelSHAP`, `TreeSHAP`, `LIME`, `partial_dependence`, `ice`, `integrated_gradients`, `accumulated_local_effects`, `h_statistic`, `Anchors`, `counterfactual`, `surrogate_tree`, `ExplainableBoostingClassifier` |
| `fairness` | Group metrics (demographic parity, equal opportunity, equalised odds, predictive parity), `Reweighing`, `CorrelationRemover`, `ExponentiatedGradientReduction`, `ThresholdOptimizer` |
| `rl` | Bandits (`EpsilonGreedy`, `UCB1`, `ThompsonSampling`, `LinUCB`, `EXP3`), tabular RL (`QLearning`, `SARSA`), `DQN`, `PPO`, `DDPG`, `TD3`, `SAC`, `MCTS`, `DynaQ` |
| `evolutionary` | `CMAES`, `EvolutionStrategy`, `DifferentialEvolution`, `SHADE`, `ParticleSwarm`, `GeneticProgram`, `CartesianGP`, `SymbolicRegressor`, `NSGA2`, `SPEA2`, `MOEAD`, `NEAT`, `MAPElites`, `NoveltySearch`, `IslandModelGA`, `AntColonyOptimization`, `HarmonySearch`, `MemeticAlgorithm`, `UMDA`, `CompactGA`, `GreyWolfOptimizer` |
| `optimize` | `linprog_simplex`, `quadratic_program`, `conjugate_gradient`, `fista`, `admm_lasso`, `nelder_mead`, `lbfgs`, `levenberg_marquardt`, `frank_wolfe`, `powell`, `cross_entropy_method`, `trust_region_newton_cg`, `interior_point_qp`, `slsqp`, `augmented_lagrangian`, `spsa`, `svrg`, `saga`, `mirror_descent`, `owlqn`, `proximal_newton`, `basin_hopping`, `simulated_annealing`, `particle_swarm` |
| `signal` | `dwt`, `idwt`, `wavelet_denoise`, `stft`, `spectrogram`, `mel_spectrogram`, `mfcc`, `emd`, `find_peaks`, `envelope`, `zero_crossing_rate`. Speech: `delta`, `shifted_delta_cepstra`, `cmvn`, `PCEN`, `levinson_durbin`, `lpc`, `lpc_to_cepstrum`, `real_cepstrum`, `lpc_to_lsf`, `lsf_to_lpc`, `preemphasis`, `rasta_filter`, `plp`, `detect_endpoints`, `StatisticalVAD`, `yin` |
| `tensor`, `matrix` | `cp_decomposition`, `tucker_decomposition`, `tensor_train`, `non_negative_cp`, `RobustPCA`, `SoftImpute`, `singular_value_threshold` |
| `ordinal`, `nonparametric` | `OrdinalLogistic`, `OrdinalRidge`, `GAM`, `LOESS`, `MARS`, `RuleFit`, `KernelRidge`, `NadarayaWatson`, `ConditionalKDE`, `SplineTransformer` |
| `search`, `streaming`, `patterns` | `LSHForest`, `IVFIndex`, `ProductQuantizer`, `BloomFilter`, `CountMinSketch`, `HyperLogLog`, `TDigest`, `FTRLProximal`, `Hedge`, `HoeffdingTree`, `OnlineCovariance`, `OnlineQuantile`, `apriori`, `fpgrowth`, `eclat`, `prefixspan`, `gsp` |

`TBATS` fits a state space model by maximum likelihood, so its level, slope and seasons adapt over time. `method="regression"` fits one line and fixed waves by least squares, which is faster. `aic_` compares numbers of waves and ARMA orders on one series.

## Speech

`signal` turns audio into features (`delta` and `cmvn` after `mfcc`, `PCEN`, `plp`), finds speech (`detect_endpoints` for a quiet recording, `StatisticalVAD` with some frames of the noise) and estimates pitch (`yin`). `sequence.SPRING` finds a template in a stream. The example gets the pitch of a tone and finds a short word of three values in a stream.

```python
import numpy as np
from nupyml.sequence import SPRING
from nupyml.signal import yin

sr = 16000
f0, aperiodicity = yin(np.sin(2 * np.pi * 220 * np.arange(sr) / sr), sr)
print(round(float(np.median(f0))), bool(aperiodicity.max() < 0.1))
stream = np.array([9.0, 9, 1, 5, 2, 9, 9])
print(SPRING(threshold=1.0).fit([1.0, 5, 2]).find(stream))
# 220 True
# [(0.0, 2, 5)]
```

---
[← AutoML searchers and meta-learning](automl-and-meta.md) · [Home](../index.md)
