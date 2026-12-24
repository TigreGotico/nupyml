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
| `tsclass` | `Rocket`, `MiniRocket`, `BOSS`, `ShapeletTransform`, `KNeighborsTimeSeriesClassifier`, `matrix_profile` with `motif` and `discord` |
| `sequence` | `dtw_distance`, `dtw_path`, `SPRING` (a template in a stream), edit distances, and the taggers of [Sequence labelling](../09-sequence-labelling.md) |
| `causal` | `InversePropensityWeighting`, `DoublyRobust`, `InstrumentalVariables`, `DoubleML`, `TLearner`, `XLearner`, `RLearner`, `CausalForest`, `RegressionDiscontinuity`, `SyntheticControl`, `difference_in_differences`, `notears_linear`, `self_normalized_ips`, `switch_estimator` |
| `explain` | `KernelSHAP`, `TreeSHAP`, `LIME`, `partial_dependence`, `ice`, `integrated_gradients`, `accumulated_local_effects`, `h_statistic`, `Anchors`, `counterfactual`, `surrogate_tree`, `ExplainableBoostingClassifier`, `knn_shapley` |
| `fairness` | Group metrics (demographic parity, equal opportunity, equalised odds, predictive parity), `Reweighing`, `CorrelationRemover`, `ExponentiatedGradientReduction`, `ThresholdOptimizer` |
| `rl` | Bandits (`EpsilonGreedy`, `UCB1`, `ThompsonSampling`, `LinUCB`, `EXP3`), tabular RL (`QLearning`, `SARSA`), `DQN`, `PPO`, `DDPG`, `TD3`, `SAC`, `MCTS`, `DynaQ` |
| `evolutionary` | `CMAES`, `EvolutionStrategy`, `DifferentialEvolution`, `SHADE`, `ParticleSwarm`, `GeneticProgram`, `CartesianGP`, `SymbolicRegressor`, `NSGA2`, `SPEA2`, `MOEAD`, `NEAT`, `MAPElites`, `NoveltySearch`, `IslandModelGA`, `AntColonyOptimization`, `HarmonySearch`, `MemeticAlgorithm`, `UMDA`, `CompactGA`, `GreyWolfOptimizer` |
| `optimize` | `linprog_simplex`, `quadratic_program`, `conjugate_gradient`, `fista`, `admm_lasso`, `nelder_mead`, `lbfgs`, `levenberg_marquardt`, `frank_wolfe`, `powell`, `cross_entropy_method`, `trust_region_newton_cg`, `interior_point_qp`, `slsqp`, `augmented_lagrangian`, `spsa`, `svrg`, `saga`, `mirror_descent`, `owlqn`, `proximal_newton`, `basin_hopping`, `simulated_annealing`, `particle_swarm`, `greedy_set_cover` |
| `signal` | `dwt`, `idwt`, `wavelet_denoise`, `stft`, `istft`, `spectrogram`, `mel_spectrogram`, `mfcc`, `emd`, `find_peaks`, `envelope`, `zero_crossing_rate`, `permutation_entropy`. Speech: `delta`, `shifted_delta_cepstra`, `cmvn`, `PCEN`, `levinson_durbin`, `lpc`, `lpc_to_cepstrum`, `real_cepstrum`, `lpc_to_lsf`, `lsf_to_lpc`, `preemphasis`, `rasta_filter`, `plp`, `detect_endpoints`, `StatisticalVAD`, `yin`. Filters and rates: `butterworth`, `sos_filter`, `SOSFilter`, `filtfilt_sos`, `kaiser_fir`, `resample_poly`, `Resampler`. Echo and noise: `NLMSEchoCanceller`, `MultidelayEchoCanceller`, `KalmanEchoCanceller`, `UnbiasedMMSENoiseTracker`, `MCRANoiseTracker`, `log_mmse_gain`, `OMLSAEnhancer` |
| `tensor`, `matrix` | `cp_decomposition`, `tucker_decomposition`, `tensor_train`, `non_negative_cp`, `RobustPCA`, `SoftImpute`, `singular_value_threshold` |
| `ordinal`, `nonparametric` | `OrdinalLogistic`, `OrdinalRidge`, `GAM`, `LOESS`, `MARS`, `RuleFit`, `KernelRidge`, `NadarayaWatson`, `ConditionalKDE`, `SplineTransformer` |
| `search`, `streaming`, `patterns` | `LSHForest`, `IVFIndex`, `ProductQuantizer`, `BloomFilter`, `CountMinSketch`, `HyperLogLog`, `TDigest`, `FTRLProximal`, `Hedge`, `HoeffdingTree`, `OnlineCovariance`, `OnlineQuantile`, `apriori`, `fpgrowth`, `eclat`, `prefixspan`, `gsp`, `high_utility_itemsets`, `frequent_subgraphs`, `rulegrowth` |

`ThresholdOptimizer` and `ExponentiatedGradientReduction` are defined for two classes: `fit` raises `ValueError` for more.

`TBATS` fits a state space model by maximum likelihood, so its level, slope and seasons adapt over time. `method="regression"` fits one line and fixed waves by least squares, which is faster. `select_tbats` chooses the number of waves, the trend, the transform and the ARMA order by AIC, and returns the fitted model.

`MiniRocket` turns each series into the proportion of positive values of 84 fixed filters, at several dilations. `MiniRocketClassifier` adds a ridge classifier. Use it as a fast first model for short series of one length, with at least 9 points. `alpha` is the ridge penalty. By default the classifier chooses it by leave-one-out error.

```python
import numpy as np
from nupyml.tsclass import MiniRocketClassifier

rng = np.random.RandomState(0)
t = np.linspace(0, 1, 64)
y = np.arange(60) % 2
X = np.sin(2 * np.pi * np.where(y, 9, 3)[:, None] * t) + 0.3 * rng.randn(60, 64)

model = MiniRocketClassifier(n_features=840, random_state=0).fit(X[:40], y[:40])
print((model.predict(X[40:]) == y[40:]).mean())
# 1.0
```

## Set cover

`greedy_set_cover` chooses sets until each item is in one of them. For a voice recording, a set is the sounds of one sentence, and its weight is the length of the sentence. Each step takes the sentence with the smallest length for each sound that is still missing. The result is near the smallest cover, but it is not always the smallest. It does not choose a sound twice on purpose, so it does not balance the number of times that each sound occurs.

```python
from nupyml.optimize import greedy_set_cover

sentences = [["a", "b", "c"], ["c", "d"], ["d", "e"], ["a", "e"]]

print(greedy_set_cover(sentences))
print(greedy_set_cover(sentences, weights=[9, 2, 2, 2]))
# [0 2]
# [1 3 0]
```

The second call shows the limit of the greedy rule. It takes three sentences with a total weight of 13. Sentences 0 and 2 cover all sounds with a weight of 11.

## Labels in the streaming learners

`FTRLProximal`, `OnlineGradientDescent` and `HoeffdingTree` accept labels of any kind. `fit(X, y)` finds the classes in `y` and starts a new model. `partial_fit(x, y)` adds one example, and it cannot see the labels that come later. Give all the classes to the first call: `partial_fit(x, y, classes=["ham", "spam"])`. Without `classes`, the labels are 0 and 1, or 0 to `n_classes - 1` for `HoeffdingTree`. Another label raises an error. A fraction such as 0.2 is not a class, so these learners refuse probabilities as targets.

`PUClassifier` in `semi_supervised` reads `pos_label` (1 by default) as the mark of a labelled positive, and one other value as the mark of an unlabeled row.

## Labels in the fairness metrics

Each group metric in `fairness` takes `pos_label`, the value of the positive label, and each other value is negative. Without `pos_label`, the labels must be 0 and 1 (or `False` and `True`), or -1 and 1, and 1 is positive. Other values raise `ValueError`. A `pos_label` that is not one of two or more labels raises `ValueError`. Data that holds one label only is accepted, because a model can select no row. A metric that takes only `y_pred` sees only the predictions. When the labels are 1 and 2 and each prediction is 1, it reads 1 as positive. Pass `pos_label` for such labels.

## The size limit of `frequent_subgraphs`

`frequent_subgraphs` grows connected patterns by one edge at a time. It tries all orders of the nodes to find equal patterns. The cost of one candidate grows with the factorial of its number of nodes, so keep `max_edges` at 5 or less. It is not the gSpan algorithm.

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

Filters, resamplers, echo cancellers and noise trackers are in the [audio front end](../06-reading-guide.md#an-audio-front-end) of the reading guide.

## Stream sketches

A sketch reads a stream once and keeps a summary of bounded size. `nupyml.search` has these sketches also.

A query refuses a size of 0 (`k`, `n_probe`) with a `ValueError`. A method that gives a list, such as `BM25.rank` or `recommend`, gives an empty list for 0.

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

## Values of training rows

`knn_shapley` gives each training row its exact Shapley value for a k-nearest-neighbour classifier. It needs held-out rows with labels that you trust, and it sorts the training rows one time for each of them. A row with a low or negative value frequently has a wrong label. Look at such rows before you remove them.

```python
import numpy as np
from nupyml.explain import knn_shapley

X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
y = np.array(["on", "off", "on", "off", "off", "off"])  # the second label is wrong
X_held = np.array([[0.05], [0.11], [0.19]])
values = knn_shapley(X, y, X_held, np.array(["on", "on", "on"]), n_neighbors=2)
print(values.argmin(), bool(values[1] < 0), round(float(values.sum()), 3))
# 1 True 0.5
```

## How the solvers and planners end

| Name | Result |
| :--- | :--- |
| `linprog_simplex` | Accepts bounds of any sign. `ValueError` for a problem with no solution or no lower bound, `RuntimeError` when `max_iter` pivots are not enough |
| `interior_point_qp` | `ValueError` when no point satisfies `G x < h`, `RuntimeError` when `max_iter` steps do not reach the tolerance, as with no lower bound |
| `MCTS` | Plans for one agent and maximises the sum of the rewards. For a game with an opponent, `step` must also play the reply |
| `DynaQ`, `REINFORCE`, `ActorCritic` | `update` takes the end of an episode as `done` or `dones`, so that no value passes from one episode to the next |
| `PPO` | `update` takes the state after the batch as `last_state` when the batch stops in the middle of an episode |
| `DDPG`, `TD3` | The noise of `act`, `target_noise` and `noise_clip` are shares of `act_limit` |
| `slsqp` | Handles equality constraints. `RuntimeError` when `max_iter` steps do not reach the tolerance, or when no step exists, as with constraints that contradict each other or no lower bound |
| `label_propagation`, `louvain` | `ValueError` for an edge weight that is negative, infinite or NaN |
| `MOEAD`, `SPEA2` | The mutation step is a tenth of the range in `bounds` |
| `MOEAD` | For three goals or more, the population is the largest regular grid of weights with at most `pop_size` points |

---
[← AutoML searchers and meta-learning](automl-and-meta.md) · [Home](../index.md)
