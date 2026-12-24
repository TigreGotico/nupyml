# Reading guide
<!-- agent-hint
covers: the order in which to read the library, and the files where the engineering is most instructive
source: nupyml/__init__.py, nupyml/autograd/tensor.py, nupyml/svm/__init__.py, nupyml/ensemble/_hist_gb.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 07-contributing.md
-->

The library is written to be read. Each module docstring explains its family: what the family assumes, when it is the wrong tool, and why its algorithms differ. Read those first. The class docstrings cover each method. The comments cover the implementation.

## Example

```python
import nupyml.linear_model as lm

print(lm.__doc__.splitlines()[0])
# Linear models: predictions that are weighted sums of the features.
```

## A path through the library

| Step | Package | What it teaches |
| ---: | :--- | :--- |
| 1 | `linear_model` | The foundation. What a loss is, what a penalty does, and why L1 selects while L2 only shrinks |
| 2 | `metrics` | How anything is judged, and why accuracy is usually not the answer |
| 3 | `model_selection` | How not to fool yourself. This is the most important module |
| 4 | `tree`, `ensemble` | Greedy splitting, then the split between bagging and boosting: cutting variance against cutting bias |
| 5 | `cluster`, `mixture` | Learning without labels, and EM |
| 6 | `svm` | Margins, the kernel trick, and a worked constrained optimiser |
| 7 | `autograd`, `nn` | Backpropagation from first principles, then the layers built on it, up to VAE, GAN, diffusion and flows, and what each trades away |
| 8 | `evolutionary` | Optimisation with no gradient, which shows how much the rest of the library relies on one |
| 9 | `nonparametric` | Flexible regression that stays readable: LOESS, GAM, MARS and RuleFit |
| 10 | `timeseries`, `sequence` | Order as the signal: state-space filters, ARIMA, exponential smoothing and the dynamic programs behind sequence labelling and distance |
| 11 | `rl`, `inference`, `survival`, `causal` | Learning from consequences, sampling and honest uncertainty, time to event with censoring, and the effect of doing instead of seeing |
| 12 | `search`, `streaming`, `patterns`, `recommend` | Scale: approximate nearest neighbours and sketches, online learners, association rules and matrix factorisation |
| 13 | `explain`, `imbalance`, `embed`, `metric_learning` | Interpreting a model after the fact, fixing class imbalance, learning word and subword representations and learning the distance itself |
| 14 | `gnn` | Message passing on data that is a graph, where connectivity is the signal |
| 15 | `covariance`, `cross_decomposition`, `dummy` | Shrinkage covariance, latent structure between two blocks of variables, and the baselines that every model must beat |
| 16 | `stats` | Inference, not only prediction: standard errors, p-values, confidence intervals and the diagnostics that test them |
| 17 | `pgm` | Bayesian networks, Markov random fields and exact inference by factor elimination |
| 18 | `anomaly`, `drift` | Anomaly scoring (histogram, CDF, angle and cluster based) and detection of a change in a data stream |
| 19 | `topic` | Topic models (LDA, LSA), the BM25 ranking function and document embeddings (Doc2Vec) |
| 20 | `multilabel`, `active` | Predicting a set of labels per example, and choosing which few examples to label |
| 21 | `optimal_transport` | The earth-mover's distance and its Sinkhorn solver, barycentres, domain adaptation and the MMD and energy distances. `metric_learning` adds ITML, LFDA and RCA |
| 22 | `graph` | PageRank, HITS, centrality, community detection (Louvain, label propagation), node embeddings (DeepWalk, node2vec) and the Weisfeiler-Lehman kernel |
| 23 | `changepoint`, `copula` | Where a signal changes behaviour, and the shape of dependence apart from the marginals. `survival` adds RSF, AFT and concordance |
| 24 | `encoders`, `feature_selection` | Encoding categories without target leakage (WOE, James-Stein, leave-one-out), handling outliers, rare levels and cycles, and all-relevant, redundancy-aware and stable selection (Boruta, mRMR, ReliefF, stability selection) |
| 25 | `image` | HOG, LBP, GLCM and Gabor descriptors, the integral image, connected components, binary morphology and the Hough line transform |

## Extensions by package

Each row lists what a package adds to the packages above.

| Package | What it adds |
| :--- | :--- |
| `ensemble` | Balanced ensembles in `imbalance`. Greedy ensemble selection. `ExplainableBoostingClassifier` (a glass box of plottable shape functions), `RotationForestClassifier`, `CascadeForestClassifier` and `RegularizedGreedyForest`. `MondrianForest`, `KNORA`, `SuperLearner` and `BayesianModelAveraging`. `RandomSubspaceClassifier`, `NegativeCorrelationLearning`, `GrowNet` and `SnapshotEnsemble`. `ProbabilisticRandomForest`, `BayesianCommitteeMachine`, `RegressionViaClassification` and `FeatureWeightedLinearStacking`. `QuantileForest` gives calibrated intervals from a forest |
| `tree`, `neighbors`, `explain` | Oblivious trees and linear-leaf trees. `KDTree` for exact neighbour queries. `TreeSHAP` for exact attributions. In `explain`, the EBM glass box, ALE plots (the unbiased replacement for PDP under correlation), the H-statistic, global surrogate trees, anchor rules and counterfactual explanations |
| `inference` | Conformalised quantile regression, Venn-Abers probability intervals and adaptive conformal inference. Mean-field VI (ADVI), sequential Monte Carlo, ABC and the GPLVM. APS, RAPS, jackknife+, CV+, EnbPI and `DeepEnsemble`. `NUTS`, `SVGD`, expectation propagation and `SliceSampler`. `RelevanceVectorMachine`, `BayesianNeuralNetwork`. `EnsembleKalmanFilter`, `MarkovSwitchingModel`, `BayesianPMF` and `RaoBlackwellisedParticleFilter`. `NestedSampling`, `DeterminantalPointProcess`, `BayesianQuadrature` and `SparseVariationalGP` |
| `model_selection`, `gaussian_process` | `BOHBSearchCV`, `HyperbandSearchCV` and `TPESearchCV`. Sparse and multi-output Gaussian processes. A spectral-mixture kernel, `StudentTProcess` and `DeepKernelGP` |
| `nn` losses | Class-balanced and balanced-softmax losses, `PolyLoss`, `FocalTverskyLoss`, `GHMLoss`, `WingLoss`, `PoissonNLLLoss` and `SupConLoss`. Losses for noisy labels (symmetric and generalised cross-entropy), `AsymmetricLoss`, `CharbonnierLoss`, `MSLELoss`, `SMAPELoss`, `ListMLELoss` and `VICRegLoss`. `CircleLoss`, `MultiSimilarityLoss`, `AngularLoss`, the IoU family, `SSIMLoss` and `TukeyBiweightLoss`. `soft_dtw`, `EvidentialLoss`, `SeesawLoss`, `RankNetLoss` and `BoundaryLoss`. `BarronLoss`, `lovasz_hinge`, `crps_ensemble`, `ListNetLoss` and `ProxyAnchorLoss`. The energy score, `DINOLoss`, `distribution_focal_loss`, `region_mutual_information` and the EIoU and SIoU losses. `SoftTripleLoss`, `ActiveContourLoss`, `ApproxNDCGLoss`, `LogitAdjustmentLoss` and `MMCELoss`. `LDAMLoss`, `WARPLoss` with `WSABIEClassifier`, `GE2ELoss` and `PermutationInvariantLoss`. `MatryoshkaLoss` |
| `nn` optimizers | `Adadelta`, `AMSGrad`, `LAMB`, `SAM`, `SWA`, `EMA`, one-cycle, cyclical, polynomial and exponential schedules. `AdaBelief`, `Adamax`, `Yogi`, `AdaBound`, `Adafactor`, `pcgrad` and `NaturalGradient`. `Shampoo`, `LARS`, `LARC`, `NovoGrad` and `Adan` |
| `nn` architectures | Residual blocks, a transformer decoder, `CausalLanguageModel`, `MixtureDensityNetwork` and `SiameseNetwork`. `MatryoshkaEncoder`. `BarlowTwins`, `BYOL` and `SimSiam` next to `SimCLR` and `MaskedAutoEncoder`. `DeepSets`, `SetTransformer`, `GIN`, `LinearAttention`, `NeuralODE`, `StateSpaceModel` and `KAN`. `HighwayNetwork`, `SqueezeExcitation`, `TemporalConvNet`, `GATv2` and `HyperNetwork`. `WaveNet`, `CapsuleLayer`, `SpatialTransformer`, `EchoStateNetwork` and `PointerNetwork`. `DeepBeliefNetwork`. `VisionTransformer`, `NeuralTuringMachine`, `Glow`, `ddim_sample` and `RelativePositionAttention`. `Bidirectional`, `DifferentiableNeuralComputer`, `NeuralSplineFlow`, `ModernHopfieldNetwork` and `GraphTransformer`. `ConditionalNeuralProcess`, `PointNet`, `EnergyBasedModel` and `VGAE`. `LeNet5`. `MAF`. `PReLU`, `Maxout`, `GumbelSoftmax`, `FiLM`, `ReZero`, `ScaleNorm`, `WeightNorm` and `SpectralNorm`. `CTCBeamSearch`. Compression: `magnitude_prune`, `quantize_weights`, `low_rank_approximation` and `KnowledgeDistillation` |
| `calibration` | `TemperatureScaling`, `HistogramBinning`, `BetaCalibration` and `expected_calibration_error`. `DirichletCalibration` for several classes, `BBQCalibration` and `conformal_risk_control`. Risk control with `rcps_threshold` and `learn_then_test` |
| `optimize` | `linprog_simplex`, `quadratic_program`, `fista`, `admm_lasso`, `conjugate_gradient`, `nelder_mead`, `simulated_annealing`, `particle_swarm`, `lbfgs`, `levenberg_marquardt`, `frank_wolfe`, `powell`, `cross_entropy_method`, `trust_region_newton_cg`, `interior_point_qp`, `spsa`, `owlqn`, `basin_hopping`, `slsqp`, `augmented_lagrangian`, `svrg`, `saga`, `mirror_descent`, `proximal_newton`, `nonlinear_conjugate_gradient`, `subgradient_method`, `pattern_search`, `douglas_rachford` and `chambolle_pock` |
| `embed` | `CategoricalVectorizer`, `LabelGuidedEmbeddings` and `EntityEmbeddingEncoder`. `ppmi_svd`, `Item2Vec`, `FastText`, `PoincareEmbedding` and `StarSpace`. `LSHIndex`, `feature_hashing`, `struc2vec` and `metapath2vec`. `GraphWave`, `NetMF`, `HashEmbedding` and `HNSW`. `GraRep`, `HOPE`, `PersonalizedPageRankEmbedding` and `IVFPQIndex`. `LorentzEmbedding`, `SDNE`, `Sent2Vec` and `SphericalTextEmbedding`. Knowledge graphs: `TransE`, `DistMult`, `ComplEx`, `RotatE` and `RESCAL` |
| `causal` | `InstrumentalVariables`, `DoubleML`, `TLearner`, `XLearner`, `difference_in_differences`, `SyntheticControl` and `notears_linear`. `CausalForest`, `RegressionDiscontinuity` and `RLearner` |
| `rl` | `DQN` and `PPO`. `DDPG`, `TD3`, `SAC`, `generalized_advantage_estimation` and `MCTS`. `LinearThompsonSampling`, `CombinatorialBandit`, `SleepingBandit` and `DynaQ` |
| `semi_supervised`, `neighbors`, `nonparametric` | `CoTraining`, `TriTraining` and `PUClassifier`. `KNNDensity`, `LVQClassifier` and `GLVQClassifier`. `ConditionalKDE` |
| `recommend`, `ranking` | `SlopeOne`, `CoClusteringCF`, `UserBasedCF`, `ItemBasedCF`, `SVDpp`, `SLIM`, `NeuralCF`, `DeepFM` and `GRU4Rec`. `LambdaMART` and `RankNet` with the metrics NDCG, MAP, MRR and hit rate. Ratings from comparisons: `bradley_terry`, `plackett_luce`, `elo_update`, `glicko_update`, `trueskill_update` and the `rasch` model |
| `metrics` | `det_curve`, `equal_error_rate`, `chunk_f1`, `si_sdr`, `fleiss_kappa`, `krippendorff_alpha`, `pk` and `window_diff` |
| `stats` | Rank, variance, table and normality tests, p-value adjustments and model comparisons. See [Statistics](08-statistics.md) |
| `feature_extraction`, `streaming` | `DeepFeatureSynthesis`. `OnlineCovariance` (Welford) and `OnlineQuantile` (P squared) |
| `evolutionary` | `IslandModelGA`, `NoveltySearch` and `MAPElites`. `NEAT`, `MOEAD`, `GrammaticalEvolution` and `AntColonyOptimization`. `UMDA`, `CompactGA`, `SPEA2`, `CartesianGP` and `GreyWolfOptimizer`. `GeneExpressionProgramming`, `HarmonySearch`, `MemeticAlgorithm`, `lexicase_selection` and `SHADE`. `WhaleOptimization`, `CooperativeCoevolution`, `SurrogateAssistedEA` and `AgeFitnessParetoOptimization` |
| `image` | Harris corners, `canny`, `match_template`, `lucas_kanade`, `chamfer_distance_transform`, `non_max_suppression` and `slic`. Pyramids, `watershed`, `active_contour`, `orb_descriptors`, `BagOfVisualWords` and `seam_carving`. `sift`, `horn_schunck`, `felzenszwalb`, `estimate_homography`, `ViolaJones` and `HOGDetector`. `fast_corners`, `blob_detection`, `hough_circles`, `fundamental_matrix` and `MeanShiftSegmentation`. `bilateral_filter`, `non_local_means`, `total_variation_denoise`, `anisotropic_diffusion`, `graph_cut_segmentation`, `hu_moments`, `border_following`, `MOSSETracker`, `LBPFaceRecognizer` and `SortTracker`. Thresholds, grey-scale morphology, colour, hashes, background models, contrast and quality scores: see [Image processing](tutorials/image.md#pixels-frames-and-scores) |
| `timeseries` | `Croston`, `Theta`, `SSA`, `sax`, `dtw_barycenter_averaging` and `fourier_features`. `GARCH`, `VAR`, `AutoETS`, `ProphetForecaster` and `MSTL`. `SARIMA`, `TBATS`, `reconcile_forecasts` and `NBeats`. `VECM`, `DynamicFactorModel`, `CrostonSBA`, `CrostonTSB`, `KalmanEM` and `DeepAR`. `BayesianStructuralTimeSeries`. `KShape`, `convergent_cross_mapping`, `SPOT`, `BayesianVAR` and `block_bootstrap` |
| `tsclass` | `Rocket`, `MiniRocket`, `ShapeletTransform`, `BOSS`, `KNeighborsTimeSeriesClassifier`, `TSFeatureExtractor` and `matrix_profile` for motifs and discords |
| `text` | `KneserNeyLM`, `ModifiedKneserNeyLM`, `TextRank`, `LexRank`, `rake_keywords`. `UnigramTokenizer`, `beam_search`, `word_movers_distance`, `bleu` and `rouge_n`. `text_tiling`, `pmi_collocations`, `SpellCorrector`, `chrf`, `meteor` and `translation_edit_rate`. `PLSA`, `AhoCorasick`, `soundex`, `metaphone`, `yake_keywords`, `LanguageDetector` and `good_turing_smoothing`. Stemmers (`snowball_stem`, `porter_stem`, `rslp_stem`), sound keys, `ipa_segments` and `nearest_names`. `log_odds_dirichlet`, `log_likelihood_ratio`, `c_value` and `suffix_array`. `simplified_lesk`, `luhn_summary` and `c99`. `LangID`, `HeLI`, `GzipClassifier`, `number_to_words` and `words_to_number`. `LevenshteinAutomaton` and `LevenshteinDictionary`. `YarowskyDecisionList`. `FastTextClassifier` |
| `topic` | `BM25Plus`, `BM25F`, `QueryLikelihood` with `rm3`, `reciprocal_rank_fusion`, `maximal_marginal_relevance` and `rocchio` |
| `search` | Stream sketches: `MisraGries`, `SpaceSaving`, `CountSketch`, `AMSSketch`, `GKQuantiles`, `KLLSketch`, `WeightedReservoirSampler`, `CuckooFilter`, `MorrisCounter` and `FrequentDirections` |
| `changepoint` | `shewhart_chart`, `ewma_chart`, `wild_binary_segmentation`, `e_divisive` and `bic_speaker_change` |
| `gnn` | `SGC`, `APPNP`, `ChebConv` and `RGCNLayer` |
| `discriminant`, `naive_bayes`, `imbalance` | `RegularizedDiscriminantAnalysis`. `TreeAugmentedNB` and `AODE`. `EditedNearestNeighbours` and `CondensedNearestNeighbour` |
| `decomposition`, `manifold`, `cluster` | `ProbabilisticPCA`. `DiffusionMap` and `PHATE`. `DPMeans`, `PossibilisticCMeans`, `SparseSubspaceClustering`, `SpectralCoclustering`, `DensityPeakClustering` and `ConsensusClustering` |
| `hmm`, `pgm` | `HiddenSemiMarkovModel`. `loopy_belief_propagation` and `GaussianBayesianNetwork` |
| `anomaly`, `meta` | `ExtendedIsolationForest`, `IsolationKernel`, `DeepSVDD` and `energy_score`. `PrototypicalNetwork`, `MatchingNetwork`, `Reptile`, `MAML` and `extract_meta_features`. Also `LODA`, `FeatureBaggingDetector`, `HalfSpaceTrees`, `MahalanobisDetector`, `PCAReconstructionDetector` and the score thresholds. Rejectors: `ChowRejector`, `MaxSoftmaxRejector`, `MahalanobisRejector`, `DeepKNNRejector`, `TrustScoreRejector` and `SelectiveRejector` |
| `graph`, `optimal_transport`, `survival`, `signal`, `tensor`, `matrix` | Link prediction, `degree_assortativity`, `girvan_newman`, `max_flow`, `min_cut`, `shortest_path_kernel`, `random_walk_kernel` and `LINE`. `sinkhorn_unbalanced`, `sliced_wasserstein`, `gromov_wasserstein` and `ot_mapping`. `AalenAdditiveHazards`, `AalenJohansen`, `WeibullAFT`, `integrated_brier_score` and `time_dependent_auc`. `dwt`, `wavelet_denoise`, `stft`, `istft`, `mel_spectrogram`, `mfcc`, `emd`, `find_peaks`, `envelope`, `zero_crossing_rate` and `permutation_entropy`. `delta`, `shifted_delta_cepstra`, `cmvn`, `PCEN`, `levinson_durbin`, `lpc`, `lpc_to_cepstrum`, `real_cepstrum`, `lpc_to_lsf`, `lsf_to_lpc`, `preemphasis`, `rasta_filter`, `plp`, `detect_endpoints`, `StatisticalVAD` and `yin`. `cp_decomposition`, `tucker_decomposition`, `tensor_train` and `non_negative_cp`. `RobustPCA` and `SoftImpute` |
| `ordinal`, `linear_model`, `patterns` | `OrdinalLogistic` and `OrdinalRidge`. `MultiTaskElasticNet`, `NBSVMClassifier`, the passive-aggressive models, `AROWClassifier`, `SCWClassifier` and `WinnowClassifier`. `prefixspan`, `gsp`, `high_utility_itemsets` and `frequent_subgraphs` |

## Where the interesting implementation is

| File | What it teaches |
| :--- | :--- |
| `text/levenshtein_automaton.py` | Why a set of few positions is enough to tell whether a word is within k edits of another, and how that prunes a trie |
| `autograd/tensor.py` | Reverse-mode autodiff in about 750 lines: why reverse mode, why a tape and why topological order |
| `autograd/functional.py` | Convolution as a matrix product (im2col), and the numerically stable softmax and log-softmax |
| `svm/__init__.py` | SMO with second-order working-set selection: the violating pair, the working set of two variables and the incremental gradient that keeps each step O(n) |
| `ensemble/_hist_gb.py` | Histogram gradient boosting: why `np.bincount` beats `np.add.at`, and the subtraction trick (`parent - child == sibling`) that halves the work at each tree level |
| `decomposition/__init__.py` | PCA by three routes to the same eigenvectors (`full`, `covariance_eigh`, `randomized`), their costs, and the precision that `covariance_eigh` loses by squaring the condition number |
| `cluster/__init__.py` | k-means: why the M-step is a scatter-add instead of a per-cluster mask, and what D^2 seeding gives |
| `nn/vqvae.py` | The straight-through estimator: a deliberate wrong derivative, and why it is the honest choice |
| `evolutionary/strategies.py` | CMA-ES: a derivative-free quasi-Newton method that learns the shape of the landscape into a covariance matrix |
| `pgm/inference.py` | Variable elimination: pushing sums inside products so that exact inference stays tractable |
| `inference/conformal.py` | Why exchangeability alone gives a finite-sample coverage guarantee, and where the fixed width of split conformal falls short |
| `inference/nuts.py` | The recursive tree doubling of the No-U-Turn Sampler |
| `inference/svgd.py` | SVGD, which moves particles to the posterior by a deterministic kernel flow |
| `nn/soft_dtw.py` | Soft-DTW: replacing the hard `min` of DTW with a `-gamma * logsumexp` soft minimum so that alignment becomes differentiable |
| `evolutionary/neat.py` | NEAT: why growing a network needs a forward pass in topological order, because a new hidden node can outrank the output that it feeds |
| `utils/estimator_checks.py` | The estimator contract as a specification. See [Estimators](02-estimators.md) |

## An audio front end

A recording goes through `nupyml.signal` in blocks. `Resampler` brings it to 16 kHz, `KalmanEchoCanceller` or `MultidelayEchoCanceller` removes what the loudspeaker plays, `SOSFilter` with a `butterworth` design limits the band, and `OMLSAEnhancer` lowers the noise in the frames of `stft`, which `istft` takes back to samples. Each object keeps its state between calls, and `nupyml.save` writes it. `nupyml.text.nearest_names` then matches the sounds of a heard name against a list.

```python
import numpy as np
from nupyml.signal import Resampler
from nupyml.text import nearest_names

stream = Resampler(up=1, down=3)        # 48 kHz to 16 kHz
audio = np.zeros(4800)
blocks = [stream.process(audio[i:i + 480]) for i in range(0, 4800, 480)]
print(len(np.concatenate(blocks + [stream.flush()])))
print(nearest_names("ˈbiːtə", {"Peter": "ˈpiːtə", "Bob": "bɒb"})[0][0])
# 1600
# Peter
```

`StatisticalVAD` learns the noise slowly, and only from frames that look like noise. After a sudden rise of the noise it can report speech for a long time. `MCRANoiseTracker` returns the noise power of each frame and bin for the same power spectrogram, and the detector takes it as `noise_power`. Do not use `UnbiasedMMSENoiseTracker` for this, because it reads about 1 dB low in steady noise. The tracker adds its own error, so the threshold must be higher than the default: 1.0 in the example. On 20 white noise signals with a step of 10 dB and 15 dB, the detector then reported false speech for a median of 1.5 s and 2.1 s, and at most 3.2 s and 4.0 s. The first 2 s of the tracker (two windows) are less reliable: there the detector took 20 % of steady noise for speech, and about 80 % at the default threshold of 0.2. After that it took almost none.

```python
import numpy as np
from nupyml.signal import MCRANoiseTracker, StatisticalVAD, spectrogram

x = 0.01 * np.random.default_rng(0).standard_normal(16000 * 14)
x[16000 * 4:] *= 10 ** (15 / 20)                  # the noise rises 15 dB at 4 s
power = spectrogram(x, frame_length=256, hop=128)   # frames 8 ms apart
vad = StatisticalVAD(threshold=1.0).fit(power[:40])
noise = MCRANoiseTracker().process(power)
for said in (vad.predict(power), vad.predict(power, noise_power=noise)):
    print(round(float(said.sum()) * 128 / 16000), "s reported as speech")
# 10 s reported as speech
# 2 s reported as speech
```

## Speed

Pure numpy and scipy means CPU only and no Cython. nupyml starts no threads and no processes. The BLAS library of numpy can use more than one thread for matrix products. scikit-learn runs compiled code, and nupyml does not aim at its speed. The algorithms are complete implementations, and the code explains each optimisation where it lives. The [benchmarks page](05-benchmarks.md) shows the task suite.

---
[← Benchmarks](05-benchmarks.md) · [Home](index.md) · [Contributing →](07-contributing.md)
