# Probabilistic & Graphical Models

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.pgm` — tested in `test/test_pgm.py`

- `Factor` — A non-negative function over a set of discrete variables.
- `BayesianNetwork` — A directed graphical model over discrete variables.
- `DiscreteCPD` — A conditional probability table ``P(variable | parents)``.
- `MarkovRandomField` — An undirected graphical model: a product of clique POTENTIALS.
- `MarkovChain` — A first-order Markov chain over discrete states.
- `variable_elimination` — Marginal ``P(query | evidence)`` by summing out the other variables.
- `belief_propagation` — Sum-product message passing -- marginals on a tree, in one sweep each way.
- `chow_liu` — The optimal tree-structured model, in closed form.
- `hill_climb_structure` — Greedy DAG search by a penalised-likelihood score (BIC).
- `loopy_belief_propagation` — Approximate marginals by passing messages until they stop changing.
- `GaussianBayesianNetwork` — A Bayes net of linear-Gaussian variables -- inference in closed form.

## `nupyml.hmm` — tested in `test/test_dbn.py`

- `GaussianHMM` — HMM with diagonal-covariance Gaussian emissions. X: (T, D).
- `MultinomialHMM` — HMM with categorical emissions. X: (T,) integer symbols.
- `HiddenSemiMarkovModel` — HMM with per-state explicit-duration distributions and Gaussian emissions.
- `score` — see `hmm.score` docstring for parameters and behaviour.
- `predict` — Viterbi decoding of the most likely state sequence.
- `predict_proba` — see `hmm.predict_proba` docstring for parameters and behaviour.
- `fit` — see `hmm.fit` docstring for parameters and behaviour.
- `sample` — see `hmm.sample` docstring for parameters and behaviour.

## `nupyml.inference` — tested in `test/test_inference2.py`

- `NUTS` — HMC that picks its own trajectory length (Hoffman & Gelman, 2014).
- `SVGD` — Move a set of PARTICLES to the posterior by a deterministic flow
- `ExpectationPropagationClassifier` — Approximate the posterior by matching MOMENTS, one factor at a time
- `SliceSampler` — MCMC with no step-size to tune -- it finds its own (Neal, 2003).
- `RelevanceVectorMachine` — A sparse Bayesian kernel regressor with a predictive distribution
- `BayesianNeuralNetwork` — A dropout net read as an approximate BAYESIAN model (Gal & Ghahramani, 2016).
- `EnsembleKalmanFilter` — Track a state with a small ENSEMBLE, not a big covariance (Evensen, 1994).
- `MarkovSwitchingModel` — A series that JUMPS between regimes (Hamilton, 1989).
- `BayesianPMF` — Matrix factorisation with a POSTERIOR on the factors (Salakhutdinov, 2008).
- `RaoBlackwellisedParticleFilter` — Marginalise out the LINEAR part, sample only the rest (Doucet, 2000).
- `NestedSampling` — Compute the Bayesian EVIDENCE by shrinking the prior (Skilling, 2004).
- `DeterminantalPointProcess` — Sample DIVERSE subsets by repulsion (Kulesza & Taskar, 2012).
- `BayesianQuadrature` — Integration as GP regression, WITH error bars (O'Hagan, 1991).
- `SparseVariationalGP` — Gaussian-process regression that SCALES via inducing points (Titsias, 2009).
- `MetropolisHastings` — Random-walk Metropolis: propose, then accept on the density ratio.
- `GibbsSampler` — Update one coordinate at a time from its exact conditional distribution.
- `HamiltonianMC` — Use the gradient to propose distant, high-acceptance moves.
- `ConformalRegressor` — Split-conformal prediction intervals around any regressor.
- `ConformalClassifier` — Conformal prediction SETS for classification.
- `MondrianConformalRegressor` — Conformal intervals calibrated separately per group -- adaptive width.
- `ConformalizedQuantileRegression` — Split conformal on QUANTILE regressors -- adaptive width WITH the guarantee.
- `VennAbersCalibrator` — Calibrated probabilities WITH a validity guarantee -- as an interval [p0,p1].
- `AdaptiveConformalInference` — Online conformal that KEEPS coverage when the distribution drifts.
- `BayesianOptimization` — Minimise an expensive black box in few evaluations.
- `GaussianProcessRegressor` — A GP with an RBF kernel: predictions WITH calibrated uncertainty.
- `MeanFieldVI` — Variational inference (ADVI) -- turn posterior SAMPLING into OPTIMISATION.
- `SequentialMonteCarlo` — SMC sampler -- anneal from the prior to the posterior with a PARTICLE cloud.
- `ABC` — Approximate Bayesian Computation -- inference with NO likelihood function.
- `GPLVM` — Gaussian Process Latent Variable Model -- nonlinear probabilistic PCA.
- `APS` — Adaptive Prediction Sets for classification (Romano et al., 2020).
- `RAPS` — Regularized APS -- penalise LARGE sets to keep them small (Angelopoulos, 2021).
- `JackknifePlus` — Cross-conformal (CV+) regression intervals with a coverage proof
- `EnbPI` — Ensemble batch prediction intervals for TIME SERIES (Xu & Xie, 2021).
- `DeepEnsemble` — Predictive uncertainty from an ENSEMBLE's disagreement (Lakshminarayanan, 2017).

## `nupyml.copula` — tested in `test/test_survival_changepoint_copula.py`

- `GaussianCopula` — Dependence from a correlation matrix -- but NO tail dependence.
- `StudentTCopula` — Like Gaussian, but with SYMMETRIC tail dependence via heavy t-tails.
- `ClaytonCopula` — LOWER-tail dependence: variables crash together, boom independently.
- `GumbelCopula` — UPPER-tail dependence: variables spike together, crash independently.
- `FrankCopula` — SYMMETRIC dependence with NO tail dependence.

## `nupyml.mixture` — tested in `test/test_generative.py`

- `GaussianMixture` — see `mixture.GaussianMixture` docstring for parameters and behaviour.
- `BayesianGaussianMixture` — Full-covariance VB-GMM. Unneeded components have their weight driven
- `fit` — see `mixture.fit` docstring for parameters and behaviour.
- `predict_proba` — see `mixture.predict_proba` docstring for parameters and behaviour.
- `predict` — see `mixture.predict` docstring for parameters and behaviour.
- `score_samples` — see `mixture.score_samples` docstring for parameters and behaviour.
- `score` — see `mixture.score` docstring for parameters and behaviour.
- `sample` — see `mixture.sample` docstring for parameters and behaviour.
- `bic` — Bayesian Information Criterion. LOWER is better.
- `aic` — see `mixture.aic` docstring for parameters and behaviour.

## `nupyml.gaussian_process` — tested in `test/test_gp2.py`

- `ConstantTimes` — Backwards-compatible helper: scale**2 * kernel.
- `GaussianProcessRegressor` — see `gaussian_process.GaussianProcessRegressor` docstring for parameters and behaviour.
- `GaussianProcessClassifier` — Binary GP classification via Laplace approximation (RBF kernel).
- `Kernel` — Base class: kernels compose with + and *, and scale with a float.
- `ConstantKernel` — see `gaussian_process.ConstantKernel` docstring for parameters and behaviour.
- `WhiteKernel` — Independent noise: only contributes on the diagonal of K(X, X).
- `RBF` — Squared exponential. A vector length_scale gives per-dimension ARD.
- `Matern` — see `gaussian_process.Matern` docstring for parameters and behaviour.
- `RationalQuadratic` — Scale mixture of RBFs; alpha -> inf recovers the RBF.
- `ExpSineSquared` — Periodic kernel.
- `DotProduct` — Linear (non-stationary) kernel.
- `Sum` — see `gaussian_process.Sum` docstring for parameters and behaviour.
- `Product` — see `gaussian_process.Product` docstring for parameters and behaviour.
- `SparseGaussianProcessRegressor` — Sparse GP via INDUCING POINTS (Subset-of-Regressors approximation).
- `MultiOutputGaussianProcessRegressor` — A GP for VECTOR targets: one GP per output, sharing the kernel.
- `SpectralMixtureKernel` — A kernel learned in the FREQUENCY domain (Wilson & Adams, 2013).
- `StudentTProcess` — A heavy-tailed alternative to the Gaussian process (Shah et al., 2014).
- `DeepKernelGP` — A GP on features learned by a NEURAL NET (deep kernel learning, Wilson 2016).
- `fit` — see `gaussian_process.fit` docstring for parameters and behaviour.
- `predict` — see `gaussian_process.predict` docstring for parameters and behaviour.
- `predict_proba` — see `gaussian_process.predict_proba` docstring for parameters and behaviour.

_Total public names on this page: 89._
