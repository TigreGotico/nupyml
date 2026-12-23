# nupyml.inference
<!-- agent-hint
covers: public classes and functions of nupyml.inference, with signatures
source: nupyml/inference/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

34 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ABC` | class | `(prior_sampler, simulator, epsilon, n_accept=200, max_trials=100000, random_state=None)` | Approximate Bayesian Computation -- inference with NO likelihood function. |
| `APS` | class | `(estimator, alpha=0.1, calibration_fraction=0.3, random_state=None, randomized=True, allow_empty=False)` | Adaptive Prediction Sets for classification (Romano et al., 2020). |
| `AdaptiveConformalInference` | class | `(alpha_target=0.1, gamma=0.05)` | Online conformal that KEEPS coverage when the distribution drifts. |
| `BayesianNeuralNetwork` | class | `(hidden=(32, 32), dropout=0.1, epochs=400, lr=0.01, n_samples=50, weight_decay=0.0001, random_state=None)` | A dropout net read as an approximate BAYESIAN model (Gal & Ghahramani, 2016). |
| `BayesianOptimization` | class | `(func, bounds, acquisition='ei', n_init=5, n_iter=25, length_scale=1.0, kappa=2.0, xi=0.01, maximize=False, n_candidates=1000, random_state=None)` | Minimise an expensive black box in few evaluations. |
| `BayesianPMF` | class | `(n_factors=5, n_samples=50, burn_in=20, alpha=2.0, random_state=None)` | Matrix factorisation with a POSTERIOR on the factors (Salakhutdinov, 2008). |
| `BayesianQuadrature` | class | `(length_scale=0.3, noise=1e-08)` | Integration as GP regression, WITH error bars (O'Hagan, 1991). |
| `ConformalClassifier` | class | `(estimator, calibration_fraction=0.3, random_state=None)` | Conformal prediction SETS for classification. |
| `ConformalRegressor` | class | `(estimator, calibration_fraction=0.3, random_state=None)` | Split-conformal prediction intervals around any regressor. |
| `ConformalizedQuantileRegression` | class | `(alpha=0.1, calibration_fraction=0.3, solver_alpha=0.0, random_state=None)` | Split conformal on QUANTILE regressors -- adaptive width WITH the guarantee. |
| `DeepEnsemble` | class | `(estimator, n_models=5, random_state=None)` | Predictive uncertainty from an ENSEMBLE's disagreement (Lakshminarayanan, 2017). |
| `DeterminantalPointProcess` | class | `(L, random_state=None)` | Sample DIVERSE subsets by repulsion (Kulesza & Taskar, 2012). |
| `EnbPI` | class | `(estimator, alpha=0.1, n_estimators=20, random_state=None)` | Ensemble batch prediction intervals for TIME SERIES (Xu & Xie, 2021). |
| `EnsembleKalmanFilter` | class | `(transition, observation, process_cov, obs_cov, n_ensemble=50, random_state=None)` | Track a state with a small ENSEMBLE, not a big covariance (Evensen, 1994). |
| `ExpectationPropagationClassifier` | class | `(prior_var=10.0, max_iter=50, tol=0.0001)` | Approximate the posterior by matching MOMENTS, one factor at a time |
| `GPLVM` | class | `(n_components=2, length_scale=1.0, lr=0.01, n_iter=200, random_state=None)` | Gaussian Process Latent Variable Model -- nonlinear probabilistic PCA. |
| `GaussianProcessRegressor` | class | `(length_scale=1.0, signal_variance=1.0, noise=1e-06)` | A GP with an RBF kernel: predictions WITH calibrated uncertainty. |
| `GibbsSampler` | class | `(conditional_samplers, random_state=None)` | Update one coordinate at a time from its exact conditional distribution. |
| `HamiltonianMC` | class | `(log_prob, grad_log_prob, step_size=0.1, n_leapfrog=20, random_state=None)` | Use the gradient to propose distant, high-acceptance moves. |
| `JackknifePlus` | class | `(estimator, alpha=0.1, cv=5, random_state=None)` | Jackknife+ and CV+ regression intervals with a coverage proof |
| `MarkovSwitchingModel` | class | `(n_regimes=2, max_iter=100, tol=0.0001, random_state=None)` | A series that JUMPS between regimes (Hamilton, 1989). |
| `MeanFieldVI` | class | `(log_prob, dim, n_samples=20, lr=0.05, n_iter=500, random_state=None)` | Variational inference (ADVI) -- turn posterior SAMPLING into OPTIMISATION. |
| `MetropolisHastings` | class | `(log_prob, step_size=0.5, random_state=None)` | Random-walk Metropolis: propose, then accept on the density ratio. |
| `MondrianConformalRegressor` | class | `(estimator, group_fn, calibration_fraction=0.3, random_state=None)` | Conformal intervals calibrated separately per group -- adaptive width. |
| `NUTS` | class | `(log_prob, grad_log_prob, step_size=0.1, max_tree_depth=10, random_state=None)` | HMC that picks its own trajectory length (Hoffman & Gelman, 2014). |
| `NestedSampling` | class | `(log_likelihood, bounds, n_live=100, max_iter=2000, random_state=None)` | Compute the Bayesian EVIDENCE by shrinking the prior (Skilling, 2004). |
| `RAPS` | class | `(estimator, alpha=0.1, k_reg=1, lam=0.1, calibration_fraction=0.3, random_state=None, randomized=True, allow_empty=False)` | Regularized APS -- penalise LARGE sets to keep them small (Angelopoulos, 2021). |
| `RaoBlackwellisedParticleFilter` | class | `(A, modes, process_cov, obs_cov, n_particles=100, mode_trans=None, random_state=None)` | Marginalise out the LINEAR part, sample only the rest (Doucet, 2000). |
| `RelevanceVectorMachine` | class | `(gamma=1.0, max_iter=500, tol=1e-05, threshold=100000.0)` | A sparse Bayesian kernel regressor with a predictive distribution |
| `SVGD` | class | `(grad_log_prob, n_particles=50, step_size=0.1, n_iter=500, bandwidth=None, random_state=None)` | Move a set of PARTICLES to the posterior by a deterministic flow |
| `SequentialMonteCarlo` | class | `(log_prior, log_likelihood, dim, n_particles=500, n_steps=20, random_state=None, prior_sampler=None)` | SMC sampler -- anneal from the prior distribution to the posterior with a PARTICLE cloud. |
| `SliceSampler` | class | `(log_prob, width=1.0, max_stepout=50, random_state=None)` | MCMC with no step-size to tune -- it finds its own (Neal, 2003). |
| `SparseVariationalGP` | class | `(n_inducing=10, length_scale=1.0, signal_var=1.0, noise=0.1, random_state=None)` | Gaussian-process regression that SCALES via inducing points (Titsias, 2009). |
| `VennAbersCalibrator` | class | `(estimator, calibration_fraction=0.3, random_state=None)` | Calibrated probabilities WITH a validity guarantee -- as an interval [p0,p1]. |

---
[← nupyml.impute](impute.md) · [Home](../index.md) · [nupyml.isotonic →](isotonic.md)
