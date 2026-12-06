# Classic Supervised Learning

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.linear_model` — tested in `test/test_linear_model.py`

- `LinearRegression` — Ordinary least squares: minimise ``||y - Xw||^2``.
- `Ridge` — Least squares with an L2 penalty: ``||y - Xw||^2 + alpha*||w||^2``.
- `Lasso` — L1-penalised least squares: ``||y - Xw||^2 + alpha*||w||_1``.
- `ElasticNet` — Both penalties at once: ``alpha * (l1_ratio*||w||_1 + (1-l1_ratio)/2*||w||^2)``.
- `LogisticRegression` — Linear classification by maximum likelihood. A classifier, despite the name.
- `Perceptron` — see `linear_model.Perceptron` docstring for parameters and behaviour.
- `SGDClassifier` — Linear classification by mini-batch stochastic gradient descent.
- `SGDRegressor` — see `linear_model.SGDRegressor` docstring for parameters and behaviour.
- `HuberRegressor` — Huber loss with a jointly-fitted scale: quadratic near zero, linear in
- `QuantileRegressor` — Pinball-loss regression, solved as a linear program.
- `TheilSenRegressor` — Spatial median of least-squares fits over random subsets: breaks down
- `RANSACRegressor` — Random sample consensus: fit on minimal subsets, keep the model with
- `BayesianRidge` — Ridge with alpha/lambda learned by evidence maximization.
- `ARDRegression` — Automatic relevance determination: a per-feature prior precision, so
- `PoissonRegressor` — see `linear_model.PoissonRegressor` docstring for parameters and behaviour.
- `GammaRegressor` — see `linear_model.GammaRegressor` docstring for parameters and behaviour.
- `TweedieRegressor` — see `linear_model.TweedieRegressor` docstring for parameters and behaviour.
- `RidgeCV` — see `linear_model.RidgeCV` docstring for parameters and behaviour.
- `LassoCV` — see `linear_model.LassoCV` docstring for parameters and behaviour.
- `ElasticNetCV` — see `linear_model.ElasticNetCV` docstring for parameters and behaviour.
- `LogisticRegressionCV` — see `linear_model.LogisticRegressionCV` docstring for parameters and behaviour.
- `OrthogonalMatchingPursuit` — Greedy forward selection on the residual correlation.
- `Lars` — Least Angle Regression: the whole path, one variable at a time.
- `LassoLars` — LARS tracing the exact lasso path (features may leave the active set).
- `LinearSVR` — Linear support vector regression: the epsilon-insensitive tube.
- `RidgeClassifier` — Classification by regressing on +-1 targets, with an L2 penalty.
- `MultiTaskLasso` — Lasso across several targets that should share their support.
- `MultiTaskElasticNet` — MultiTaskLasso with an added ridge term -- shared support, softer selection.
- `fit` — see `linear_model.fit` docstring for parameters and behaviour.
- `predict` — see `linear_model.predict` docstring for parameters and behaviour.
- `decision_function` — see `linear_model.decision_function` docstring for parameters and behaviour.
- `predict_proba` — see `linear_model.predict_proba` docstring for parameters and behaviour.
- `partial_fit` — One SGD pass over the given chunk; keeps existing coefficients.
- `unpack` — see `linear_model.unpack` docstring for parameters and behaviour.
- `loss_grad` — see `linear_model.loss_grad` docstring for parameters and behaviour.

## `nupyml.tree` — tested in `test/test_trees_ensembles.py`

- `DecisionTreeClassifier` — A classification tree. Leaves store class counts; ``predict_proba``
- `DecisionTreeRegressor` — A regression tree. Leaves store the mean of their samples.
- `ObliviousDecisionTreeClassifier` — Oblivious decision tree for classification (majority-vote leaves).
- `ObliviousDecisionTreeRegressor` — Oblivious decision tree for regression (mean-value leaves).
- `LinearTreeRegressor` — A regression tree with LINEAR models in the leaves (piecewise-linear).
- `is_leaf` — see `tree.is_leaf` docstring for parameters and behaviour.
- `impurity` — see `tree.impurity` docstring for parameters and behaviour.
- `feature_importances_` — How much each feature reduced impurity, normalised to sum to 1.
- `cost_complexity_pruning_path` — The ccp_alpha values at which the tree structure changes.
- `get_depth` — see `tree.get_depth` docstring for parameters and behaviour.
- `get_n_leaves` — see `tree.get_n_leaves` docstring for parameters and behaviour.
- `fit` — see `tree.fit` docstring for parameters and behaviour.
- `predict_proba` — see `tree.predict_proba` docstring for parameters and behaviour.
- `predict` — see `tree.predict` docstring for parameters and behaviour.
- `walk` — see `tree.walk` docstring for parameters and behaviour.
- `subtree_stats` — (total weighted impurity of leaves, leaf count) below node.
- `total_impurity` — see `tree.total_impurity` docstring for parameters and behaviour.
- `depth` — see `tree.depth` docstring for parameters and behaviour.
- `leaves` — see `tree.leaves` docstring for parameters and behaviour.
- `side_score` — see `tree.side_score` docstring for parameters and behaviour.
- `visit` — see `tree.visit` docstring for parameters and behaviour.

## `nupyml.ensemble` — tested in `test/test_trees_ensembles.py`

- `BaggingClassifier` — see `ensemble.BaggingClassifier` docstring for parameters and behaviour.
- `BaggingRegressor` — see `ensemble.BaggingRegressor` docstring for parameters and behaviour.
- `RandomForestClassifier` — see `ensemble.RandomForestClassifier` docstring for parameters and behaviour.
- `RandomForestRegressor` — see `ensemble.RandomForestRegressor` docstring for parameters and behaviour.
- `ExtraTreesClassifier` — Extremely randomised trees: no bootstrap, more randomness per split.
- `ExtraTreesRegressor` — see `ensemble.ExtraTreesRegressor` docstring for parameters and behaviour.
- `AdaBoostClassifier` — Adaptive boosting: reweight the data toward what the ensemble gets wrong.
- `GradientBoostingRegressor` — Gradient descent in function space, one tree per step.
- `GradientBoostingClassifier` — Gradient boosting for classification: K trees per round, one per class.
- `VotingClassifier` — see `ensemble.VotingClassifier` docstring for parameters and behaviour.
- `StackingClassifier` — see `ensemble.StackingClassifier` docstring for parameters and behaviour.
- `StackingRegressor` — see `ensemble.StackingRegressor` docstring for parameters and behaviour.
- `VotingRegressor` — see `ensemble.VotingRegressor` docstring for parameters and behaviour.
- `QuantileForest` — Random forest that answers ``predict_quantile`` for any quantile.
- `EnsembleSelectionClassifier` — Greedy ensemble selection for classification (blends probabilities).
- `EnsembleSelectionRegressor` — Greedy ensemble selection for regression (blends predictions by MSE).
- `AdaBoostRegressor` — AdaBoost.R2: reweight toward the samples the ensemble predicts worst.
- `HistGradientBoostingClassifier` — see `ensemble.HistGradientBoostingClassifier` docstring for parameters and behaviour.
- `HistGradientBoostingRegressor` — see `ensemble.HistGradientBoostingRegressor` docstring for parameters and behaviour.
- `RandomTreesEmbedding` — Use a forest of totally random trees as a feature map.
- `GOSSRegressor` — Gradient boosting trained on a gradient-biased subsample each round.
- `OrderedBoostingRegressor` — Boosting where each tree's residuals come from a model that never saw the
- `DARTRegressor` — Dropouts meet Multiple Additive Regression Trees.
- `NGBoostRegressor` — Boosting that outputs a DISTRIBUTION, not a number.
- `goss_sample` — Gradient-based One-Side Sampling: keep the big gradients, sample the rest.
- `exclusive_feature_bundles` — Exclusive Feature Bundling: pack mutually-exclusive features into one.
- `bundle_features` — Encode bundled features into one column each, by offsetting their bins.
- `ordered_target_statistic` — Encode a category by the mean target of the rows BEFORE it in an order.
- `MixtureOfExpertsClassifier` — Classification by gated specialists.
- `MixtureOfExpertsRegressor` — Regression by gated specialists.
- `ExplainableBoostingClassifier` — A glass-box GA2M: boosted per-feature shape functions (Lou et al., 2013).
- `RotationForestClassifier` — Decorrelate trees by ROTATING each one's feature space (Rodriguez, 2006).
- `CascadeForestClassifier` — Deep Forest: stack forest LAYERS like a neural net (Zhou & Feng, 2017).
- `RegularizedGreedyForest` — Grow ONE forest structure under an explicit penalty (Johnson & Zhang, 2014).
- `MondrianForest` — A random forest that grows ONLINE from a Mondrian process (Lakshminarayanan, 2014).
- `KNORA` — Pick the competent classifiers for EACH query (Ko et al., 2008).
- `SuperLearner` — The cross-validated OPTIMAL combination of base learners (van der Laan, 2007).
- `BayesianModelAveraging` — Weight models by their POSTERIOR probability, not pick one (Hoeting, 1999).
- `RandomSubspaceClassifier` — Decorrelate members by giving each a FEATURE subset (Ho, 1998).
- `NegativeCorrelationLearning` — Train neural members to DISAGREE, on purpose (Liu & Yao, 1999).
- `GrowNet` — Gradient boosting of shallow NEURAL nets (Badirli et al., 2020).
- `SnapshotEnsemble` — Many models for the price of ONE training run (Huang et al., 2017).
- `ProbabilisticRandomForest` — A forest that PROPAGATES feature uncertainty (Reis et al., 2019).
- `BayesianCommitteeMachine` — Fuse regressors by their PRECISION, not a flat average (Tresp, 2000).
- `RegressionViaClassification` — Turn regression into classification over BINS (Torgo & Gama, 1997).
- `FeatureWeightedLinearStacking` — Blend base models with weights that DEPEND on the input (Sill et al., 2009).
- `fit` — see `ensemble.fit` docstring for parameters and behaviour.
- `predict_proba` — see `ensemble.predict_proba` docstring for parameters and behaviour.
- `predict` — see `ensemble.predict` docstring for parameters and behaviour.
- `feature_importances_` — see `ensemble.feature_importances_` docstring for parameters and behaviour.
- `decision_function` — see `ensemble.decision_function` docstring for parameters and behaviour.
- `transform` — see `ensemble.transform` docstring for parameters and behaviour.

## `nupyml.svm` — tested in `test/test_svm_nb_data.py`

- `SVC` — Kernel SVM classifier (one-vs-one for multiclass).
- `SVR` — Epsilon-SVR.
- `LinearSVC` — Linear SVM via dual coordinate descent (Hsieh et al. 2008).
- `NuSVC` — SVC parameterized by nu: an upper bound on the training-error fraction
- `NuSVR` — SVR where nu bounds the fraction of support vectors.
- `fit` — see `svm.fit` docstring for parameters and behaviour.
- `predict_proba` — see `svm.predict_proba` docstring for parameters and behaviour.
- `predict_log_proba` — see `svm.predict_log_proba` docstring for parameters and behaviour.
- `decision_function` — see `svm.decision_function` docstring for parameters and behaviour.
- `predict` — see `svm.predict` docstring for parameters and behaviour.
- `obj` — see `svm.obj` docstring for parameters and behaviour.

## `nupyml.naive_bayes` — tested in `test/test_svm_nb_data.py`

- `GaussianNB` — Naive Bayes for continuous features.
- `MultinomialNB` — Naive Bayes for count features. The classic text classifier.
- `ComplementNB` — Multinomial NB corrected for imbalanced classes.
- `BernoulliNB` — Naive Bayes for binary features: presence/absence, not counts.
- `CategoricalNB` — Naive Bayes for categorical features: each feature has its own
- `predict_log_proba` — see `naive_bayes.predict_log_proba` docstring for parameters and behaviour.
- `predict_proba` — see `naive_bayes.predict_proba` docstring for parameters and behaviour.
- `predict` — see `naive_bayes.predict` docstring for parameters and behaviour.
- `fit` — see `naive_bayes.fit` docstring for parameters and behaviour.
- `partial_fit` — Incremental fit via per-class running sums.

## `nupyml.neighbors` — tested in `test/test_neighbors_nb_cluster.py`

- `KNeighborsClassifier` — Classify by majority vote among the k nearest training points.
- `KNeighborsRegressor` — see `neighbors.KNeighborsRegressor` docstring for parameters and behaviour.
- `NearestNeighbors` — see `neighbors.NearestNeighbors` docstring for parameters and behaviour.
- `KernelDensity` — Estimate a probability density without assuming its shape.
- `NearestCentroid` — Represent each class by ONE point -- its centroid -- and classify by nearest.
- `RadiusNeighborsClassifier` — Classify by ALL neighbours within a fixed RADIUS, not a fixed count.
- `KDTree` — K-dimensional tree for exact k-nearest-neighbour search.
- `KNNDensity` — Density estimate from the distance to the k-th nearest neighbour.
- `kneighbors` — see `neighbors.kneighbors` docstring for parameters and behaviour.
- `fit` — see `neighbors.fit` docstring for parameters and behaviour.
- `predict_proba` — see `neighbors.predict_proba` docstring for parameters and behaviour.
- `predict` — see `neighbors.predict` docstring for parameters and behaviour.
- `radius_neighbors` — see `neighbors.radius_neighbors` docstring for parameters and behaviour.
- `score_samples` — see `neighbors.score_samples` docstring for parameters and behaviour.
- `score` — see `neighbors.score` docstring for parameters and behaviour.
- `sample` — see `neighbors.sample` docstring for parameters and behaviour.

## `nupyml.discriminant` — tested in `test/test_hard_classics.py`

- `LinearDiscriminantAnalysis` — see `discriminant.LinearDiscriminantAnalysis` docstring for parameters and behaviour.
- `QuadraticDiscriminantAnalysis` — see `discriminant.QuadraticDiscriminantAnalysis` docstring for parameters and behaviour.
- `fit` — see `discriminant.fit` docstring for parameters and behaviour.
- `decision_function` — see `discriminant.decision_function` docstring for parameters and behaviour.
- `predict` — see `discriminant.predict` docstring for parameters and behaviour.
- `predict_proba` — see `discriminant.predict_proba` docstring for parameters and behaviour.
- `transform` — see `discriminant.transform` docstring for parameters and behaviour.

## `nupyml.multiclass` — tested in `test/test_multilabel_active.py`

- `OneVsRestClassifier` — see `multiclass.OneVsRestClassifier` docstring for parameters and behaviour.
- `OneVsOneClassifier` — see `multiclass.OneVsOneClassifier` docstring for parameters and behaviour.
- `OutputCodeClassifier` — Error-correcting output codes.
- `MultiOutputClassifier` — One independent classifier per output column.
- `MultiOutputRegressor` — see `multiclass.MultiOutputRegressor` docstring for parameters and behaviour.
- `ClassifierChain` — Chain of binary classifiers; each sees earlier predictions as features.
- `fit` — see `multiclass.fit` docstring for parameters and behaviour.
- `decision_function` — see `multiclass.decision_function` docstring for parameters and behaviour.
- `predict` — see `multiclass.predict` docstring for parameters and behaviour.
- `predict_proba` — see `multiclass.predict_proba` docstring for parameters and behaviour.
- `score` — see `multiclass.score` docstring for parameters and behaviour.

## `nupyml.multilabel` — tested in `test/test_multilabel_active.py`

- `BinaryRelevance` — One independent binary classifier per label -- the baseline.
- `ClassifierChain` — A chain of classifiers, each fed the previous labels' predictions.
- `LabelPowerset` — Turn each observed label-SET into a single class; do ordinary multiclass.
- `RAkEL` — RAndom k-labELsets: an ensemble of small label-powersets that vote.
- `MLkNN` — Multi-label k-nearest-neighbours with a Bayesian decision per label.

## `nupyml.ordinal` — tested in `test/test_ordinal_multitask.py`

- `OrdinalLogistic` — Proportional-odds (cumulative logit) model -- the classic ordinal method.
- `OrdinalRidge` — A pragmatic ordinal baseline: regress on the ranks, then snap to a class.

## `nupyml.calibration` — tested in `test/test_compression_calibration.py`

- `CalibratedClassifierCV` — Calibrate a classifier's scores with cross-validated Platt/isotonic maps.
- `expected_calibration_error` — ECE: the gap between confidence and accuracy, averaged over bins.
- `TemperatureScaling` — Divide the logits by a single learned temperature ``T`` (Guo et al., 2017).
- `HistogramBinning` — Calibrate binary probabilities by BINNING and using each bin's accuracy.
- `BetaCalibration` — Beta calibration: a flexible 2-parameter map for binary probabilities
- `objective` — see `calibration.objective` docstring for parameters and behaviour.
- `fit` — see `calibration.fit` docstring for parameters and behaviour.
- `predict` — see `calibration.predict` docstring for parameters and behaviour.
- `predict_proba` — see `calibration.predict_proba` docstring for parameters and behaviour.

## `nupyml.isotonic` — tested in `test/test_meta_calibration.py`

- `isotonic_regression` — Pool-adjacent-violators: the L2-closest monotone fit to ``y``.
- `IsotonicRegression` — see `isotonic.IsotonicRegression` docstring for parameters and behaviour.
- `fit` — see `isotonic.fit` docstring for parameters and behaviour.
- `predict` — see `isotonic.predict` docstring for parameters and behaviour.
- `transform` — see `isotonic.transform` docstring for parameters and behaviour.
- `fit_transform` — see `isotonic.fit_transform` docstring for parameters and behaviour.

## `nupyml.metric_learning` — tested in `test/test_neighbors_nb_cluster.py`

- `NCA` — Learn a linear transform that makes leave-one-out kNN work.
- `LMNN` — Large Margin Nearest Neighbours: pull targets in, push impostors out.
- `ITML` — Information-Theoretic Metric Learning: stay close to a prior metric.
- `LFDA` — Local Fisher Discriminant Analysis: LDA that respects MULTIMODAL classes.
- `RCA` — Relevant Component Analysis: whiten away WITHIN-chunk variation.

_Total public names on this page: 190._
