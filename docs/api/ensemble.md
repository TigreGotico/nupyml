# nupyml.ensemble
<!-- agent-hint
covers: public classes and functions of nupyml.ensemble, with signatures
source: nupyml/ensemble/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

42 classes and 4 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AdaBoostClassifier` | class | `(estimator=None, n_estimators=50, learning_rate=1.0, random_state=None)` | Adaptive boosting: reweight the data toward what the ensemble gets wrong. |
| `AdaBoostRegressor` | class | `(estimator=None, n_estimators=50, learning_rate=1.0, loss='linear', random_state=None)` | AdaBoost.R2: reweight toward the samples the ensemble predicts worst. |
| `BaggingClassifier` | class | `(estimator=None, n_estimators=10, max_samples=1.0, bootstrap=True, random_state=None)` | Bootstrap AGGregatING: fit members on resamples, then average. |
| `BaggingRegressor` | class | `(estimator=None, n_estimators=10, max_samples=1.0, bootstrap=True, random_state=None)` | Bootstrap AGGregatING: fit members on resamples, then average. |
| `BayesianCommitteeMachine` | class | `(estimators, prior_var=1.0)` | Fuse regressors by their PRECISION, not a flat average (Tresp, 2000). |
| `BayesianModelAveraging` | class | `(estimators, n_params=None)` | Weight models by their POSTERIOR probability, not pick one (Hoeting, 1999). |
| `CascadeForestClassifier` | class | `(n_layers=5, n_forests=2, n_estimators=30, max_depth=None, tol=0.0001, random_state=None)` | Deep Forest: stack forest LAYERS like a neural net (Zhou & Feng, 2017). |
| `DARTRegressor` | class | `(n_estimators=100, learning_rate=0.1, max_depth=3, drop_rate=0.1, skip_drop=0.5, random_state=None)` | Dropouts meet Multiple Additive Regression Trees. |
| `EnsembleSelectionClassifier` | class | `(estimators, n_rounds=50, val_fraction=0.3, random_state=None)` | Greedy ensemble selection for classification (blends probabilities). |
| `EnsembleSelectionRegressor` | class | `(estimators, n_rounds=50, val_fraction=0.3, random_state=None)` | Greedy ensemble selection for regression (blends predictions by MSE). |
| `ExplainableBoostingClassifier` | class | `(n_rounds=200, learning_rate=0.1, max_leaf_nodes=8, random_state=None)` | A glass-box GA2M: boosted per-feature shape functions (Lou et al., 2013). |
| `ExtraTreesClassifier` | class | `(n_estimators=100, criterion='gini', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', bootstrap=True, oob_score=False, warm_start=False, ccp_alpha=0.0, monotonic_cst=None, random_state=None)` | Extremely randomised trees: no bootstrap, more randomness per split. |
| `ExtraTreesRegressor` | class | `(n_estimators=100, criterion='squared_error', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=1.0, bootstrap=True, oob_score=False, warm_start=False, ccp_alpha=0.0, monotonic_cst=None, random_state=None)` | Bagging plus feature subsampling at every split. |
| `FeatureWeightedLinearStacking` | class | `(estimators, alpha=1.0, val_fraction=0.5, random_state=None)` | Blend base models with weights that DEPEND on the input (Sill et al., 2009). |
| `GOSSRegressor` | class | `(max_iter=100, learning_rate=0.1, max_depth=None, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, max_bins=255, top_rate=0.2, other_rate=0.1, random_state=None)` | Gradient boosting trained on a gradient-biased subsample each round. |
| `GradientBoostingClassifier` | class | `(n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1, subsample=1.0, random_state=None)` | Gradient boosting for classification: K trees per round, one per class. |
| `GradientBoostingRegressor` | class | `(n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1, subsample=1.0, warm_start=False, random_state=None)` | Gradient descent in function space, one tree per step. |
| `GrowNet` | class | `(n_stages=20, hidden=16, boost_lr=0.3, epochs=60, lr=0.02, random_state=None)` | Gradient boosting of shallow NEURAL nets (Badirli et al., 2020). |
| `HistGradientBoostingClassifier` | class | `(max_iter=100, learning_rate=0.1, max_depth=None, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, max_bins=255, categorical_features=None, early_stopping=False, validation_fraction=0.1, n_iter_no_change=10, tol=1e-07, random_state=None)` | Base class for all estimators. |
| `HistGradientBoostingRegressor` | class | `(max_iter=100, learning_rate=0.1, max_depth=None, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, max_bins=255, categorical_features=None, early_stopping=False, validation_fraction=0.1, n_iter_no_change=10, tol=1e-07, random_state=None)` | Base class for all estimators. |
| `KNORA` | class | `(estimators, k=7, mode='union', random_state=None)` | Pick the competent classifiers for EACH query (Ko et al., 2008). |
| `MixtureOfExpertsClassifier` | class | `(n_experts=4, expert_hidden=(32,), n_epochs=200, learning_rate=0.01, batch_size=32, load_balance_coef=0.1, random_state=None)` | Classification by gated specialists. |
| `MixtureOfExpertsRegressor` | class | `(n_experts=4, expert_hidden=(32,), n_epochs=200, learning_rate=0.01, batch_size=32, load_balance_coef=0.1, random_state=None)` | Regression by gated specialists. |
| `MondrianForest` | class | `(n_estimators=25, lifetime=2.0, random_state=None)` | A random forest that grows ONLINE from a Mondrian process (Lakshminarayanan, 2014). |
| `NGBoostRegressor` | class | `(n_estimators=200, learning_rate=0.05, max_depth=3, natural_gradient=True, random_state=None)` | Boosting that outputs a DISTRIBUTION, not a number. |
| `NegativeCorrelationLearning` | class | `(n_estimators=5, hidden=16, lam=0.5, epochs=300, lr=0.02, random_state=None)` | Train neural members to DISAGREE, on purpose (Liu & Yao, 1999). |
| `OrderedBoostingRegressor` | class | `(n_estimators=100, learning_rate=0.1, max_depth=3, n_permutations=1, random_state=None)` | Boosting where each tree's residuals come from a model that never saw the |
| `ProbabilisticRandomForest` | class | `(n_estimators=25, max_depth=None, n_samples=10, feature_sigma=0.1, random_state=None)` | A forest that PROPAGATES feature uncertainty (Reis et al., 2019). |
| `QuantileForest` | class | `(n_estimators=100, max_depth=None, min_samples_leaf=5, random_state=None)` | Random forest that answers ``predict_quantile`` for any quantile. |
| `RandomForestClassifier` | class | `(n_estimators=100, criterion='gini', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', bootstrap=True, oob_score=False, warm_start=False, ccp_alpha=0.0, monotonic_cst=None, random_state=None)` | Bagging plus feature subsampling at every split. |
| `RandomForestRegressor` | class | `(n_estimators=100, criterion='squared_error', max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=1.0, bootstrap=True, oob_score=False, warm_start=False, ccp_alpha=0.0, monotonic_cst=None, random_state=None)` | Bagging plus feature subsampling at every split. |
| `RandomSubspaceClassifier` | class | `(estimator=None, n_estimators=25, max_features=0.5, random_state=None)` | Decorrelate members by giving each a FEATURE subset (Ho, 1998). |
| `RandomTreesEmbedding` | class | `(n_estimators=10, max_depth=5, min_samples_leaf=1, sparse_output=True, random_state=None)` | Use a forest of totally random trees as a feature map. |
| `RegressionViaClassification` | class | `(classifier=None, n_bins=10, strategy='quantile')` | Turn regression into classification over BINS (Torgo & Gama, 1997). |
| `RegularizedGreedyForest` | class | `(max_leaves=100, learning_rate=0.5, l2=0.1, max_tree_depth=4, random_state=None)` | Grow ONE forest structure under an explicit penalty (Johnson & Zhang, 2014). |
| `RotationForestClassifier` | class | `(n_estimators=25, n_subsets=3, max_depth=None, random_state=None)` | Decorrelate trees by ROTATING each one's feature space (Rodriguez, 2006). |
| `SnapshotEnsemble` | class | `(n_snapshots=5, hidden=32, cycle_epochs=80, lr_max=0.05, random_state=None)` | Many models for the price of ONE training run (Huang et al., 2017). |
| `StackingClassifier` | class | `(estimators, final_estimator=None, cv=5, passthrough=False)` | Fit base estimators, then a meta-learner on their cross-val predictions. |
| `StackingRegressor` | class | `(estimators, final_estimator=None, cv=5, passthrough=False)` | Fit base estimators, then a meta-learner on their cross-val predictions. |
| `SuperLearner` | class | `(estimators, n_folds=5, random_state=None)` | The cross-validated OPTIMAL combination of base learners (van der Laan, 2007). |
| `VotingClassifier` | class | `(estimators, voting='hard', weights=None)` | Base class for all estimators. |
| `VotingRegressor` | class | `(estimators, weights=None)` | Base class for all estimators. |
| `bundle_features` | function | `(X_binned, bundles, n_bins)` | Encode bundled features into one column each, by offsetting their bins. |
| `exclusive_feature_bundles` | function | `(X_binned, max_conflict_rate=0.0)` | Exclusive Feature Bundling: pack mutually-exclusive features into one. |
| `goss_sample` | function | `(gradients, top_rate=0.2, other_rate=0.1, rng=None)` | Gradient-based One-Side Sampling: keep the big gradients, sample the rest. |
| `ordered_target_statistic` | function | `(values, y, rng=None, prior_weight=1.0, prior=None)` | Encode a category by the mean target of the rows BEFORE it in an order. |

---
[← nupyml.encoders](encoders.md) · [Home](../index.md) · [nupyml.evolutionary →](evolutionary.md)
