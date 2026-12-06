# Explainability & Fairness

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.explain` — tested in `test/test_explain_glassbox.py`

- `permutation_importance` — Global importance by breaking one feature at a time.
- `partial_dependence` — How the average prediction moves as one feature sweeps its range.
- `ice` — Individual Conditional Expectation: one PDP curve PER row, not averaged.
- `LIME` — Local Interpretable Model-agnostic Explanations.
- `KernelSHAP` — Shapley-value attributions: the UNIQUE fair credit assignment.
- `integrated_gradients` — Attribution for a differentiable model, by integrating along a path.
- `ExplainableBoostingRegressor` — EBM for regression (squared-error, so the gradient is the residual).
- `ExplainableBoostingClassifier` — EBM for binary classification (logistic loss; shapes are in log-odds).
- `accumulated_local_effects` — ALE: the unbiased replacement for a partial-dependence plot.
- `h_statistic` — Friedman's H-statistic: how much of the (a, b) effect is INTERACTION.
- `surrogate_tree` — Fit an interpretable decision tree to the black box's OWN predictions.
- `Anchors` — Find a high-precision IF-THEN rule that ANCHORS a prediction.
- `counterfactual` — Find the NEAREST input that flips the prediction -- an actionable "what-if".
- `TreeSHAP` — Exact Shapley feature attributions for a single nupyml decision tree.

## `nupyml.fairness` — tested in `test/test_fairness.py`

- `selection_rate` — Positive-prediction rate within each group (the raw material of parity).
- `demographic_parity_difference` — max - min positive-prediction rate across groups.
- `disparate_impact_ratio` — min/max selection-rate ratio -- the "80% rule" statistic.
- `equal_opportunity_difference` — max - min TRUE-POSITIVE rate across groups.
- `equalized_odds_difference` — The larger of the TPR gap and the FPR gap across groups.
- `predictive_parity_difference` — max - min PRECISION across groups.
- `Reweighing` — Pre-processing: sample weights that de-correlate label and group.
- `CorrelationRemover` — Pre-processing: linearly project the sensitive signal OUT of the features.
- `ThresholdOptimizer` — Post-processing: pick a PER-GROUP decision threshold for a fairness goal.
- `ExponentiatedGradientReduction` — In-processing: reduce fair classification to a sequence of REWEIGHTED fits.

## `nupyml.imbalance` — tested in `test/test_sample_weight.py`

- `RandomOverSampler` — Duplicate minority points until the classes balance.
- `RandomUnderSampler` — Drop majority points until the classes balance.
- `SMOTE` — Synthetic Minority Over-sampling: interpolate, do not copy.
- `ADASYN` — Adaptive synthesis: MORE synthetic points where the minority is hard.
- `TomekLinks` — Clean the boundary by removing majority points in Tomek links.
- `NearMiss` — Undersample the majority by keeping points CLOSEST to the minority.
- `BorderlineSMOTE` — SMOTE that synthesises ONLY near the decision boundary.
- `BalancedRandomForest` — A random forest where every tree trains on a balanced bootstrap.
- `RUSBoost` — AdaBoost that random-undersamples the majority before each weak learner.
- `EasyEnsemble` — Bag several INDEPENDENT balanced learners over different undersamples.

_Total public names on this page: 34._
