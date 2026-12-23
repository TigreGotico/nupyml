# Trees and ensembles
<!-- agent-hint
covers: the tree and ensemble packages: how CART splits, and how bagging, boosting, stacking and mixtures differ
source: nupyml/tree/__init__.py, nupyml/ensemble/__init__.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: svm.md
-->

A tree asks yes/no questions about single features and reads a constant from the leaf. Ensembles combine many trees. Bagging cuts variance and boosting cuts bias.

## Example

```python
from nupyml.datasets import load_breast_cancer
from nupyml.ensemble import GradientBoostingClassifier, RandomForestClassifier
from nupyml.model_selection import train_test_split
from nupyml.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
for model in (DecisionTreeClassifier(random_state=0), RandomForestClassifier(n_estimators=50, random_state=0)):
    print(type(model).__name__, round(model.fit(Xtr, ytr).score(Xte, yte), 4))
# DecisionTreeClassifier 0.9415
# RandomForestClassifier 0.9649
```

## Trees

A tree is a piecewise-constant function. Its pieces are axis-aligned boxes. Three properties follow from that shape.

- A tree needs no scaling. Only the order of a feature matters, so any monotone transform leaves the tree unchanged.
- Interactions come free. A split inside a split is a conjunction.
- Diagonal boundaries are awkward. A staircase of axis-aligned cuts approximates a 45-degree line.

As in scikit-learn, a row with `sample_weight` 0 has no effect on a tree. It does not count towards `min_samples_leaf`. A forest with `bootstrap=True` still draws such rows.

A tree left alone fits the training data perfectly and generalises poorly. The parameters `max_depth`, `min_samples_leaf` and `ccp_alpha` stop that, and the ensembles exist because averaging many trees works better.

Finding the optimal tree is NP-complete, so CART is greedy. Each node takes the single best split and never reconsiders it. "Best" means the split that most reduces impurity: Gini `1 - sum(p_k^2)`, entropy `-sum(p_k log p_k)`, or variance for regression.

The split search is fast because thresholds are nested. After a sort by the feature, a single cumulative sum over the labels gives the class counts of the left side at every threshold. One sort and one cumulative sum score all candidate splits.

| Class | What it adds |
| :--- | :--- |
| `DecisionTreeClassifier`, `DecisionTreeRegressor` | Vectorised CART, cost-complexity pruning (`ccp_alpha`), native NaN routing, monotonic constraints |
| `ObliviousDecisionTreeClassifier`, `ObliviousDecisionTreeRegressor` | Symmetric trees |
| `LinearTreeRegressor` | Linear models in the leaves |

## Bagging: attack the variance

A deep tree has low bias and high variance. Averaging independent estimates cancels the noise. Bagging resamples the data with replacement, so each tree sees about 63 percent of the rows. The trees stay correlated, so the variance reduction is partial. `RandomForestClassifier` hides features at each split to reduce the correlation. Bagging uses deep trees on purpose. It leaves the bias untouched.

`ExtraTreesClassifier` and `ExtraTreesRegressor` (Geurts, Ernst and Wehenkel 2006) do not resample by default (`bootstrap=False`). At each split, they draw one uniform threshold for each candidate feature, between the minimum and the maximum in the node. They keep the best of these splits. A feature that is constant in the node is not a candidate. The number of candidates is `max_features`: `"sqrt"` for the classifier and all features for the regressor.

## Boosting: attack the bias

Boosting fits members in sequence. Each member targets what the ensemble got wrong.

- `AdaBoostClassifier` gives misclassified samples more weight.
- `GradientBoostingRegressor` and the `HistGradientBoosting*` classes fit the next tree to the negative gradient of the loss. Each tree is one step in function space, and `learning_rate` is the step size.

Boosting members must be weak. A strong learner fits the residual in one step and leaves nothing to correct. Boosting can still overfit. The `learning_rate`, `subsample` and early stopping parameters control that.

The boosting variants in `_boosting_variants.py` add one idea each.

| Name | Idea |
| :--- | :--- |
| `GOSSRegressor` | Keep the large gradients, sample the rest and reweight the sample |
| `exclusive_feature_bundles` | Pack mutually exclusive features into one column |
| `ordered_target_statistic` | Avoid the target leak in target encoding |
| `DARTRegressor` | Dropout for trees |
| `NGBoostRegressor` | Predicts a distribution |

## Stacking and mixtures

`StackingClassifier` trains a meta-model on the members' predictions. The predictions must be out of fold. Predictions about training data are too optimistic, and the meta-model would learn to trust the biggest overfitter.

`MixtureOfExpertsRegressor` does not average and does not run in sequence. A learned gate routes each input to the member that specialises in it. Use it when the data is a union of regimes.

| Strategy | Effect |
| :--- | :--- |
| Bagging: deep trees, in parallel | Cuts variance |
| Boosting: shallow trees, in sequence | Cuts bias |
| Stacking: learn how to combine | Cuts both |
| Mixture: learn whom to ask | Fits piecewise structure |

## All ensemble classes

| Family | Classes |
| :--- | :--- |
| Forests and bagging | `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `BaggingClassifier`, `BaggingRegressor`, `RandomSubspaceClassifier`, `RandomTreesEmbedding`, `QuantileForest` |
| Boosting | `AdaBoostClassifier`, `AdaBoostRegressor`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` (binned, second order, NaN and categorical support), `GOSSRegressor`, `DARTRegressor`, `NGBoostRegressor`, `OrderedBoostingRegressor` |
| Combination | `VotingClassifier`, `VotingRegressor`, `StackingClassifier`, `StackingRegressor`, `MixtureOfExpertsClassifier`, `MixtureOfExpertsRegressor`, `EnsembleSelectionClassifier`, `EnsembleSelectionRegressor`, `SuperLearner`, `BayesianModelAveraging`, `KNORA`, `FeatureWeightedLinearStacking`, `BayesianCommitteeMachine` |
| Specialised forests | `ExplainableBoostingClassifier`, `RotationForestClassifier`, `CascadeForestClassifier`, `RegularizedGreedyForest`, `MondrianForest` (online), `ProbabilisticRandomForest`, `RegressionViaClassification` |
| Neural members | `NegativeCorrelationLearning`, `GrowNet`, `SnapshotEnsemble` |

`RegularizedGreedyForest` splits a leaf or starts a tree, whichever lowers the penalised loss most, and fits all leaf weights again when the number of leaves passes a multiple of `opt_interval`. The default is 10, because the default forest has 100 leaves. The paper uses 100, for forests of thousands of leaves. `method="boosting"` adds whole trees instead.

`sample_weight` is available in `fit` for `DecisionTreeClassifier`, `DecisionTreeRegressor`, the forests, `ExtraTrees*`, `Bagging*`, `GradientBoostingRegressor` and `HistGradientBoosting*`. `warm_start` is available for the forests, `ExtraTrees*` and `GradientBoostingRegressor`. A warm start of a forest only adds trees: a lower `n_estimators` raises `ValueError`. `oob_score=True` needs `bootstrap=True`.

The histogram trees in `nupyml/ensemble/_hist_gb.py` are worth reading. They use `np.bincount` instead of `np.add.at`, and they use the subtraction trick (`parent - child == sibling`) to halve the work at every level.

---
[← Linear models and discriminant analysis](linear-models.md) · [Home](../index.md) · [Support vector machines and kernel approximation →](svm.md)
