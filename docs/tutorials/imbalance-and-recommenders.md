# Imbalanced data and recommenders
<!-- agent-hint
covers: the imbalance and recommend packages, learning to rank, and ratings from comparisons
source: nupyml/imbalance/, nupyml/recommend/, nupyml/ranking/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: automl-and-meta.md
-->

`imbalance` holds resamplers and balanced ensembles. `recommend` holds latent-factor, neighbourhood and neural recommenders.

## Example

```python
import numpy as np
from nupyml.imbalance import SMOTE

rng = np.random.RandomState(0)
X = np.vstack([rng.normal(0, 1, (90, 2)), rng.normal(3, 1, (10, 2))])
y = np.array([0] * 90 + [1] * 10)
Xr, yr = SMOTE(random_state=0).fit_resample(X, y)
print(np.bincount(y), np.bincount(yr))
# [90 10] [90 90]
```

## Imbalance

Resamplers: `SMOTE`, `ADASYN`, `BorderlineSMOTE`, `TomekLinks`, `NearMiss`, `RandomOverSampler` and `RandomUnderSampler`.

`EditedNearestNeighbours` removes samples that their neighbours disagree with. `CondensedNearestNeighbour` keeps a subset from which the 1-nearest-neighbour rule still labels each training sample right. Both reduce all classes, so they clean and shrink the data of a neighbour model and do not balance it.

Balanced ensembles fold the balancing into the model. The majority class is never discarded for good.

- `BalancedRandomForest` trains each tree on a balanced bootstrap.
- `RUSBoost` undersamples before each boosting round.
- `EasyEnsemble` bags independent balanced learners.

## Recommenders

| Family | Classes |
| :--- | :--- |
| Latent factor | `MatrixFactorization`, `ALS`, `BPR`, `FactorizationMachine`, `SVDpp` (which also uses which items a user rated) |
| Neighbourhood | `UserBasedCF`, `ItemBasedCF`, `SlopeOne`, `CoClusteringCF`, `SLIM` |
| Neural | `NeuralCF`, `DeepFM`, `GRU4Rec` (session based) |

`FactorizationMachine` stays finite on features that are not scaled. It divides each gradient step by a term that grows with the gradient (an implicit SGD step). The steps are then short, so the fit can still be poor. Scale the features and center `y` for a good fit. With `task="classification"` the target takes two labels of any kind, or numbers from 0 to 1, and `predict_proba` follows the order of `classes_`. With `task="regression"` there is no `predict_proba`.

`FactorizationMachine`, `MatrixFactorization` and `SVDpp` raise `ValueError` when a fit ends with parameters that are not finite. `MatrixFactorization` and `SVDpp` use the same kind of step, so ratings from 0 to 1000 need no scaling. With much larger ratings the fit stays finite, but it can be worse than the mean rating: scale them. A rating that is NaN or infinite raises `ValueError`.

An id can be in the range of a fit and have no data. The result for it does not use a random start value:

| Class | Id with no data | Result |
| :--- | :--- | :--- |
| `MatrixFactorization`, `SVDpp` | user or item with no rating | the global mean plus the bias of the known one |
| `ALS` | user or item with no rating | 0 |
| `BPR` | user with no interaction | the score of each item is 0 |
| `BPR` | item with no interaction | only the negative samples move its score from 0 |
| `FactorizationMachine` | column that is zero in each row | the column does not change a prediction |
| `NeuralCF`, `DeepFM`, `CoClusteringCF` | user or item with no rating, also out of range | the average rating of the known one, or the global mean |
| `GRU4Rec` | item that is never before another item | the GRU reads a zero vector for it |

`BPR` does not train on a user that chose every item, because that user has no negative. If each user is such a user, `fit` raises `ValueError`.

A negative user or item id raises `ValueError`.

A model that an older version saved keeps its old values for these ids until you fit it again. `CoClusteringCF` is different: a saved model uses the rule above without a new fit.

## Ranking

`LambdaMART` and `RankNet` learn to rank. The functions `ndcg_at_k`, `ndcg_from_scores`, `dcg_at_k`, `average_precision`, `mean_average_precision`, `mean_reciprocal_rank` and `hit_rate_at_k` judge an order. All except `ndcg_from_scores` take the relevance of the items in the order of the ranking.

`ndcg_from_scores` and `nupyml.metrics.ndcg_score` take the scores. Items with equal scores have no order, so these functions give the mean over all orders of such items. A model that gives each item the same score gets the value of a random order, not 1. `ndcg_score` takes one row for each query and gives each query the same weight.

## Ratings from comparisons

| Function | Input |
| :--- | :--- |
| `bradley_terry` | A table of wins between pairs |
| `plackett_luce` | Rankings of two or more items |
| `elo_update`, `glicko_update`, `trueskill_update` | One game, or one rating period, at a time |
| `rasch` | Right and wrong answers of persons to items |

```python
from nupyml.ranking import bradley_terry, elo_update

wins = np.array([[0, 3], [1, 0]])   # the first item won three games of four
print(bradley_terry(wins).round(3))
print(elo_update(1500, 1500, 1.0))
# [0.75 0.25]
# (1516.0, 1484.0)
```

---
[← Image processing and vision](image.md) · [Home](../index.md) · [AutoML searchers and meta-learning →](automl-and-meta.md)
