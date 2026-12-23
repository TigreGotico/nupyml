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

## Ranking

`LambdaMART` and `RankNet` learn to rank. The functions `ndcg_at_k`, `ndcg_from_scores`, `dcg_at_k`, `average_precision`, `mean_average_precision`, `mean_reciprocal_rank` and `hit_rate_at_k` judge an order.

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
