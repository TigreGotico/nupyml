# AutoML searchers and meta-learning
<!-- agent-hint
covers: the AutoML-lite searchers in model_selection and the meta package
source: nupyml/model_selection/, nupyml/meta/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: other-families.md
-->

These classes search hyperparameters with a budget and learn how to adapt to new tasks.

## Example

```python
from nupyml.datasets import load_iris
from nupyml.linear_model import LogisticRegression
from nupyml.model_selection import HalvingGridSearchCV

X, y = load_iris(return_X_y=True)
search = HalvingGridSearchCV(LogisticRegression(max_iter=200), {"C": [0.01, 0.1, 1.0, 10.0]}, cv=3, random_state=0).fit(X, y)
print(search.best_params_)
# {'C': 10.0}
```

## Searchers

`HyperbandSearchCV` hedges across successive-halving brackets. `BOHBSearchCV` combines the Hyperband schedule with TPE proposals. `TPESearchCV` is the tree-structured Parzen estimator. It models the good region and samples toward it. They join `GridSearchCV`, `RandomizedSearchCV` and `HalvingGridSearchCV`. See [Evaluation and tuning](evaluation-and-tuning.md).

## Meta-learning

| Name | Notes |
| :--- | :--- |
| `PrototypicalNetwork`, `MatchingNetwork` | Few-shot classification |
| `Reptile`, `MAML` | Learn an initialisation that adapts in a few steps |
| `extract_meta_features` | Dataset features for algorithm selection |

---
[← Imbalanced data and recommenders](imbalance-and-recommenders.md) · [Home](../index.md) · [Other families →](other-families.md)
