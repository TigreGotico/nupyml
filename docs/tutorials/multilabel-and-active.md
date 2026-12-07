# Multi-label and active learning
<!-- agent-hint
covers: the multilabel and active packages
source: nupyml/multilabel/, nupyml/active/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: optimal-transport.md
-->

`multilabel` predicts a set of labels for each example. `active` chooses which few examples are worth the cost of a label.

## Example

```python
import numpy as np
from nupyml.linear_model import LogisticRegression
from nupyml.multilabel import BinaryRelevance

rng = np.random.RandomState(0)
X = rng.normal(size=(100, 3))
Y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype(int)
model = BinaryRelevance(LogisticRegression(max_iter=200)).fit(X, Y)
print(model.predict(X[:3]).tolist(), Y[:3].tolist())
# [[1, 1], [1, 1], [1, 0]] [[1, 1], [1, 1], [1, 0]]
```

## Multi-label ladder

The classes form a ladder of growing awareness of label correlation: `BinaryRelevance`, `ClassifierChain`, `LabelPowerset`, `RAkEL` and `MLkNN`.

## Active learning

| Function | Query rule |
| :--- | :--- |
| `uncertainty_sampling`, `margin_sampling`, `entropy_sampling` | The least certain points |
| `query_by_committee` | The points where a committee disagrees |
| `expected_model_change` | The points that change the model most |
| `core_set` | A diverse subset |

The tension is between querying the uncertain points and querying the diverse ones.

---
[← Text, topics and language models](text-and-topics.md) · [Home](../index.md) · [Optimal transport and metric learning →](optimal-transport.md)
