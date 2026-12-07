# Encoders and feature engineering
<!-- agent-hint
covers: the encoders package and the advanced feature selectors
source: nupyml/encoders/, nupyml/feature_selection/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: image.md
-->

Plain target encoding leaks the target. The encoders here bound that leakage.

## Example

```python
import numpy as np
from nupyml.encoders import WOEEncoder

cats = np.array([["a"], ["a"], ["b"], ["b"], ["b"], ["a"]])
y = np.array([1, 1, 0, 0, 1, 0])
print(WOEEncoder().fit_transform(cats, y).round(3).ravel())
# [ 0.511  0.511 -0.511 -0.511 -0.511  0.511]
```

## Encoders

| Class | Notes |
| :--- | :--- |
| `WOEEncoder` | Weight of evidence, the credit-scoring standard |
| `JamesSteinEncoder` | Shrinks by the standard error of the estimate |
| `MEstimateEncoder`, `LeaveOneOutEncoder` | Smoothed and leave-one-out target encoding |
| `BinaryEncoder`, `CountEncoder` | Encoders that do not use the target |
| `Winsorizer`, `RareLabelEncoder` | Outlier and rare-level handling |
| `CyclicalEncoder` | Sine and cosine, so hour 23 neighbours hour 0 |
| `MDLPDiscretizer` | Supervised, entropy-driven cut points |
| `DateTimeFeatures` | Calendar fields and their cyclical encodings from a timestamp |

## Feature selectors

`Boruta` (shadow features), `mrmr` (relevance minus redundancy), `relieff` (near hits and near misses) and `StabilitySelection` (bootstrap consistency).

---
[← Survival, change points and copulas](survival-changepoint-copula.md) · [Home](../index.md) · [Image processing and vision →](image.md)
