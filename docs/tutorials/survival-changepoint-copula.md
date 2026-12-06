# Survival, change points and copulas
<!-- agent-hint
covers: the survival, changepoint and copula packages
source: nupyml/survival/, nupyml/changepoint/, nupyml/copula/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: encoders.md
-->

These three packages cover time to event with censoring, shifts in a signal, and the shape of dependence between variables.

## Example

```python
import numpy as np
from nupyml.survival import KaplanMeier

durations = np.array([5.0, 6.0, 6.0, 2.0, 4.0, 4.0])
events = np.array([1, 0, 1, 1, 1, 0])
km = KaplanMeier().fit(durations, events)
print(km.predict(np.array([3.0, 5.0, 7.0])).round(3))
# [0.833 0.444 0.222]
```

## Survival

| Name | Notes |
| :--- | :--- |
| `KaplanMeier`, `NelsonAalen` | Non-parametric estimators |
| `CoxPH` | Cox proportional hazards |
| `RandomSurvivalForest` | Log-rank splits |
| `AFT`, `WeibullAFT` | Accelerated failure time (log-time) models |
| `AalenAdditiveHazards` | Time-varying effects that Cox forbids |
| `AalenJohansen` | Competing risks |
| `concordance_index`, `brier_score`, `integrated_brier_score`, `time_dependent_auc` | Censoring-aware evaluation (IPCW) |

## Change points

`pelt` (exact, by pruning), `binary_segmentation`, `cusum` and `bocpd` (Bayesian online, by a run-length posterior).

## Copulas

By Sklar's theorem, a copula models the shape of dependence separately from the marginals.

| Class | Tail dependence |
| :--- | :--- |
| `GaussianCopula` | None |
| `StudentTCopula` | Symmetric tails |
| `ClaytonCopula` | Lower |
| `GumbelCopula` | Upper |
| `FrankCopula` | None |

---
[← Graphs and embeddings](graphs-and-embeddings.md) · [Home](../index.md) · [Encoders and feature engineering →](encoders.md)
