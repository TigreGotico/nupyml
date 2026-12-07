# nupyml.encoders
<!-- agent-hint
covers: public classes and functions of nupyml.encoders, with signatures
source: nupyml/encoders/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

11 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BinaryEncoder` | class | `()` | Represent a category by the BINARY DIGITS of its ordinal id. |
| `CountEncoder` | class | `(normalize=False)` | Replace each category by how OFTEN it occurs. Target-free, one column. |
| `CyclicalEncoder` | class | `(period)` | Encode a cyclical feature as (sin, cos) so its ends wrap around. |
| `DateTimeFeatures` | class | `(cyclical=True)` | Explode a timestamp into the calendar features a model can actually use. |
| `JamesSteinEncoder` | class | `()` | Shrink each category's target mean toward the global mean, by reliability. |
| `LeaveOneOutEncoder` | class | `()` | Encode each row with its category mean computed WITHOUT that row. |
| `MDLPDiscretizer` | class | `(min_gain=0.0)` | Let the TARGET choose the bin edges (Fayyad & Irani, 1993). |
| `MEstimateEncoder` | class | `(m=1.0)` | Target mean shrunk toward the prior by a single smoothing count. |
| `RareLabelEncoder` | class | `(tol=0.01, rare_label='Rare')` | Fold infrequent categories into a single 'Rare' bucket. |
| `WOEEncoder` | class | `(smoothing=0.5)` | Weight of Evidence: encode a category by its log-odds against the base. |
| `Winsorizer` | class | `(lower=5.0, upper=95.0)` | Clip extreme values to percentiles instead of dropping the rows. |

---
[← nupyml.embed](embed.md) · [Home](../index.md) · [nupyml.ensemble →](ensemble.md)
