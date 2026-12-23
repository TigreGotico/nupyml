# nupyml.fairness
<!-- agent-hint
covers: public classes and functions of nupyml.fairness, with signatures
source: nupyml/fairness/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 6 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `CorrelationRemover` | class | `(alpha=1.0)` | Pre-processing: linearly project the sensitive signal OUT of the features. |
| `ExponentiatedGradientReduction` | class | `(estimator, eps=0.02, n_iter=20, eta=1.0, random_state=None)` | In-processing: reduce fair classification to a sequence of REWEIGHTED fits. |
| `Reweighing` | class | `()` | Pre-processing: sample weights that de-correlate label and group. |
| `ThresholdOptimizer` | class | `(estimator, constraint='demographic_parity', grid=101)` | Post-processing: pick a PER-GROUP decision threshold for a fairness goal. |
| `demographic_parity_difference` | function | `(y_pred, sensitive, *, pos_label=None)` | max - min positive-prediction rate across groups. |
| `disparate_impact_ratio` | function | `(y_pred, sensitive, *, pos_label=None)` | min/max selection-rate ratio -- the "80% rule" statistic. |
| `equal_opportunity_difference` | function | `(y_true, y_pred, sensitive, *, pos_label=None)` | max - min TRUE-POSITIVE rate across groups. |
| `equalized_odds_difference` | function | `(y_true, y_pred, sensitive, *, pos_label=None)` | The larger of the TPR gap and the FPR gap across groups. |
| `predictive_parity_difference` | function | `(y_true, y_pred, sensitive, *, pos_label=None)` | max - min PRECISION across groups. |
| `selection_rate` | function | `(y_pred, sensitive, *, pos_label=None)` | Positive-prediction rate within each group (the raw material of parity). |

---
[← nupyml.export](export.md) · [Home](../index.md) · [nupyml.feature_extraction →](feature_extraction.md)
