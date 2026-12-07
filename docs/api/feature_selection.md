# nupyml.feature_selection
<!-- agent-hint
covers: public classes and functions of nupyml.feature_selection, with signatures
source: nupyml/feature_selection/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

10 classes and 7 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `Boruta` | class | `(estimator=None, n_iter=30, alpha=0.05, random_state=None)` | All-RELEVANT selection: keep every feature that beats random noise. |
| `RFE` | class | `(estimator, n_features_to_select=None, step=1)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `RFECV` | class | `(estimator, step=1, cv=None, scoring=None, min_features_to_select=1)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `SelectFpr` | class | `(score_func=<function f_classif>, alpha=0.05)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `SelectFromModel` | class | `(estimator, threshold=None, max_features=None, prefit=False)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `SelectKBest` | class | `(score_func=<function f_classif>, k=10)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `SelectPercentile` | class | `(score_func=<function f_classif>, percentile=10)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `SequentialFeatureSelector` | class | `(estimator, n_features_to_select=None, direction='forward', cv=None, scoring=None)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `StabilitySelection` | class | `(estimator=None, n_bootstrap=50, threshold=0.6, sample_fraction=0.5, random_state=None)` | Keep only features selected CONSISTENTLY across many resamples. |
| `VarianceThreshold` | class | `(threshold=0.0)` | Opt-in pandas output. pandas stays optional: without it, or without |
| `chi2` | function | `(X, y)` | Chi-squared statistic between non-negative features and class labels. |
| `f_classif` | function | `(X, y)` | One-way ANOVA F-value per feature. |
| `f_regression` | function | `(X, y)` |  |
| `mrmr` | function | `(X, y, n_features, discrete=False)` | Minimum Redundancy Maximum Relevance: pick informative, NON-redundant ones. |
| `mutual_info_classif` | function | `(X, y, n_neighbors=3)` |  |
| `mutual_info_regression` | function | `(X, y, n_neighbors=3)` |  |
| `relieff` | function | `(X, y, n_neighbors=10, random_state=None)` | ReliefF: score features by how well they separate NEAR MISSES from NEAR HITS. |

---
[← nupyml.feature_extraction](feature_extraction.md) · [Home](../index.md) · [nupyml.gaussian_process →](gaussian_process.md)
