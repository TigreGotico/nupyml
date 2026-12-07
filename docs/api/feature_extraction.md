# nupyml.feature_extraction
<!-- agent-hint
covers: public classes and functions of nupyml.feature_extraction, with signatures
source: nupyml/feature_extraction/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `CountVectorizer` | class | `(lowercase=True, ngram_range=(1, 1), min_df=1, max_df=1.0, max_features=None, binary=False, stop_words=None)` | Base class for all estimators. |
| `DeepFeatureSynthesis` | class | `(group_col=0, primitives=('mean', 'std', 'max', 'min', 'count'))` | Generate per-group AGGREGATION features (featuretools-lite). |
| `DictVectorizer` | class | `()` | Turn dicts of features into a matrix, one-hot encoding string values. |
| `FeatureHasher` | class | `(n_features=1024, alternate_sign=True)` | The hashing trick: map features to columns by HASHING, no vocabulary. |
| `HashingVectorizer` | class | `(n_features=262144, alternate_sign=True)` | Text vectorization by hashing tokens -- stateless CountVectorizer. |
| `TfidfVectorizer` | class | `(lowercase=True, ngram_range=(1, 1), min_df=1, max_df=1.0, max_features=None, stop_words=None, norm='l2', smooth_idf=True, sublinear_tf=False)` | Base class for all estimators. |

---
[← nupyml.fairness](fairness.md) · [Home](../index.md) · [nupyml.feature_selection →](feature_selection.md)
