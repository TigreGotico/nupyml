# nupyml.naive_bayes
<!-- agent-hint
covers: public classes and functions of nupyml.naive_bayes, with signatures
source: nupyml/naive_bayes/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BernoulliNB` | class | `(alpha=1.0, binarize=0.0)` | Naive Bayes for binary features: presence/absence, not counts. |
| `CategoricalNB` | class | `(alpha=1.0, min_categories=None)` | Naive Bayes for categorical features: each feature has its own |
| `ComplementNB` | class | `(alpha=1.0)` | Multinomial NB corrected for imbalanced classes. |
| `GaussianNB` | class | `(var_smoothing=1e-09)` | Naive Bayes for continuous features. |
| `MultinomialNB` | class | `(alpha=1.0)` | Naive Bayes for count features. The classic text classifier. |

---
[← nupyml.multilabel](multilabel.md) · [Home](../index.md) · [nupyml.neighbors →](neighbors.md)
