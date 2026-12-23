# nupyml.naive_bayes
<!-- agent-hint
covers: public classes and functions of nupyml.naive_bayes, with signatures
source: nupyml/naive_bayes/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

7 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AODE` | class | `(alpha=1.0, min_parent_count=30, n_bins=5, max_categories=100)` | Averaged one-dependence estimators (Webb, Boughton and Wang, 2005). |
| `BernoulliNB` | class | `(alpha=1.0, binarize=0.0)` | Naive Bayes for binary features: presence/absence, not counts. |
| `CategoricalNB` | class | `(alpha=1.0, min_categories=None)` | Naive Bayes for categorical features: each feature has its own |
| `ComplementNB` | class | `(alpha=1.0)` | Multinomial NB corrected for imbalanced classes. |
| `GaussianNB` | class | `(var_smoothing=1e-09)` | Naive Bayes for continuous features. |
| `MultinomialNB` | class | `(alpha=1.0)` | Naive Bayes for count features. The classic text classifier. |
| `TreeAugmentedNB` | class | `(smoothing=5.0, n_bins=5, max_categories=100)` | Tree-augmented naive Bayes (Friedman, Geiger and Goldszmidt, 1997). |

---
[← nupyml.multilabel](multilabel.md) · [Home](../index.md) · [nupyml.neighbors →](neighbors.md)
