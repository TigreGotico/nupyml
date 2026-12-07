# nupyml.multilabel
<!-- agent-hint
covers: public classes and functions of nupyml.multilabel, with signatures
source: nupyml/multilabel/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BinaryRelevance` | class | `(estimator=None)` | One independent binary classifier per label -- the baseline. |
| `ClassifierChain` | class | `(estimator=None, order=None, random_state=None)` | A chain of classifiers, each fed the previous labels' predictions. |
| `LabelPowerset` | class | `(estimator=None)` | Turn each observed label-SET into a single class; do ordinary multiclass. |
| `MLkNN` | class | `(k=10, smoothing=1.0)` | Multi-label k-nearest-neighbours with a Bayesian decision per label. |
| `RAkEL` | class | `(estimator=None, labelset_size=3, n_models=10, threshold=0.5, random_state=None)` | RAndom k-labELsets: an ensemble of small label-powersets that vote. |

---
[← nupyml.multiclass](multiclass.md) · [Home](../index.md) · [nupyml.naive_bayes →](naive_bayes.md)
