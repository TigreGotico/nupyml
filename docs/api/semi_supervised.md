# nupyml.semi_supervised
<!-- agent-hint
covers: public classes and functions of nupyml.semi_supervised, with signatures
source: nupyml/semi_supervised/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 4 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `CoTraining` | class | `(estimator=None, n_iter=20, top_k=5, random_state=None)` | Two classifiers on two feature VIEWS teach each other (Blum & Mitchell, 1998). |
| `LabelPropagation` | class | `(kernel='rbf', gamma=20.0, n_neighbors=7, alpha=None, max_iter=1000, tol=0.001)` | Hard clamping on labeled points, row-normalized transition matrix. |
| `LabelSpreading` | class | `(kernel='rbf', gamma=20.0, n_neighbors=7, alpha=0.2, max_iter=30, tol=0.001)` | Soft clamping with the symmetric normalized Laplacian. |
| `PUClassifier` | class | `(estimator=None, calibration_fraction=0.3, random_state=None, pos_label=1)` | Positive-Unlabeled learning by the Elkan-Noto method (2008). |
| `SelfTrainingClassifier` | class | `(estimator, threshold=0.75, criterion='threshold', k_best=10, max_iter=10)` | Iteratively pseudo-label the most confident unlabeled points. |
| `TriTraining` | class | `(estimator=None, n_iter=10, random_state=None)` | Three classifiers; two agreeing teach the third (Zhou & Li, 2005). |
| `confident_joint` | function | `(y, proba)` | Count rows by given label (row) and confident class (column). |
| `find_label_issues` | function | `(y, proba, method='confident_joint')` | Mark the rows whose given label is probably wrong. |
| `label_noise_joint` | function | `(y, proba)` | Estimate the joint distribution of given and true labels. |
| `label_quality_margin` | function | `(y, proba)` | The probability of the given label minus the largest other probability. |

---
[← nupyml.search](search.md) · [Home](../index.md) · [nupyml.sequence →](sequence.md)
