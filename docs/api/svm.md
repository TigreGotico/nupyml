# nupyml.svm
<!-- agent-hint
covers: public classes and functions of nupyml.svm, with signatures
source: nupyml/svm/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

5 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `LinearSVC` | class | `(C=1.0, max_iter=1000, tol=0.0001, random_state=None)` | Linear SVM with the hinge loss, one-vs-rest for multiclass. |
| `NuSVC` | class | `(nu=0.5, kernel='rbf', gamma='scale', degree=3, coef0=0.0, tol=0.001, probability=False, max_iter=1000000, random_state=None)` | SVC parameterized by nu: an upper bound on the training-error fraction |
| `NuSVR` | class | `(nu=0.5, C=1.0, kernel='rbf', gamma='scale', degree=3, coef0=0.0, max_iter=1000000, tol=0.001)` | SVR where nu bounds the fraction of support vectors. |
| `SVC` | class | `(C=1.0, kernel='rbf', gamma='scale', degree=3, coef0=0.0, tol=0.001, probability=False, max_iter=-1, random_state=None)` | Kernel SVM classifier (one-vs-one for multiclass). |
| `SVR` | class | `(C=1.0, epsilon=0.1, kernel='rbf', gamma='scale', degree=3, coef0=0.0, max_iter=2000)` | Epsilon-SVR. |

---
[← nupyml.survival](survival.md) · [Home](../index.md) · [nupyml.tensor →](tensor.md)
