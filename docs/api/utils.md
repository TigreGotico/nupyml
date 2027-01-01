# nupyml.utils
<!-- agent-hint
covers: public classes and functions of nupyml.utils, with signatures
source: nupyml/utils/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `check_X_y` | function | `(X, y, dtype=<class 'numpy.float64'>, accept_sparse=False, y_numeric=False, force_all_finite=True, multi_output=False)` | Validate ``X`` and ``y``. |
| `check_array` | function | `(X, dtype=<class 'numpy.float64'>, accept_sparse=False, ensure_2d=True, allow_nd=False, copy=False, force_all_finite=True)` | Input validation on an array-like. |
| `check_consistent_length` | function | `(*arrays)` |  |
| `check_labels` | function | `(y, unlabeled=None, array=None)` | ``y`` as an array; refuse a missing value and a mix of kinds. |
| `check_random_state` | function | `(seed)` | Turn seed into a ``np.random.RandomState`` instance. |
| `column_or_1d` | function | `(y)` |  |
| `num_samples` | function | `(X)` | Number of rows of ``X``. ``len`` refuses a sparse matrix. |
| `sigmoid` | function | `(x)` |  |
| `softmax` | function | `(x, axis=-1)` |  |
| `unique_labels` | function | `(*ys)` |  |

---
[← nupyml.tsclass](tsclass.md) · [Home](../index.md)
