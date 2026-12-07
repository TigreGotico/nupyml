# nupyml.datasets
<!-- agent-hint
covers: public classes and functions of nupyml.datasets, with signatures
source: nupyml/datasets.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

1 classes and 12 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `Bunch` | class | `(...)` | A dict whose keys are also attributes. |
| `load_breast_cancer` | function | `(return_X_y=False)` | 569 tumours, 30 features, malignant/benign. |
| `load_diabetes` | function | `(return_X_y=False)` | 442 patients, 10 baseline features, disease progression target. |
| `load_digits` | function | `(return_X_y=False)` | 1797 8x8 handwritten digit images, 10 classes. |
| `load_iris` | function | `(return_X_y=False)` | 150 iris flowers, 4 measurements, 3 species. |
| `load_linnerud` | function | `(return_X_y=False)` | 20 athletes: exercise measurements and physiological targets. |
| `load_wine` | function | `(return_X_y=False)` | 178 wines, 13 chemical measurements, 3 cultivars. |
| `make_blobs` | function | `(n_samples=100, n_features=2, centers=3, cluster_std=1.0, center_box=(-10.0, 10.0), random_state=None)` |  |
| `make_circles` | function | `(n_samples=100, noise=None, factor=0.8, random_state=None)` |  |
| `make_classification` | function | `(n_samples=100, n_features=20, n_informative=2, n_classes=2, class_sep=1.0, random_state=None)` |  |
| `make_moons` | function | `(n_samples=100, noise=None, random_state=None)` |  |
| `make_regression` | function | `(n_samples=100, n_features=10, n_informative=5, noise=0.0, coef=False, random_state=None)` |  |
| `make_spiral` | function | `(n_samples=100, n_arms=2, noise=0.1, random_state=None)` |  |

---
[← nupyml.cross_decomposition](cross_decomposition.md) · [Home](../index.md) · [nupyml.decomposition →](decomposition.md)
