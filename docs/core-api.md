# Core API & Data

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.autograd` — tested in `test/test_autograd.py`

- `Tensor` — An ndarray that remembers how it was computed.
- `no_grad` — Run a block without recording a graph.
- `is_grad_enabled` — see `autograd.is_grad_enabled` docstring for parameters and behaviour.
- `functional` — see `autograd.functional` docstring for parameters and behaviour.
- `gradcheck` — Check analytic gradients of ``fn(*inputs)`` against central differences.

## `nupyml.base`

- `BaseEstimator` — Base class for all estimators.
- `clone` — Return an unfitted copy of ``estimator`` with the same parameters.
- `is_fitted` — see `base.is_fitted` docstring for parameters and behaviour.
- `check_is_fitted` — see `base.check_is_fitted` docstring for parameters and behaviour.
- `ClassifierMixin` — see `base.ClassifierMixin` docstring for parameters and behaviour.
- `RegressorMixin` — see `base.RegressorMixin` docstring for parameters and behaviour.
- `TransformerMixin` — see `base.TransformerMixin` docstring for parameters and behaviour.
- `ClusterMixin` — see `base.ClusterMixin` docstring for parameters and behaviour.
- `DensityMixin` — see `base.DensityMixin` docstring for parameters and behaviour.
- `get_params` — see `base.get_params` docstring for parameters and behaviour.
- `set_params` — see `base.set_params` docstring for parameters and behaviour.
- `get_feature_names_out` — Default: a transformer keeps one output column per input column.
- `score` — see `base.score` docstring for parameters and behaviour.
- `set_output` — see `base.set_output` docstring for parameters and behaviour.
- `fit_transform` — see `base.fit_transform` docstring for parameters and behaviour.
- `wrapper` — see `base.wrapper` docstring for parameters and behaviour.
- `fit_predict` — see `base.fit_predict` docstring for parameters and behaviour.

## `nupyml.datasets`

- `Bunch` — A dict whose keys are also attributes.
- `load_iris` — 150 iris flowers, 4 measurements, 3 species.
- `load_wine` — 178 wines, 13 chemical measurements, 3 cultivars.
- `load_breast_cancer` — 569 tumours, 30 features, malignant/benign.
- `load_digits` — 1797 8x8 handwritten digit images, 10 classes.
- `load_diabetes` — 442 patients, 10 baseline features, disease progression target.
- `load_linnerud` — 20 athletes: exercise measurements and physiological targets.
- `make_blobs` — see `datasets.make_blobs` docstring for parameters and behaviour.
- `make_moons` — see `datasets.make_moons` docstring for parameters and behaviour.
- `make_circles` — see `datasets.make_circles` docstring for parameters and behaviour.
- `make_classification` — see `datasets.make_classification` docstring for parameters and behaviour.
- `make_regression` — see `datasets.make_regression` docstring for parameters and behaviour.
- `make_spiral` — see `datasets.make_spiral` docstring for parameters and behaviour.

## `nupyml.utils` — tested in `test/test_base.py`

- `check_random_state` — Turn seed into a ``np.random.RandomState`` instance.
- `check_array` — Input validation on an array-like.
- `check_X_y` — see `utils.check_X_y` docstring for parameters and behaviour.
- `column_or_1d` — see `utils.column_or_1d` docstring for parameters and behaviour.
- `check_consistent_length` — see `utils.check_consistent_length` docstring for parameters and behaviour.
- `unique_labels` — see `utils.unique_labels` docstring for parameters and behaviour.
- `softmax` — see `utils.softmax` docstring for parameters and behaviour.
- `sigmoid` — see `utils.sigmoid` docstring for parameters and behaviour.

_Total public names on this page: 43._
