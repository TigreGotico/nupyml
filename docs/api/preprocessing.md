# nupyml.preprocessing
<!-- agent-hint
covers: public classes and functions of nupyml.preprocessing, with signatures
source: nupyml/preprocessing/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

16 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `Binarizer` | class | `(threshold=0.0)` |  |
| `FunctionTransformer` | class | `(func=None, inverse_func=None)` | Wrap an arbitrary function into the transformer contract. |
| `KBinsDiscretizer` | class | `(n_bins=5, strategy='quantile')` |  |
| `LabelBinarizer` | class | `()` |  |
| `LabelEncoder` | class | `()` |  |
| `MaxAbsScaler` | class | `()` |  |
| `MinMaxScaler` | class | `(feature_range=(0, 1))` |  |
| `Normalizer` | class | `(norm='l2')` |  |
| `OneHotEncoder` | class | `(handle_unknown='error')` |  |
| `OrdinalEncoder` | class | `()` |  |
| `PolynomialFeatures` | class | `(degree=2, interaction_only=False, include_bias=True)` |  |
| `PowerTransformer` | class | `(method='yeo-johnson', standardize=True)` | Make skewed data more GAUSSIAN, by learning a power to apply. |
| `QuantileTransformer` | class | `(n_quantiles=1000, output_distribution='uniform')` | Force any distribution into uniform or Gaussian, by rank. |
| `RobustScaler` | class | `(quantile_range=(25.0, 75.0))` |  |
| `StandardScaler` | class | `(with_mean=True, with_std=True)` |  |
| `TargetEncoder` | class | `(smoothing=10.0)` | Encode a category by the mean target within it, smoothed toward the prior. |

---
[← nupyml.pipeline](pipeline.md) · [Home](../index.md) · [nupyml.random_projection →](random_projection.md)
