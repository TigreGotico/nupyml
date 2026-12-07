# Data preparation
<!-- agent-hint
covers: the preprocessing, feature_extraction, impute, feature_selection and datasets packages
source: nupyml/preprocessing/, nupyml/feature_extraction/, nupyml/impute/, nupyml/feature_selection/, nupyml/datasets.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: evaluation-and-tuning.md
-->

These packages turn raw data into model input. Transformers follow the same `fit` and `transform` contract as estimators, so they fit into a `Pipeline`.

## Example

```python
import numpy as np
from nupyml.impute import SimpleImputer
from nupyml.preprocessing import StandardScaler

X = np.array([[1.0, 2.0], [np.nan, 4.0], [3.0, 6.0]])
X_filled = SimpleImputer(strategy="mean").fit_transform(X)
print(X_filled)
print(StandardScaler().fit_transform(X_filled).round(3))
# [[1. 2.]
#  [2. 4.]
#  [3. 6.]]
# [[-1.225 -1.225]
#  [ 0.     0.   ]
#  [ 1.225  1.225]]
```

## Classes

| Package | Classes and functions |
| :--- | :--- |
| `preprocessing` | `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `Normalizer`, `LabelEncoder`, `LabelBinarizer`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, `PolynomialFeatures`, `KBinsDiscretizer`, `Binarizer`, `PowerTransformer`, `QuantileTransformer`, `FunctionTransformer` |
| `feature_extraction` | `CountVectorizer`, `TfidfVectorizer` (sparse), `HashingVectorizer`, `DictVectorizer`, `FeatureHasher`, `DeepFeatureSynthesis` |
| `impute` | `SimpleImputer`, `KNNImputer`, `IterativeImputer`, `MissingIndicator` |
| `feature_selection` | `SelectKBest`, `SelectPercentile`, `SelectFpr`, `VarianceThreshold`, `RFE`, `RFECV`, `SelectFromModel`, `SequentialFeatureSelector`, `f_classif`, `f_regression`, `chi2`, `mutual_info_classif`, `mutual_info_regression` |
| `datasets` | `make_moons`, `make_blobs`, `make_circles`, `make_classification`, `make_regression`, `make_spiral`, and the bundled `load_iris`, `load_wine`, `load_breast_cancer`, `load_digits`, `load_diabetes`, `load_linnerud` |

The advanced selectors `Boruta`, `mrmr`, `relieff` and `StabilitySelection` are also in `feature_selection`. [Encoders and feature engineering](encoders.md) covers the encoders that bound target leakage.

`StandardScaler` and `MinMaxScaler` have `partial_fit`.

## Optional pandas integration

pandas is never required. When pandas is installed, transformers record `feature_names_in_`, check column names at `transform` time and can return a data frame. The call is `StandardScaler().set_output(transform="pandas").fit_transform(df)`.

---
[← Decomposition, manifolds and covariance](decomposition-and-manifolds.md) · [Home](../index.md) · [Evaluation, metrics and tuning →](evaluation-and-tuning.md)
