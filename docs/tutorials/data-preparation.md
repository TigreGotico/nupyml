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

## Terms of a text

`CountVectorizer`, `TfidfVectorizer` and `HashingVectorizer` turn each document into terms. `analyzer` and `ngram_range` have the meaning that scikit-learn gives them.

| `analyzer` | Terms |
| :--- | :--- |
| `"word"` | The matches of `token_pattern`. An n-gram is n words in a row |
| `"char"` | Each run of n characters, spaces included. Two or more spaces in a row count as one |
| `"char_wb"` | Runs of n characters inside one word, with a space added at each end of the word |
| a callable | The list that the callable returns for the document. `ngram_range`, `lowercase`, `token_pattern` and `stop_words` have no effect |

```python
from nupyml.feature_extraction import CountVectorizer

vectorizer = CountVectorizer(analyzer="char_wb", ngram_range=(3, 3)).fit(["Luz on"])
print(vectorizer.get_feature_names_out().tolist())
# [' lu', ' on', 'luz', 'on ', 'uz ']
```

`"char_wb"` helps with short texts and with languages that have many word forms, because two forms of a word share terms.

The word of `HashingVectorizer` is a run of characters with no space in it, so `"off!"` and `"off"` are two words. `norm` divides each row by its `"l1"` or `"l2"` norm, and the default `None` leaves the counts. The hash of a term is BLAKE2b, so a term has the same column in each process.

These arguments give the defaults of the `HashingVectorizer` of scikit-learn:

```python
from nupyml.feature_extraction import HashingVectorizer

vectorizer = HashingVectorizer(n_features=2 ** 20, norm="l2", token_pattern=r"(?u)\b\w\w+\b")
print(abs(vectorizer.transform(["Turn off a light, turn on a lamp!"])).data.round(3))
# [0.354 0.354 0.707 0.354 0.354]
```

The terms, the counts and the norms are then equal. The column and the sign of a term are not, because scikit-learn uses MurmurHash3. A model that was trained on the columns of one library cannot read the columns of the other.

Each vectorizer takes a list, an array or a `Series` of documents. One string raises `ValueError`, so write `predict(["turn on"])` for one text.

`stop_words` of `CountVectorizer` and `TfidfVectorizer` is a list or a set of words. nupyml has no built-in list, so `stop_words="english"` raises `ValueError`.

`max_features` keeps the terms with the largest total count. With `binary=True` it counts the documents that have the term, as scikit-learn does. Of equal terms, the first in alphabetical order stays. The choice of scikit-learn between equal terms depends on its sort, so the two vocabularies can then differ.

When no term is left, the matrix has 0 columns. scikit-learn raises `ValueError`.

`DictVectorizer(sparse=True)` gives a `csr_array`. The default is a dense array.

`nupyml.save` stores a vectorizer with a named `analyzer`. It refuses a callable that is not one of the [functions that a file can name](../13-save-load.md#functions-that-a-file-can-name).

## Optional pandas integration

pandas is never required. When pandas is installed, transformers record `feature_names_in_`, check column names at `transform` time and can return a data frame. The call is `StandardScaler().set_output(transform="pandas").fit_transform(df)`.

---
[← Decomposition, manifolds and covariance](decomposition-and-manifolds.md) · [Home](../index.md) · [Evaluation, metrics and tuning →](evaluation-and-tuning.md)
