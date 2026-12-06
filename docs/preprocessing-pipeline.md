# Preprocessing & Pipelines

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.preprocessing` — tested in `test/test_base.py`

- `StandardScaler` — see `preprocessing.StandardScaler` docstring for parameters and behaviour.
- `MinMaxScaler` — see `preprocessing.MinMaxScaler` docstring for parameters and behaviour.
- `MaxAbsScaler` — see `preprocessing.MaxAbsScaler` docstring for parameters and behaviour.
- `RobustScaler` — see `preprocessing.RobustScaler` docstring for parameters and behaviour.
- `Normalizer` — see `preprocessing.Normalizer` docstring for parameters and behaviour.
- `LabelEncoder` — see `preprocessing.LabelEncoder` docstring for parameters and behaviour.
- `LabelBinarizer` — see `preprocessing.LabelBinarizer` docstring for parameters and behaviour.
- `OneHotEncoder` — see `preprocessing.OneHotEncoder` docstring for parameters and behaviour.
- `OrdinalEncoder` — see `preprocessing.OrdinalEncoder` docstring for parameters and behaviour.
- `PolynomialFeatures` — see `preprocessing.PolynomialFeatures` docstring for parameters and behaviour.
- `Binarizer` — see `preprocessing.Binarizer` docstring for parameters and behaviour.
- `KBinsDiscretizer` — see `preprocessing.KBinsDiscretizer` docstring for parameters and behaviour.
- `PowerTransformer` — Make skewed data more GAUSSIAN, by learning a power to apply.
- `QuantileTransformer` — Force any distribution into uniform or Gaussian, by rank.
- `TargetEncoder` — Encode a category by the mean target within it, smoothed toward the prior.
- `FunctionTransformer` — Wrap an arbitrary function into the transformer contract.
- `fit` — see `preprocessing.fit` docstring for parameters and behaviour.
- `partial_fit` — Update mean/variance from a new chunk (Welford-style).
- `transform` — see `preprocessing.transform` docstring for parameters and behaviour.
- `inverse_transform` — see `preprocessing.inverse_transform` docstring for parameters and behaviour.
- `fit_transform` — see `preprocessing.fit_transform` docstring for parameters and behaviour.

## `nupyml.pipeline` — tested in `test/test_pipeline_text.py`

- `Pipeline` — see `pipeline.Pipeline` docstring for parameters and behaviour.
- `make_pipeline` — see `pipeline.make_pipeline` docstring for parameters and behaviour.
- `FeatureUnion` — see `pipeline.FeatureUnion` docstring for parameters and behaviour.
- `ColumnTransformer` — Apply transformers to column subsets: [(name, transformer, columns)].
- `named_steps` — see `pipeline.named_steps` docstring for parameters and behaviour.
- `get_params` — see `pipeline.get_params` docstring for parameters and behaviour.
- `set_params` — see `pipeline.set_params` docstring for parameters and behaviour.
- `fit` — see `pipeline.fit` docstring for parameters and behaviour.
- `predict` — see `pipeline.predict` docstring for parameters and behaviour.
- `predict_proba` — see `pipeline.predict_proba` docstring for parameters and behaviour.
- `decision_function` — see `pipeline.decision_function` docstring for parameters and behaviour.
- `transform` — see `pipeline.transform` docstring for parameters and behaviour.
- `fit_transform` — see `pipeline.fit_transform` docstring for parameters and behaviour.
- `score` — see `pipeline.score` docstring for parameters and behaviour.

## `nupyml.impute` — tested in `test/test_impute_featsel.py`

- `SimpleImputer` — see `impute.SimpleImputer` docstring for parameters and behaviour.
- `MissingIndicator` — see `impute.MissingIndicator` docstring for parameters and behaviour.
- `KNNImputer` — Impute from the k nearest neighbors under nan-euclidean distance.
- `IterativeImputer` — Round-robin regression imputation (MICE-style, ridge by default).
- `fit` — see `impute.fit` docstring for parameters and behaviour.
- `transform` — see `impute.transform` docstring for parameters and behaviour.
- `fit_transform` — see `impute.fit_transform` docstring for parameters and behaviour.

## `nupyml.encoders` — tested in `test/test_encoders_selection.py`

- `WOEEncoder` — Weight of Evidence: encode a category by its log-odds against the base.
- `JamesSteinEncoder` — Shrink each category's target mean toward the global mean, by reliability.
- `MEstimateEncoder` — Target mean shrunk toward the prior by a single smoothing count.
- `LeaveOneOutEncoder` — Encode each row with its category mean computed WITHOUT that row.
- `BinaryEncoder` — Represent a category by the BINARY DIGITS of its ordinal id.
- `CountEncoder` — Replace each category by how OFTEN it occurs. Target-free, one column.
- `Winsorizer` — Clip extreme values to percentiles instead of dropping the rows.
- `RareLabelEncoder` — Fold infrequent categories into a single 'Rare' bucket.
- `CyclicalEncoder` — Encode a cyclical feature as (sin, cos) so its ends wrap around.
- `MDLPDiscretizer` — Let the TARGET choose the bin edges (Fayyad & Irani, 1993).
- `DateTimeFeatures` — Explode a timestamp into the calendar features a model can actually use.

## `nupyml.feature_extraction` — tested in `test/test_pipeline_text.py`

- `CountVectorizer` — see `feature_extraction.CountVectorizer` docstring for parameters and behaviour.
- `TfidfVectorizer` — see `feature_extraction.TfidfVectorizer` docstring for parameters and behaviour.
- `FeatureHasher` — The hashing trick: map features to columns by HASHING, no vocabulary.
- `DictVectorizer` — Turn dicts of features into a matrix, one-hot encoding string values.
- `HashingVectorizer` — Text vectorization by hashing tokens -- stateless CountVectorizer.
- `DeepFeatureSynthesis` — Generate per-group AGGREGATION features (featuretools-lite).
- `fit` — see `feature_extraction.fit` docstring for parameters and behaviour.
- `fit_transform` — see `feature_extraction.fit_transform` docstring for parameters and behaviour.
- `transform` — see `feature_extraction.transform` docstring for parameters and behaviour.
- `get_feature_names_out` — see `feature_extraction.get_feature_names_out` docstring for parameters and behaviour.

## `nupyml.feature_selection` — tested in `test/test_impute_featsel.py`

- `f_classif` — One-way ANOVA F-value per feature.
- `f_regression` — see `feature_selection.f_regression` docstring for parameters and behaviour.
- `chi2` — Chi-squared statistic between non-negative features and class labels.
- `mutual_info_classif` — see `feature_selection.mutual_info_classif` docstring for parameters and behaviour.
- `mutual_info_regression` — see `feature_selection.mutual_info_regression` docstring for parameters and behaviour.
- `VarianceThreshold` — see `feature_selection.VarianceThreshold` docstring for parameters and behaviour.
- `SelectKBest` — see `feature_selection.SelectKBest` docstring for parameters and behaviour.
- `SelectPercentile` — see `feature_selection.SelectPercentile` docstring for parameters and behaviour.
- `SelectFpr` — see `feature_selection.SelectFpr` docstring for parameters and behaviour.
- `SelectFromModel` — see `feature_selection.SelectFromModel` docstring for parameters and behaviour.
- `RFE` — see `feature_selection.RFE` docstring for parameters and behaviour.
- `RFECV` — see `feature_selection.RFECV` docstring for parameters and behaviour.
- `SequentialFeatureSelector` — see `feature_selection.SequentialFeatureSelector` docstring for parameters and behaviour.
- `Boruta` — All-RELEVANT selection: keep every feature that beats random noise.
- `mrmr` — Minimum Redundancy Maximum Relevance: pick informative, NON-redundant ones.
- `relieff` — ReliefF: score features by how well they separate NEAR MISSES from NEAR HITS.
- `StabilitySelection` — Keep only features selected CONSISTENTLY across many resamples.
- `get_feature_names_out` — A selector passes names through: it drops columns, never renames.
- `get_support` — see `feature_selection.get_support` docstring for parameters and behaviour.
- `transform` — see `feature_selection.transform` docstring for parameters and behaviour.
- `inverse_transform` — see `feature_selection.inverse_transform` docstring for parameters and behaviour.
- `fit` — see `feature_selection.fit` docstring for parameters and behaviour.
- `predict` — see `feature_selection.predict` docstring for parameters and behaviour.
- `score` — see `feature_selection.score` docstring for parameters and behaviour.

## `nupyml.kernel_approximation` — tested in `test/test_decomp_kernels.py`

- `RBFSampler` — Random Fourier features for the RBF kernel (Rahimi & Recht 2007).
- `SkewedChi2Sampler` — Random features for the skewed chi-squared kernel.
- `Nystroem` — Low-rank kernel approximation from a random subset of training points.
- `AdditiveChi2Sampler` — Deterministic sampling of the additive chi-squared kernel map.
- `fit` — see `kernel_approximation.fit` docstring for parameters and behaviour.
- `transform` — see `kernel_approximation.transform` docstring for parameters and behaviour.

## `nupyml.random_projection` — tested in `test/test_decomp_kernels.py`

- `johnson_lindenstrauss_min_dim` — Minimum dimension preserving pairwise distances within (1 +/- eps).
- `GaussianRandomProjection` — see `random_projection.GaussianRandomProjection` docstring for parameters and behaviour.
- `SparseRandomProjection` — Achlioptas/Li sparse projection: entries are 0 with probability 1-density.
- `fit` — see `random_projection.fit` docstring for parameters and behaviour.
- `transform` — see `random_projection.transform` docstring for parameters and behaviour.

## `nupyml.covariance` — tested in `test/test_decomp_kernels.py`

- `EmpiricalCovariance` — The plain sample covariance -- the baseline the others improve on.
- `LedoitWolf` — Shrinkage toward the identity, at the PROVABLY optimal intensity.
- `OAS` — Oracle Approximating Shrinkage: a shrinkage formula tuned for Gaussians.
- `GraphicalLasso` — A SPARSE precision matrix: learn the graph of direct relationships.
- `MinCovDet` — Minimum Covariance Determinant: fit the covariance to the CLEAN core.
- `ShrunkCovariance` — Blend the sample covariance with a scaled identity, at a FIXED intensity.

## `nupyml.cross_decomposition` — tested in `test/test_decomp_kernels.py`

- `PLSRegression` — Partial Least Squares: project X onto directions that predict Y.
- `CCA` — Canonical Correlation Analysis: the maximally CORRELATED directions.
- `PLSCanonical` — PLS in symmetric (canonical) mode -- both blocks treated as targets.

_Total public names on this page: 107._
