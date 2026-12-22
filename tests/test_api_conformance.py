import numpy as np
import pytest
from scipy import sparse

from nupyml.utils.estimator_checks import (_make_data, check_estimator,
                                           check_init_does_not_modify_params)
from nupyml.base import BaseEstimator, clone

from nupyml.linear_model import LogisticRegression, Ridge
from nupyml.decomposition import PCA
from nupyml.preprocessing import StandardScaler, PolynomialFeatures, KBinsDiscretizer
from nupyml.feature_selection import SelectKBest, f_classif
from nupyml.datasets import load_iris
from nupyml.text import SpellCorrector
from nupyml.timeseries import SPOT, Croston, CrostonSBA, CrostonTSB


def test_check_estimator_catches_a_broken_estimator():
    class BadEstimator(BaseEstimator):
        def __init__(self, alpha=1.0):
            self.alpha = float(alpha) * 2      # mutating a param in __init__
        def fit(self, X, y):
            return self

    with pytest.raises(AssertionError, match="__init__ changed parameter"):
        check_estimator(BadEstimator())


def test_check_estimator_catches_fit_not_returning_self():
    class NoSelf(BaseEstimator):
        def __init__(self, a=1):
            self.a = a
        def fit(self, X, y):
            self.coef_ = 1
            return None

    with pytest.raises(AssertionError, match="must return self"):
        check_estimator(NoSelf())


def test_check_estimator_generate_only():
    pairs = check_estimator(Ridge(), generate_only=True)
    assert len(pairs) > 5
    assert all(callable(check) for _, check in pairs)


# ---------------------------------------------------------------------------
# gaps of nupyml#45
# ---------------------------------------------------------------------------

def test_check_estimator_gives_y_to_a_fit_with_a_y_default():
    """A search class has ``fit(X, y=None)`` and needs ``y``."""
    from nupyml.model_selection import GridSearchCV
    check_estimator(GridSearchCV(LogisticRegression(), {"C": [0.1, 1.0]}))


def test_init_check_reports_an_init_that_raises_for_a_value_set_params_accepts():
    class Validating(BaseEstimator):
        def __init__(self, alpha=1.0):
            if alpha > 1.0:
                raise ValueError("alpha must be at most 1")
            self.alpha = alpha

        def fit(self, X, y=None):
            return self

    assert Validating().set_params(alpha=1.5).alpha == 1.5
    with pytest.raises(AssertionError, match="raised ValueError for alpha=1.5"):
        check_init_does_not_modify_params("Validating", Validating())


def test_init_check_catches_an_init_that_converts_a_nested_list():
    class Converting(BaseEstimator):
        def __init__(self, L):
            self.L = np.asarray(L)

        def fit(self, X, y=None):
            return self

    with pytest.raises(AssertionError, match="nested list"):
        check_init_does_not_modify_params("Converting", Converting(np.eye(2)))


# ---------------------------------------------------------------------------
# feature names
# ---------------------------------------------------------------------------

pd = pytest.importorskip("pandas", reason="pandas is an optional integration")


@pytest.fixture
def iris_df():
    d = load_iris()
    cols = [c.split(" (")[0].replace(" ", "_") for c in d.feature_names]
    return pd.DataFrame(d.data, columns=cols), d.target


def test_feature_names_in_recorded_from_dataframe(iris_df):
    df, y = iris_df
    est = StandardScaler().fit(df)
    assert list(est.feature_names_in_) == list(df.columns)


def test_no_feature_names_for_plain_numpy(iris_df):
    df, y = iris_df
    est = StandardScaler().fit(df.to_numpy())
    assert not hasattr(est, "feature_names_in_")


def test_feature_name_mismatch_raises(iris_df):
    df, y = iris_df
    est = StandardScaler().fit(df)
    renamed = df.rename(columns={df.columns[0]: "something_else"})
    with pytest.raises(ValueError, match="feature names should match"):
        est.transform(renamed)


def test_get_feature_names_out_passthrough(iris_df):
    df, y = iris_df
    est = StandardScaler().fit(df)
    assert list(est.get_feature_names_out()) == list(df.columns)


def test_get_feature_names_out_for_dimensionality_change(iris_df):
    df, y = iris_df
    pca = PCA(n_components=2).fit(df)
    names = pca.get_feature_names_out()
    assert len(names) == 2
    assert list(names) == ["pca0", "pca1"]


def test_get_feature_names_out_for_selector(iris_df):
    df, y = iris_df
    kb = SelectKBest(f_classif, k=2).fit(df, y)
    names = list(kb.get_feature_names_out())
    # a selector drops columns; it must not rename the survivors
    assert len(names) == 2
    assert set(names) <= set(df.columns)


def test_polynomial_features_reports_expanded_width(iris_df):
    df, y = iris_df
    poly = PolynomialFeatures(degree=2).fit(df)
    assert len(poly.get_feature_names_out()) == poly.transform(df).shape[1]


# ---------------------------------------------------------------------------
# set_output
# ---------------------------------------------------------------------------

def test_set_output_pandas(iris_df):
    df, y = iris_df
    out = StandardScaler().set_output(transform="pandas").fit_transform(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert out.index.equals(df.index)


def test_set_output_default_is_numpy(iris_df):
    df, y = iris_df
    out = StandardScaler().fit_transform(df)
    assert isinstance(out, np.ndarray)


def test_set_output_returns_self_and_is_chainable(iris_df):
    df, y = iris_df
    est = StandardScaler()
    assert est.set_output(transform="pandas") is est


def test_set_output_rejects_unknown_mode():
    with pytest.raises(ValueError, match="'default' or 'pandas'"):
        StandardScaler().set_output(transform="polars")


def test_set_output_uses_generated_names(iris_df):
    df, y = iris_df
    out = PCA(n_components=2).set_output(transform="pandas").fit(df).transform(df)
    assert list(out.columns) == ["pca0", "pca1"]


def test_set_output_on_selector_keeps_original_names(iris_df):
    df, y = iris_df
    kb = SelectKBest(f_classif, k=2).set_output(transform="pandas").fit(df, y)
    out = kb.transform(df)
    assert set(out.columns) <= set(df.columns)
    assert out.shape[1] == 2


def test_pipeline_with_dataframe(iris_df):
    from nupyml.pipeline import make_pipeline
    df, y = iris_df
    pipe = make_pipeline(StandardScaler(), PCA(n_components=2),
                         LogisticRegression()).fit(df, y)
    assert pipe.score(df, y) > 0.8


# ---------------------------------------------------------------------------
# HTML repr
# ---------------------------------------------------------------------------

def test_repr_html_contains_class_and_params():
    html = Ridge(alpha=2.5)._repr_html_()
    assert "Ridge" in html
    assert "alpha" in html and "2.5" in html
    assert html.startswith("<div") and html.endswith("</div>")


def test_repr_html_shows_fitted_state():
    X, y = load_iris(return_X_y=True)
    assert "not fitted" in Ridge()._repr_html_()
    assert "fitted" in Ridge().fit(X, y)._repr_html_()
    assert "not fitted" not in Ridge().fit(X, y)._repr_html_()


def test_repr_html_escapes_parameter_values():
    est = KBinsDiscretizer(strategy="<script>")
    html = est._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def _required_argument_class(store):
    class Estimator(BaseEstimator):
        def __init__(self, items):
            store(self, items)

        def fit(self, X, y=None):
            return self

    return Estimator


def _copy(self, items):
    self.items = list(items)


def _replace(self, items):
    self.items = [1, 2]


def _rename(self, items):
    self.stored = items


def _keep(self, items):
    self.items = items


@pytest.mark.parametrize("store", [_copy, _replace, _rename])
def test_init_check_catches_a_changed_required_argument(store):
    cls = _required_argument_class(store)
    estimator = cls.__new__(cls)
    estimator.items = [1, 2]
    estimator.stored = [1, 2]
    with pytest.raises(AssertionError):
        check_init_does_not_modify_params("Estimator", estimator)


def test_init_check_accepts_a_stored_required_argument():
    cls = _required_argument_class(_keep)
    check_init_does_not_modify_params("Estimator", cls([1, 2]))


def _broken(*args, **kwargs):
    raise ZeroDivisionError


@pytest.mark.parametrize("cls,method", [(CrostonSBA, "forecast"), (CrostonTSB, "forecast"),
                                        (Croston, "forecast"), (SPOT, "predict")])
def test_a_series_estimator_with_a_broken_method_fails_the_check(monkeypatch, cls, method):
    monkeypatch.setattr(cls, method, _broken)
    with pytest.raises(ZeroDivisionError):
        check_estimator(cls())


@pytest.mark.parametrize("cls", [CrostonSBA, CrostonTSB])
def test_forecast_is_predict(cls):
    assert cls.forecast is cls.predict


def test_a_series_estimator_with_no_forecast_must_give_one_row_for_each_value():
    class Short(BaseEstimator):
        _estimator_tags = {"input": "series"}

        def fit(self, y):
            self.n_ = len(y)
            return self

        def predict(self, y):
            return np.zeros(min(self.n_, 3))

    with pytest.raises(AssertionError, match="predict returned 3 rows"):
        check_estimator(Short())


def test_fit_gets_a_keyword_only_y():
    class KeywordY(BaseEstimator):
        def fit(self, X, *, y=None):
            assert y is not None
            self.n_ = len(X)
            return self

    assert check_estimator(KeywordY())


def test_fit_gets_y_by_name_behind_another_parameter():
    seen = set()

    class Weighted(BaseEstimator):
        def fit(self, X, sample_weight=None, y=None):
            seen.add((sample_weight is None, y is None))
            self.n_ = len(X)
            return self

    check_estimator(Weighted())
    assert seen == {(True, False)}


# each test below holds one rule of the harness; a harness without the rule passes it


def test_init_check_reports_an_init_that_raises_for_a_nested_list():
    class Shaped(BaseEstimator):
        def __init__(self, table):
            table.shape
            self.table = table

        def fit(self, X, y=None):
            return self

    with pytest.raises(AssertionError, match="nested list"):
        check_init_does_not_modify_params("Shaped", Shaped(np.eye(2)))


def test_a_forecaster_must_raise_before_fit():
    class Eager(BaseEstimator):
        _estimator_tags = {"input": "series"}

        def fit(self, y):
            self.n_ = len(y)
            return self

        def forecast(self, steps):
            return np.zeros(steps)

    with pytest.raises(AssertionError, match="predict before fit must raise"):
        check_estimator(Eager())


def test_the_rows_of_a_sparse_transform_are_compared():
    class Short(BaseEstimator):
        def fit(self, X, y=None):
            self.n_ = len(X)
            return self

        def transform(self, X):
            return sparse.csr_array((len(X) - 1, 2))

    with pytest.raises(AssertionError, match="transform changed the number of rows"):
        check_estimator(Short())


def test_spell_corrector_fit_forgets_the_counts_of_an_earlier_fit():
    corrector = SpellCorrector().fit(["aa aa"]).fit(["bb"])
    assert corrector.freq_ == {"bb": 1}


@pytest.mark.parametrize("cls", [Croston, CrostonSBA, CrostonTSB])
def test_the_croston_classes_get_a_demand_series_with_zeros(cls):
    y, _ = _make_data(cls())
    assert np.mean(y == 0) > 0.5 and np.all(y >= 0)
