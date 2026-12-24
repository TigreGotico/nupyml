"""An iteration count below 1 is a ValueError at the start of ``fit``, or has a meaning."""
import functools
import inspect
import re

import numpy as np
import pytest

from nupyml.base import BaseEstimator
from nupyml.decomposition import SparsePCA
from nupyml.ensemble import EnsembleSelectionClassifier, EnsembleSelectionRegressor
from nupyml.evolutionary import NEAT, GeneExpressionProgramming
from nupyml.impute import IterativeImputer
from nupyml.linear_model import LogisticRegression, Ridge
from nupyml.mixture import BayesianGaussianMixture, GaussianMixture
from nupyml.nn import Adam
from nupyml.nn.gan import GAN
from nupyml.nn.rbm import BernoulliRBM
from nupyml.nonparametric import GAM, GAMClassifier
from nupyml.registry import all_estimators
from nupyml.rl import PPO, policy_iteration
from nupyml.semi_supervised import SelfTrainingClassifier
from nupyml.svm import LinearSVC
from nupyml.utils import _check_count
from nupyml.utils.estimator_checks import _fit, _make_data

from seeding_cases import RUN, cheap

COUNT = re.compile(r"max_iter|n_iter|n_init|n_steps|(n_)?generations|(n_)?epochs|cd_k|"
                   r"n_rounds|(n_)?iterations|episodes|n_trials|n_starts")

def _on(data):
    """Fit on ``data(X, y)`` of the table that check_estimator gives a classifier."""
    return lambda e: e.fit(*data(*_make_data(BaseEstimator())))


def _survival(X, y):
    return X, np.abs(X[:, 0]) + 0.1, (y > 0).astype(int)


# Estimators with a count whose data differ from the check data of their tags.
DATA = {
    **RUN,
    "causal.SyntheticControl": _on(lambda X, y: (X[:, 0], X[:, 1:])),
    "feature_selection.Boruta": _on(lambda X, y: (X, y % 2)),
    "image.MeanShiftSegmentation": lambda e: e.fit_predict(_make_data(BaseEstimator())[0]),
    "image.ViolaJones": _on(lambda X, y: (
        [np.kron(row.reshape(2, 2), np.ones((12, 12))) for row in X], y % 2)),
    "linear_model.MultiTaskElasticNet": _on(lambda X, y: (X, X[:, :2])),
    "linear_model.MultiTaskLasso": _on(lambda X, y: (X, X[:, :2])),
    "nonparametric.GAMClassifier": _on(lambda X, y: (X, y % 2)),
    "nonparametric.LOESS": _on(lambda X, y: (X[:, :1], X[:, 1])),
    "recommend.SLIM": lambda e: e.fit(
        _make_data(type("T", (BaseEstimator,), {"_estimator_tags": {"input": "triples"}})())[0]),
    "survival.AFT": _on(_survival),
    "survival.CoxPH": _on(_survival),
    "survival.WeibullAFT": _on(_survival),
}


CASES = [(name, cls, p) for name, cls in all_estimators()
         for p in inspect.signature(cls).parameters if COUNT.fullmatch(p)]


# What a caller does with a fitted model.
USES = ("predict", "predict_proba", "decision_function", "transform", "score_samples")


def _fitted(name, cls, count, value):
    """The estimator with ``count=value``, its attribute names before the fit, and the
    data of the fit. The error is the ValueError of a refused fit, or None."""
    arguments = {**cheap(name, cls), count: value}
    if "random_state" in cls._get_param_names():
        arguments["random_state"] = 0
    estimator = cls(**arguments)
    data = []
    for method in ("fit", "fit_predict", "fit_transform", "fit_resample"):
        if hasattr(estimator, method):
            def record(*args, _method=getattr(estimator, method), **kwargs):
                data.extend(args[:1])
                return _method(*args, **kwargs)
            setattr(estimator, method, functools.wraps(getattr(estimator, method))(record))
    before = sorted(vars(estimator))
    try:
        if name in DATA:
            DATA[name](estimator)
        else:
            _fit(estimator, *_make_data(estimator))
    except ValueError as error:
        return estimator, before, data, error
    return estimator, before, data, None


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name,cls,count", CASES, ids=[f"{n}-{p}" for n, _, p in CASES])
def test_a_count_of_zero_gives_a_model_or_is_refused_by_name(name, cls, count):
    estimator, before, data, error = _fitted(name, cls, count, 0)
    if error is not None:
        assert count in str(error)
        assert sorted(vars(estimator)) == before
        return
    # a search that ran no step has no best result
    assert not [k for k, v in vars(estimator).items() if k.startswith("best") and v is None]
    for k, v in vars(estimator).items():
        if k not in before and isinstance(v, np.ndarray) and v.dtype.kind == "f":
            assert v.size and not np.isnan(v).any(), k
    for method in USES:
        if not (data and hasattr(estimator, method)):
            continue
        try:
            getattr(estimator, method)(data[0])
        except Exception:
            # a method that needs other arguments fails with a count of 1 too
            other, _, data_of_one, _ = _fitted(name, cls, count, 1)
            try:
                getattr(other, method)(data_of_one[0])
            except Exception:
                continue
            raise


@pytest.mark.parametrize("value", [0, -1, 2.5, np.nan, np.inf, None, "3"])
def test_the_check_refuses(value):
    with pytest.raises(ValueError, match="max_iter must be a whole number of at least 1"):
        _check_count(value, "max_iter")


@pytest.mark.parametrize("value", [1, np.int64(3), np.uint8(2), 100.0, np.array(2)])
def test_the_check_accepts(value):
    _check_count(value, "max_iter")


def _table():
    return np.random.RandomState(0).normal(size=(30, 3))


def test_zero_iterations_of_the_imputer_give_the_column_means():
    X = _table()
    X[::4, 1] = np.nan
    imputer = IterativeImputer(max_iter=0)
    expected = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    assert np.array_equal(imputer.fit_transform(X), expected)
    assert np.array_equal(imputer.transform(X), expected) and imputer.n_iter_ == 0


def test_zero_iterations_of_sparse_pca_keep_the_dense_start():
    X = _table()
    model = SparsePCA(n_components=2, max_iter=0).fit(X)
    Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)[2]
    np.testing.assert_allclose(model.components_, Vt[:2])
    assert model.n_iter_ == 0


@pytest.mark.parametrize("cls", [GaussianMixture, BayesianGaussianMixture])
def test_zero_iterations_of_a_mixture_keep_its_start(cls):
    X = _table()
    model = cls(n_components=1, max_iter=0, random_state=0).fit(X)
    assert model.n_iter_ == 0
    np.testing.assert_allclose(model.weights_, [1.0])
    assert model.predict(X).tolist() == [0] * len(X)
    if cls is GaussianMixture:
        np.testing.assert_allclose(model.means_, [X.mean(axis=0)])


def test_zero_rounds_of_self_training_fit_the_labelled_rows_only():
    X = _table()
    y = (X[:, 0] > 0).astype(int)
    y[10:] = -1
    model = SelfTrainingClassifier(LogisticRegression(), max_iter=0).fit(X, y)
    alone = LogisticRegression().fit(X[:10], y[:10])
    assert np.array_equal(model.predict_proba(X), alone.predict_proba(X))
    assert model.n_iter_ == 0 and np.array_equal(model.transduction_, y)


def test_zero_counts_outside_fit_are_refused_by_name():
    with pytest.raises(ValueError, match="max_iter"):
        policy_iteration(np.ones((2, 2, 2)) / 2, np.ones((2, 2)), max_iter=0)
    with pytest.raises(ValueError, match="n_critic"):
        gan = GAN(n_features=2, latent_dim=2, hidden=(4,), rng=0)
        gan.step(_table()[:, :2], Adam(gan.generator.parameters()),
                 Adam(gan.discriminator.parameters()), n_critic=0)
    with pytest.raises(ValueError, match="cd_k"):
        BernoulliRBM(cd_k=0).partial_fit(np.eye(3))
    with pytest.raises(ValueError, match="epochs"):
        PPO(n_features=2, n_actions=2, epochs=0).update([[0.0, 1.0]], [0], [1.0], [1])


@pytest.mark.parametrize("estimator,count", [
    (EnsembleSelectionClassifier([("a", LogisticRegression())], n_rounds=0), "n_rounds"),
    (EnsembleSelectionRegressor([("a", Ridge())], n_rounds=0), "n_rounds"),
    (GAM(max_iter=0), "max_iter"),
    (GAMClassifier(max_iter=0), "max_iter"),
    (GeneExpressionProgramming(n_inputs=3, generations=0), "generations"),
    (NEAT(n_inputs=3, n_outputs=1, generations=0), "generations"),
    (LinearSVC(max_iter=-1), "max_iter"),
], ids=lambda value: value if isinstance(value, str) else type(value).__name__)
def test_a_count_that_gives_no_model_is_refused(estimator, count):
    X = _table()
    with pytest.raises(ValueError, match=f"{count} must be a whole number"):
        estimator.fit(X, (X[:, 0] > 0).astype(int))
