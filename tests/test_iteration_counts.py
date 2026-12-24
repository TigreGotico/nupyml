"""A count of iterations or neighbours below 1 is a ValueError that names the
parameter, or the value has a meaning."""
import functools
import inspect
import re

import numpy as np
import pytest
from scipy import sparse

from nupyml.base import BaseEstimator
from nupyml.decomposition import SparsePCA
from nupyml.anomaly import threshold_gesd
from nupyml.embed import HNSW
from nupyml.ensemble import EnsembleSelectionClassifier, EnsembleSelectionRegressor
from nupyml.evolutionary import NEAT, GeneExpressionProgramming, tournament_selection
from nupyml.explain import knn_shapley
from nupyml.feature_selection import relieff
from nupyml.impute import IterativeImputer
from nupyml.linear_model import LogisticRegression, RANSACRegressor, Ridge
from nupyml.mixture import BayesianGaussianMixture, GaussianMixture
from nupyml.nn import Adam, Linear
from nupyml.nn.gan import GAN
from nupyml.nn.rbm import BernoulliRBM
from nupyml.nonparametric import GAM, GAMClassifier
from nupyml.registry import all_estimators, public_classes
from nupyml.rl import PPO, policy_iteration
from nupyml.semi_supervised import SelfTrainingClassifier
from nupyml.svm import LinearSVC
from nupyml.utils import _check_count
from nupyml.utils.estimator_checks import _fit, _make_data

from registry_cases import sphere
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


def _fitted(name, cls, count, value, extra={}):
    """The estimator with ``count=value``, its attribute names before the fit, and the
    data of the fit. The error is the ValueError of a refused fit, or None."""
    arguments = {**cheap(name, cls), **extra, count: value}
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


# Counts of neighbours, of samples around a point, and of the items that a search gives.
SIZE = re.compile(r"n_neighbors|k_neighbors|knn|k|k_best|k_reg|k_shot|min_samples(_leaf|_split)?|"
                  r"top_k|top_n|topn|n_probe|M|ef|tournament_k")

# Arguments without which the count is not read.
READ = {
    "cluster.SpectralClustering": {"affinity": "nearest_neighbors"},
    "semi_supervised.LabelPropagation": {"kernel": "knn"},
    "semi_supervised.LabelSpreading": {"kernel": "knn"},
    "semi_supervised.SelfTrainingClassifier": {"criterion": "k_best"},
}


def _triples():
    return [(u, i, float((u + i) % 5 + 1)) for u in range(6) for i in range(5) if (u * i) % 4 != 1]


DATA.update({
    "imbalance.NearMiss": lambda e: e.fit_resample(
        _make_data(BaseEstimator())[0], _make_data(BaseEstimator())[1] % 2),
    "multilabel.MLkNN": _on(lambda X, y: (X, np.stack([y % 2, y > 0], axis=1).astype(int))),
    "recommend.ItemBasedCF": lambda e: e.fit(_triples()),
    "recommend.UserBasedCF": lambda e: e.fit(_triples()),
})


def _sphere_run(cls, **arguments):
    return cls(sphere, **arguments).run()


def _bounds():
    return [(-1.0, 1.0)] * 2


# Classes with a count and no ``fit``: how to make one and use it.
CALLS = {
    "drift.DDM": lambda cls, p, v: cls(**{p: v}).update(0),
    "evolutionary.BinaryGeneticAlgorithm":
        lambda cls, p, v: cls(sphere, 4, n_generations=1, population_size=4, **{p: v}).run(),
    "evolutionary.GeneticAlgorithm":
        lambda cls, p, v: cls(sphere, _bounds(), n_generations=1, population_size=4, **{p: v}).run(),
    "evolutionary.GeneticProgram":
        lambda cls, p, v: cls(2, population_size=4, n_generations=1, **{p: v}).run(sphere),
    "evolutionary.NoveltySearch":
        lambda cls, p, v: cls(np.asarray, ([0.0], [1.0]), pop_size=6, n_gen=2, **{p: v}).run(),
    "evolutionary.TabuSearch":
        lambda cls, p, v: _sphere_run(cls, x0=np.zeros(2), bounds=_bounds(), n_iterations=1, **{p: v}),
    "gnn.APPNP": lambda cls, p, v: cls(2, 3, 2, rng=0, **{p: v})(np.ones((3, 2)), np.eye(3)),
    "gnn.SGC": lambda cls, p, v: cls(2, 2, rng=0, **{p: v})(np.ones((3, 2)), np.eye(3)),
    "nn.Lookahead": lambda cls, p, v: cls(Adam(Linear(2, 2, rng=0).parameters()), **{p: v}),
    "rl.CombinatorialBandit": lambda cls, p, v: cls(3, **{p: v}).select(),
    "search.KLLSketch": lambda cls, p, v: cls(**{p: v}),
    "search.MisraGries": lambda cls, p, v: cls(**{p: v}),
    "search.ReservoirSampler": lambda cls, p, v: cls(**{p: v}),
    "search.SpaceSaving": lambda cls, p, v: cls(**{p: v}),
    "search.WeightedReservoirSampler": lambda cls, p, v: cls(**{p: v}),
}

_TREES = ["tree.DecisionTreeClassifier", "tree.DecisionTreeRegressor", "tree.LinearTreeRegressor"]
_FORESTS = [f"ensemble.{name}" for name in (
    "ExtraTreesClassifier", "ExtraTreesRegressor", "GOSSRegressor", "GradientBoostingClassifier",
    "GradientBoostingRegressor", "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
    "QuantileForest", "RandomForestClassifier", "RandomForestRegressor", "RandomTreesEmbedding")]
# A lower bound on the size of a node: a value under the least possible size
# (1 row in a leaf, 2 rows to split) constrains nothing.
LOWER_BOUNDS = {(name, "min_samples_leaf"): 1
                for name in _TREES + _FORESTS + ["survival.RandomSurvivalForest"]}
LOWER_BOUNDS.update({(name, "min_samples_split"): 2 for name in (
    "tree.DecisionTreeClassifier", "tree.DecisionTreeRegressor", "ensemble.ExtraTreesClassifier",
    "ensemble.ExtraTreesRegressor", "ensemble.RandomForestClassifier",
    "ensemble.RandomForestRegressor", "nonparametric.MARS")})

# 0 has a meaning, a negative value is refused.
ZERO = {
    ("drift.DDM", "min_samples"): "no warm-up",
    ("feature_selection.SelectKBest", "k"): "no column is kept",
    ("gnn.APPNP", "k"): "no propagation step",
    ("gnn.SGC", "k"): "no propagation step",
    ("inference.RAPS", "k_reg"): "each rank is penalised",
}

# Not a count.
OTHER = {("topic.NGramLanguageModel", "k"): "the constant of add-k smoothing, a float"}


def _signature(cls):
    try:
        return inspect.signature(cls).parameters
    except ValueError:      # a subclass of a built-in type
        return {}


SIZES = [(name, cls, p) for name, cls in public_classes() if _signature(cls)
         for p in _signature(cls) if SIZE.fullmatch(p)]


def _use(name, cls, count, value):
    """Make and use ``cls`` with ``count=value``. A refusal leaves no fitted state."""
    if name in CALLS:
        CALLS[name](cls, count, value)
        return
    estimator, before, _, error = _fitted(name, cls, count, value, READ.get(name, {}))
    if error is not None:
        assert sorted(vars(estimator)) == before
        raise error


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name,cls,count", SIZES, ids=[f"{n}-{p}" for n, _, p in SIZES])
def test_a_size_of_zero_or_less_is_refused_by_name(name, cls, count):
    if (name, count) in OTHER:
        return
    if (name, count) in LOWER_BOUNDS:
        least = LOWER_BOUNDS[name, count]
        results = []
        for value in (least, 0, -1):
            estimator, _, data, error = _fitted(name, cls, count, value)
            assert error is None
            outputs = [getattr(estimator, m)(data[0]) for m in USES if hasattr(estimator, m)]
            results.append([o.toarray() if sparse.issparse(o) else np.asarray(o) for o in outputs])
        for other in results[1:]:
            for first, second in zip(results[0], other):
                np.testing.assert_array_equal(first, second)
        return
    if (name, count) in ZERO:
        _use(name, cls, count, 0)
        values = (-1,)
    else:
        values = (0, -1)
    for value in values:
        with pytest.raises(ValueError, match=f"^{count} must be "):
            _use(name, cls, count, value)


# Methods that take a size: how to make the object, and a call with the size.
def _index(cls, **arguments):
    return cls(**arguments).fit(_table())


def _words():
    return [["a", "b", "c", "a"], ["b", "c", "d"], ["a", "d", "d", "b"]]


_SENTENCES = ["the cat sat", "the dog sat down", "a cat and a dog"]

QUERIES = {
    "embed.HNSW.query": lambda cls, v: _index(cls, random_state=0).query(np.zeros(3), k=v),
    "embed.IVFPQIndex.query": lambda cls, v: _index(
        cls, n_cells=2, n_subvectors=3, n_codes=4, random_state=0).query(np.zeros(3), k=v),
    "embed.LSHIndex.query": lambda cls, v: _index(cls, random_state=0).query(np.ones(3), k=v),
    "neighbors.KDTree.query": lambda cls, v: _index(cls).query(np.zeros((1, 3)), k=v),
    "neighbors.KNeighborsClassifier.kneighbors": lambda cls, v: cls().fit(
        _table(), np.arange(30) % 2).kneighbors(_table(), n_neighbors=v),
    "neighbors.KNeighborsRegressor.kneighbors": lambda cls, v: cls().fit(
        _table(), _table()[:, 0]).kneighbors(_table(), n_neighbors=v),
    "neighbors.NearestNeighbors.kneighbors": lambda cls, v: _index(cls).kneighbors(
        _table(), n_neighbors=v),
    # None gives all documents; 0 gave all of them too and is refused
    "topic.BM25.rank": lambda cls, v: cls().fit(_words()).rank(["a"], top_n=v),
    "search.IVFIndex.query": lambda cls, v: _index(
        cls, n_clusters=2, random_state=0).query(np.zeros(3), k=v),
    "search.LSHForest.query": lambda cls, v: _index(cls, random_state=0).query(np.ones(3), k=v),
    "search.ProductQuantizer.query": lambda cls, v: _index(
        cls, n_subvectors=3, n_codes=4, random_state=0).query(np.zeros(3), k=v),
    "search.RandomProjectionLSH.query":
        lambda cls, v: _index(cls, random_state=0).query(np.ones(3), k=v),
}

# The size of a list that a method gives: 0 gives an empty list.
LISTS = {
    "topic.Doc2Vec.most_similar": lambda cls, v: cls(
        n_dim=4, n_epochs=1, random_state=0).fit(_words()).most_similar(0, topn=v),
    "embed.GloVe.most_similar": lambda cls, v: cls(
        n_epochs=1, random_state=0).fit(_words()).most_similar("a", topn=v),
    "embed.Item2Vec.most_similar": lambda cls, v: cls(
        epochs=1, random_state=0).fit(_words()).most_similar("a", k=v),
    "embed.Word2Vec.most_similar": lambda cls, v: cls(
        n_epochs=1, random_state=0).fit(_words()).most_similar("a", topn=v),
    "embed.Word2Vec.analogy": lambda cls, v: cls(
        n_epochs=1, random_state=0).fit(_words()).analogy("a", "b", "c", topn=v),
    "recommend.GRU4Rec.recommend": lambda cls, v: cls(
        n_items=4, epochs=1, random_state=0).fit([[0, 1, 2], [1, 3]]).recommend([0], k=v),
    "text.LexRank.summary": lambda cls, v: cls().summary(_SENTENCES, k=v),
    "text.TextRank.summary": lambda cls, v: cls().summary(_SENTENCES, k=v),
    "topic.BM25F.rank": lambda cls, v: cls().fit(
        [{"body": d} for d in _words()]).rank(["a"], top_n=v),
    "topic.BM25Plus.rank": lambda cls, v: cls().fit(_words()).rank(["a"], top_n=v),
    "topic.QueryLikelihood.rank": lambda cls, v: cls().fit(_words()).rank(["a"], top_n=v),
}


def _methods():
    for name, cls in public_classes():
        for method, function in inspect.getmembers(cls, inspect.isfunction):
            if not method.startswith("_") and any(
                    SIZE.fullmatch(p) and p != "M"      # M is a mask in nupyml.matrix
                    for p in inspect.signature(function).parameters):
                yield f"{name}.{method}", cls


def test_each_method_with_a_size_has_a_call():
    assert sorted(name for name, _ in _methods()) == sorted([*QUERIES, *LISTS])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name,cls", list(_methods()), ids=[n for n, _ in _methods()])
def test_a_method_refuses_a_negative_size_by_name(name, cls):
    if name in LISTS:
        assert len(LISTS[name](cls, 0)) == 0
        values = (-1,)
    else:
        values = (0, -1)
    call = LISTS.get(name, QUERIES.get(name))
    for value in values:
        with pytest.raises(ValueError, match="^(k|n_neighbors|top_n|topn) must be "):
            call(cls, value)


@pytest.mark.parametrize("call,name", [
    (lambda v: threshold_gesd(np.arange(30.0), max_outliers=v), "max_outliers"),
    (lambda v: relieff(_table(), np.arange(30) % 2, n_neighbors=v), "n_neighbors"),
    (lambda v: knn_shapley(_table(), np.arange(30) % 2, _table(), np.arange(30) % 2,
                           n_neighbors=v), "n_neighbors"),
    (lambda v: tournament_selection(np.arange(5.0), 3, k=v), "k"),
], ids=["threshold_gesd", "relieff", "knn_shapley", "tournament_selection"])
@pytest.mark.parametrize("value", [0, -1])
def test_a_function_refuses_a_size_below_one(call, name, value):
    with pytest.raises(ValueError, match=f"{name} must be "):
        call(value)


def test_gesd_takes_no_limit_as_a_tenth_of_the_rows():
    scores = np.r_[np.random.RandomState(0).normal(size=27), 40.0, 50.0, 60.0]
    assert np.array_equal(threshold_gesd(scores), threshold_gesd(scores, max_outliers=3))
    assert threshold_gesd(scores).sum() == 3 and threshold_gesd(scores, max_outliers=1).sum() == 1


def test_an_hnsw_node_needs_two_links():
    with pytest.raises(ValueError, match="^M must be a whole number of at least 2"):
        HNSW(M=1).fit(_table())


@pytest.mark.parametrize("fraction", [0.0, -0.5])
def test_ransac_refuses_a_fraction_of_the_rows_of_zero_or_less(fraction):
    X = _table()
    with pytest.raises(ValueError, match="^min_samples must be above 0"):
        RANSACRegressor(min_samples=fraction).fit(X, X[:, 0])
