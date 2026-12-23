"""How to run each seeded estimator of the registry, and how to read its whole state."""
import copy
import inspect

import numpy as np
from scipy import sparse

from nupyml import datasets, ensemble, evolutionary, explain, feature_selection, graph, image
from nupyml import changepoint, model_selection, nn, optimal_transport, optimize, stats, tensor
from nupyml import timeseries
from nupyml.autograd import Tensor, functional
from nupyml.base import get_tags
from nupyml.embed import feature_hashing
from nupyml.linear_model import LogisticRegression, Ridge
from nupyml.naive_bayes import GaussianNB
from nupyml.utils.estimator_checks import _fit, _make_data

from registry_cases import ARGUMENTS

# The check needs equal results, not a good fit: the largest budget of each argument.
BUDGET = {
    "archive_size": 8, "burn_in": 2, "bucket": 50, "cycle_epochs": 2, "dim": 8, "episodes": 3,
    "epochs": 2, "generations": 3, "iterations": 3, "max_bins": 16, "max_c_steps": 3,
    "max_doc_update_iter": 5, "max_iter": 3, "max_leaves": 10, "max_rules": 50, "max_trials": 2000,
    "n_accept": 10, "n_ants": 4, "n_bootstrap": 3, "n_candidates": 20, "n_constraints": 20,
    "n_dim": 8, "n_draws": 4, "n_ensemble": 5, "n_epochs": 2, "n_estimators": 3, "n_generations": 2,
    "n_inducing": 5, "n_iter": 3, "n_kernels": 20, "n_live": 10, "n_particles": 10, "n_reservoir": 20,
    "n_rounds": 3, "n_runs": 3, "n_shapelets": 5, "n_stages": 2, "n_starts": 3, "n_steps": 3,
    "n_trees": 3, "n_trials": 3, "n_walks": 2, "n_whales": 6, "n_wolves": 6, "pop_size": 8,
    "population_size": 8, "readout_epochs": 2, "virtual_pop": 10, "walk_length": 8,
}


def _length(expression):
    return float(len(expression))


def _two_objectives(x):
    return [float(np.sum(x ** 2)), float(np.sum((x - 1) ** 2))]


# Small budgets, or arguments that the small data of these cases needs.
SEEDED_ARGUMENTS = {
    "evolutionary.GrammaticalEvolution": {
        "grammar": {"<e>": [["x"], ["<e>", "+", "<e>"]]}, "fitness": _length},
    "evolutionary.MOEAD": {"objectives": _two_objectives, "n_var": 2, "bounds": (-1.0, 1.0)},
    "evolutionary.SPEA2": {"objectives": _two_objectives, "n_var": 2, "bounds": (-1.0, 1.0)},
    "graph.DeepWalk": {"n_dim": 8, "walk_length": 10, "n_walks": 2, "n_epochs": 1},
    "graph.Node2Vec": {"n_dim": 8, "walk_length": 10, "n_walks": 2, "n_epochs": 1},
    "embed.struc2vec": {"n_dim": 8, "walk_length": 10, "n_walks": 2},
    "recommend.GRU4Rec": {"n_items": 6, "epochs": 2},
    "search.ProductQuantizer": {"n_subvectors": 2, "n_codes": 4},
}


def _rs():
    return np.random.RandomState(0)


def _table():
    X = _rs().normal(size=(24, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def _causal(est):
    X, y = _table()
    est.fit(X, np.arange(len(X)) % 2, X[:, 0] + y)


def _words():
    words = ["cat", "dog", "sun", "sky", "red", "run"]
    rng = _rs()
    return [[words[i] for i in rng.randint(0, 6, 5)] for _ in range(8)]


def _graph():
    A = (_rs().uniform(size=(12, 12)) < 0.3).astype(float)
    A = np.triu(A, 1) + np.eye(12, k=1)
    return np.minimum(A + A.T, 1.0)


def _edges():
    return [("root", c) for c in "abc"] + [(c, c + d) for c in "abc" for d in "xy"]


def _ratings():
    rng = _rs()
    return [(int(u), int(i), float(r)) for u, i, r in
            zip(rng.randint(0, 6, 30), rng.randint(0, 8, 30), rng.randint(1, 6, 30))]


def _sentences():
    rng = _rs()
    X = [rng.normal(size=(4, 3)) for _ in range(6)]
    return X, [(sentence[:, 0] > 0).astype(int) for sentence in X]


def _series():
    return _rs().normal(size=(10, 20)).cumsum(axis=1), np.arange(10) % 2


def _noisy(est):
    """Data with no clean fit, so the samples that a fit draws change its result."""
    rng = _rs()
    X = rng.normal(size=(40, 6))
    return est.fit(X, X[:, 0] + 0.5 * X[:, 1] + 3 * rng.standard_cauchy(40))


def _bandit(est):
    rng, picks = _rs(), []
    context = rng.normal(size=4)
    contextual = type(est).__name__ == "LinUCB"
    for _ in range(10):
        arm = est.select(context) if contextual else est.select()
        picks.append(arm)
        reward = float(rng.uniform() < 0.5)
        est.update(arm, reward, *([context] if contextual else []))
    return picks


def _tabular(est):
    rng, picks = _rs(), []
    for _ in range(10):
        s, s_next = rng.randint(0, 5, 2)
        a = est.act(s)
        picks.append(a)
        extra = [est.act(s_next)] if type(est).__name__ == "SARSA" else []
        est.update(s, a, float(rng.uniform()), s_next, *extra)
    return picks


def _policy(est):
    states = _rs().normal(size=(6, 4))
    picks = []
    for _ in range(3):
        actions = [est.act(s) for s in states]
        picks.append(actions)
        est.update(states, actions, np.arange(6.0))
    return picks


def _resample(est):
    X = _rs().normal(size=(24, 4))
    return est.fit_resample(X, (np.arange(24) < 7).astype(int))


def _mcmc(est):
    return est.sample(np.zeros(2), 20, burn_in=10)


def _optimize(est):
    return est.optimize()


def _optimize_bits(est):
    return est.optimize(lambda bits: float(np.sum(bits)))


def _method(name, *args):
    return lambda est: getattr(est, name)(*args)


RUN = {
    "causal.CausalForest": _causal,
    "causal.DoubleML": _causal,
    "decomposition.MiniBatchNMF": lambda e: e.fit(np.abs(_table()[0])),
    "embed.EntityEmbeddingEncoder": lambda e: e.fit(
        np.array([["a", "b"], ["c", "d"]] * 20, dtype=object), np.arange(40) % 2),
    "embed.FastText": lambda e: e.fit(_words()),
    "embed.Item2Vec": lambda e: e.fit(_words()),
    "embed.LabelGuidedEmbeddings": lambda e: e.fit(
        [{"a": "uv"[i % 2], "b": "wz"[i % 3 % 2]} for i in range(40)], np.arange(40) % 2),
    "embed.LorentzEmbedding": lambda e: e.fit(_edges()),
    "embed.PoincareEmbedding": lambda e: e.fit(_edges()),
    "embed.SDNE": lambda e: e.fit(_graph()),
    "embed.StarSpace": lambda e: e.fit(_rs().randint(0, 9, (8, 4)).tolist(), np.arange(8) % 2),
    "embed.struc2vec": lambda e: e.fit(_graph()),
    "evolutionary.AgeFitnessParetoOptimization": _optimize,
    "evolutionary.AntColonyOptimization": lambda e: e.fit(
        np.abs(np.subtract.outer(np.arange(8.0), np.arange(8.0)))),
    "evolutionary.CompactGA": _optimize_bits,
    "evolutionary.CooperativeCoevolution": _optimize,
    "evolutionary.GrammaticalEvolution": _method("fit"),
    "evolutionary.GreyWolfOptimizer": _optimize,
    "evolutionary.HarmonySearch": _optimize,
    "evolutionary.MOEAD": _method("fit"),
    "evolutionary.MemeticAlgorithm": _optimize,
    "evolutionary.SHADE": _optimize,
    "evolutionary.SPEA2": _method("fit"),
    "evolutionary.SurrogateAssistedEA": _optimize,
    "evolutionary.UMDA": _optimize_bits,
    "evolutionary.WhaleOptimization": _optimize,
    "fairness.ExponentiatedGradientReduction": lambda e: e.fit(*_table(), np.arange(24) % 2),
    "feature_selection.StabilitySelection": _noisy,
    "gaussian_process.MultiOutputGaussianProcessRegressor": lambda e: e.fit(
        _table()[0], _table()[0][:, :2]),
    "graph.DeepWalk": lambda e: e.fit(_graph()),
    "graph.LINE": lambda e: e.fit(_graph()),
    "graph.Node2Vec": lambda e: e.fit(_graph()),
    "hmm.GaussianHMM": lambda e: e.fit(_table()[0]),
    "hmm.MultinomialHMM": lambda e: e.fit(_rs().randint(0, 3, 24)),
    "image.BagOfVisualWords": lambda e: e.fit([_rs().uniform(size=(24, 24)) for _ in range(4)]),
    "imbalance.ADASYN": _resample,
    "imbalance.BorderlineSMOTE": _resample,
    "imbalance.RandomOverSampler": _resample,
    "imbalance.RandomUnderSampler": _resample,
    "imbalance.SMOTE": _resample,
    "inference.ABC": lambda e: e.fit(np.zeros(1)),
    "inference.BayesianOptimization": _method("run"),
    "inference.DeterminantalPointProcess": _method("sample"),
    "inference.EnsembleKalmanFilter": _method("filter", np.ones((5, 1)), np.zeros(1)),
    "inference.GibbsSampler": _mcmc,
    "inference.HamiltonianMC": _mcmc,
    "inference.MetropolisHastings": _mcmc,
    "inference.NUTS": _mcmc,
    "inference.NestedSampling": _method("run"),
    "inference.RaoBlackwellisedParticleFilter": _method(
        "filter", np.ones((5, 1)), np.zeros(1), np.eye(1)),
    "inference.SVGD": _method("sample", np.linspace(-1, 1, 10).reshape(5, 2)),
    "inference.SequentialMonteCarlo": _method("fit"),
    "inference.SliceSampler": _mcmc,
    "linear_model.RANSACRegressor": _noisy,
    "model_selection.BOHBSearchCV": lambda e: e.fit(*_table()),
    "model_selection.HalvingGridSearchCV": lambda e: e.fit(*_table()),
    "model_selection.HyperbandSearchCV": lambda e: e.fit(*_table()),
    "model_selection.RandomizedSearchCV": lambda e: e.fit(*_table()),
    "model_selection.TPESearchCV": lambda e: e.fit(*_table()),
    "multiclass.ClassifierChain": lambda e: e.fit(_table()[0], (_table()[0][:, :3] > 0) * 1),
    "multilabel.ClassifierChain": lambda e: e.fit(_table()[0], (_table()[0][:, :3] > 0) * 1),
    "multilabel.RAkEL": lambda e: e.fit(_table()[0], (_table()[0][:, :4] > 0) * 1),
    "ranking.LambdaMART": lambda e: e.fit(*_table(), [8, 8, 8]),
    "ranking.RankNet": lambda e: e.fit(*_table(), [8, 8, 8]),
    "recommend.ALS": lambda e: e.fit(_ratings()),
    "recommend.BPR": lambda e: e.fit([(u, i) for u, i, _ in _ratings()]),
    "recommend.CoClusteringCF": lambda e: e.fit(_ratings()),
    "recommend.DeepFM": lambda e: e.fit(_ratings()),
    "recommend.GRU4Rec": lambda e: e.fit([[0, 1, 2], [3, 4, 5], [1, 3, 5, 0]]),
    "recommend.MatrixFactorization": lambda e: e.fit(_ratings()),
    "recommend.NeuralCF": lambda e: e.fit(_ratings()),
    "recommend.SVDpp": lambda e: e.fit(_ratings()),
    "rl.ActorCritic": _policy,
    "rl.EXP3": _bandit,
    "rl.EpsilonGreedy": _bandit,
    "rl.ExpectedSARSA": _tabular,
    "rl.LinUCB": _bandit,
    "rl.QLearning": _tabular,
    "rl.REINFORCE": _policy,
    "rl.SARSA": _tabular,
    "rl.ThompsonSampling": _bandit,
    "rl.UCB1": _bandit,
    "sequence.HashedLinearTagger": lambda e: e.fit(*_sentences()),
    "sequence.LinearChainCRF": lambda e: e.fit(*_sentences()),
    "sequence.MEMM": lambda e: e.fit(*_sentences()),
    "sequence.StructuredPerceptron": lambda e: e.fit(*_sentences()),
    "survival.RandomSurvivalForest": lambda e: e.fit(
        _table()[0], np.arange(1.0, 25.0), np.arange(24) % 3 > 0),
    "timeseries.ParticleFilter": _method("filter", np.ones((5, 1))),
    "tsclass.BOSS": lambda e: e.fit(*_series()),
    "tsclass.ShapeletTransform": lambda e: e.fit(*_series()),
    "tsclass.ShapeletTransformClassifier": lambda e: e.fit(*_series()),
}


def _quadratic(x):
    return float(np.sum(x ** 2))


def _gradient(x, i):
    return x - i


def _ridge():
    return Ridge().fit(*_table())


def _classifier():
    return LogisticRegression().fit(*_table())


def _ddpm():
    return nn.DDPM(2, T=5, hidden=(4,), rng=0)


def _images():
    return _rs().uniform(size=(8, 1, 6, 6)), np.arange(8) % 2


def _points():
    return _rs().uniform(size=(12, 2)), _rs().uniform(size=(12, 2))


def _steps():
    return np.repeat([0.0, 5.0], 20) + _rs().normal(size=40)


def _predictions():
    y = np.arange(20) % 2
    return y, y ^ (np.arange(20) < 3), y ^ (np.arange(20) > 12)


def _accuracy(y, predicted):
    return float(np.mean(y == predicted))


def _tensor():
    return _rs().uniform(size=(4, 3, 3))


# One small call of each public function that takes a seed.
FUNCTIONS = {
    "changepoint.e_divisive": lambda s: changepoint.e_divisive(
        _steps(), min_size=5, n_permutations=19, random_state=s),
    "changepoint.wild_binary_segmentation": lambda s: changepoint.wild_binary_segmentation(
        _steps(), n_intervals=10, random_state=s),
    "datasets.make_blobs": lambda s: datasets.make_blobs(10, random_state=s),
    "datasets.make_circles": lambda s: datasets.make_circles(10, noise=0.1, random_state=s),
    "datasets.make_classification": lambda s: datasets.make_classification(10, 4, random_state=s),
    "datasets.make_moons": lambda s: datasets.make_moons(10, noise=0.1, random_state=s),
    "datasets.make_regression": lambda s: datasets.make_regression(10, 4, 2, random_state=s),
    "datasets.make_spiral": lambda s: datasets.make_spiral(10, random_state=s),
    "embed.feature_hashing": lambda s: feature_hashing([{"a": 1.0, "b": 2.0}], 8, seed=s),
    "ensemble.goss_sample": lambda s: ensemble.goss_sample(np.arange(20.0), rng=s),
    "ensemble.ordered_target_statistic": lambda s: ensemble.ordered_target_statistic(
        np.arange(20) % 3, np.arange(20.0), rng=s),
    "evolutionary.lexicase_selection": lambda s: evolutionary.lexicase_selection(
        np.zeros((20, 3)), rng=s),
    "evolutionary.rank_selection": lambda s: evolutionary.rank_selection(np.arange(9.0), 5, rng=s),
    "evolutionary.roulette_selection": lambda s: evolutionary.roulette_selection(
        np.arange(9.0), 5, rng=s),
    "evolutionary.tournament_selection": lambda s: evolutionary.tournament_selection(
        np.arange(9.0), 5, rng=s),
    "explain.counterfactual": lambda s: explain.counterfactual(
        _classifier(), _table()[0][0], _table()[0], n_iter=20, random_state=s),
    "explain.permutation_importance": lambda s: explain.permutation_importance(
        _ridge(), *_table(), n_repeats=2, random_state=s),
    "explain.surrogate_tree": lambda s: explain.surrogate_tree(
        _classifier(), _table()[0], random_state=s),
    "feature_selection.relieff": lambda s: feature_selection.relieff(*_table(), random_state=s),
    "graph.label_propagation": lambda s: graph.label_propagation(_graph(), random_state=s),
    "graph.louvain": lambda s: graph.louvain(_graph(), random_state=s),
    "image.orb_descriptors": lambda s: image.orb_descriptors(
        _rs().uniform(size=(32, 32)), n_keypoints=3, random_state=s),
    "image.ransac_fundamental": lambda s: image.ransac_fundamental(
        *_points(), n_iter=3, random_state=s),
    "image.ransac_homography": lambda s: image.ransac_homography(
        *_points(), n_iter=3, random_state=s),
    "model_selection.learning_curve": lambda s: model_selection.learning_curve(
        Ridge(), *_table(), cv=2, random_state=s),
    "model_selection.permutation_importance": lambda s: model_selection.permutation_importance(
        _ridge(), *_table(), n_repeats=2, random_state=s),
    "model_selection.train_test_split": lambda s: model_selection.train_test_split(
        np.arange(20), random_state=s),
    "nn.cutmix": lambda s: nn.cutmix(*_images(), rng=s),
    "nn.ddim_sample": lambda s: nn.ddim_sample(_ddpm(), 2, n_steps=2, eta=1.0, rng=s),
    "nn.drop_path": lambda s: nn.drop_path(np.ones((20, 2)), 0.5, True, rng=s),
    "nn.gradient_penalty": lambda s: nn.gradient_penalty(
        nn.Linear(3, 1, rng=0), np.ones((5, 3)), np.zeros((5, 3)), rng=s),
    "nn.gumbel_softmax": lambda s: nn.gumbel_softmax(Tensor(np.zeros((5, 3))), rng=s),
    "nn.mixup": lambda s: nn.mixup(*_table(), rng=s),
    "optimal_transport.sliced_wasserstein": lambda s: optimal_transport.sliced_wasserstein(
        *_points(), n_projections=3, random_state=s),
    "optimize.basin_hopping": lambda s: optimize.basin_hopping(
        _quadratic, np.ones(2), n_iter=2, random_state=s),
    "optimize.cross_entropy_method": lambda s: optimize.cross_entropy_method(
        _quadratic, np.ones(2), pop_size=6, max_iter=3, random_state=s),
    "optimize.particle_swarm": lambda s: optimize.particle_swarm(
        _quadratic, [(-1, 1)] * 2, n_particles=4, max_iter=3, random_state=s),
    "optimize.saga": lambda s: optimize.saga(
        _gradient, np.ones(2), 5, epochs=2, random_state=s),
    "optimize.simulated_annealing": lambda s: optimize.simulated_annealing(
        _quadratic, np.ones(2), max_iter=10, random_state=s),
    "optimize.spsa": lambda s: optimize.spsa(_quadratic, np.ones(2), max_iter=5, random_state=s),
    "optimize.svrg": lambda s: optimize.svrg(
        _gradient, np.ones(2), 5, epochs=2, random_state=s),
    "stats.approximate_randomisation_test": lambda s: stats.approximate_randomisation_test(
        *_predictions(), _accuracy, n_resamples=20, random_state=s),
    "stats.five_by_two_cv": lambda s: stats.five_by_two_cv(
        LogisticRegression(), GaussianNB(), *_table(), random_state=s),
    "stats.lilliefors": lambda s: stats.lilliefors(_steps(), n_resamples=20, random_state=s),
    "stats.paired_bootstrap_interval": lambda s: stats.paired_bootstrap_interval(
        *_predictions(), _accuracy, n_resamples=20, random_state=s),
    "tensor.cp_decomposition": lambda s: tensor.cp_decomposition(
        _tensor(), 2, n_iter=3, random_state=s),
    "tensor.non_negative_cp": lambda s: tensor.non_negative_cp(
        _tensor(), 2, n_iter=3, random_state=s),
    "timeseries.block_bootstrap": lambda s: timeseries.block_bootstrap(
        np.arange(30.0), n_boot=3, random_state=s),
}

# Seeded callables that no subpackage lists in ``__all__``.
UNLISTED = {
    "autograd.dropout": lambda s: functional.dropout(Tensor(np.ones(40)), rng=s),
    "nn.DDPM.p_sample_step": lambda s: _ddpm().p_sample_step(np.ones((4, 2)), 3, s),
}


def cheap(name, cls):
    """The registry arguments of ``cls``, with each budget capped."""
    # a fit trains a module that is an argument, so each run gets its own copy
    arguments = copy.deepcopy(ARGUMENTS.get(name, {}))
    for p in inspect.signature(cls).parameters.values():
        value = arguments.get(p.name, p.default)
        if p.name in BUDGET and isinstance(value, int):
            arguments[p.name] = min(value, BUDGET[p.name])
    return {**arguments, **SEEDED_ARGUMENTS.get(name, {})}


def run(name, cls):
    """Fit one estimator with ``random_state=0``; return its state and its outputs."""
    arguments = cheap(name, cls)
    estimator = cls(**{**arguments, "random_state": 0})
    if name in RUN:
        return snapshot((RUN[name](estimator), estimator))
    X, y = _make_data(estimator)
    if get_tags(estimator)["input"] not in ("graph", "edges"):    # rows of a graph are not samples
        X, y = X[::3], None if y is None else y[::3]
    _fit(estimator, X, y)
    outputs = {}
    for method in ("predict", "predict_proba", "decision_function", "transform", "score_samples"):
        if hasattr(estimator, method):
            try:
                outputs[method] = getattr(estimator, method)(X)
            except Exception as exc:
                outputs[method] = type(exc).__name__
    return snapshot((outputs, estimator))


def snapshot(value, active=()):
    """``value`` as nested lists and arrays that two runs can compare."""
    if value is None or isinstance(value, (bool, int, float, str, bytes, type)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return snapshot(value.tolist(), active) if value.dtype == object else value
    if sparse.issparse(value):
        return value.toarray()
    if isinstance(value, np.random.RandomState):
        return snapshot(value.get_state(), active)
    if isinstance(value, np.random.Generator):
        return snapshot(value.bit_generator.state, active)
    if id(value) in active:
        return "cycle"
    active = (*active, id(value))
    if isinstance(value, dict):
        return [(snapshot(k, active), snapshot(v, active)) for k, v in value.items()]
    if isinstance(value, (set, frozenset)):
        value = sorted(value, key=repr)
    if isinstance(value, (list, tuple)):
        return [snapshot(v, active) for v in value]
    if callable(value) and hasattr(value, "__qualname__"):
        return value.__qualname__
    names = [*getattr(value, "__dict__", ()),
             *(s for c in type(value).__mro__ for s in c.__dict__.get("__slots__", ()))]
    if names:
        return [(n, snapshot(getattr(value, n, None), active)) for n in names
                if n not in ("__weakref__", "_leaf_maps")]  # keys are id(node)
    # an object without attributes has no state
    return snapshot(list(value), active) if hasattr(value, "__iter__") else type(value)
