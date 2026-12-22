"""How to run each seeded estimator of the registry, and how to read its whole state."""
import numpy as np
from scipy import sparse

from nupyml.utils.estimator_checks import _fit, _make_data

from registry_cases import ARGUMENTS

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
    X = _rs().normal(size=(60, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def _causal(est):
    X, y = _table()
    est.fit(X, np.arange(len(X)) % 2, X[:, 0] + y)


def _words():
    words = ["cat", "dog", "sun", "sky", "red", "run"]
    rng = _rs()
    return [[words[i] for i in rng.randint(0, 6, 5)] for _ in range(20)]


def _graph():
    A = (_rs().uniform(size=(12, 12)) < 0.3).astype(float)
    A = np.triu(A, 1) + np.eye(12, k=1)
    return np.minimum(A + A.T, 1.0)


def _edges():
    return [("root", c) for c in "abc"] + [(c, c + d) for c in "abc" for d in "xy"]


def _ratings():
    rng = _rs()
    return [(int(u), int(i), float(r)) for u, i, r in
            zip(rng.randint(0, 6, 60), rng.randint(0, 8, 60), rng.randint(1, 6, 60))]


def _sentences():
    rng = _rs()
    X = [rng.normal(size=(4, 3)) for _ in range(12)]
    return X, [(sentence[:, 0] > 0).astype(int) for sentence in X]


def _series():
    return _rs().normal(size=(20, 40)).cumsum(axis=1), np.arange(20) % 2


def _bandit(est):
    rng, picks = _rs(), []
    context = rng.normal(size=4)
    contextual = type(est).__name__ == "LinUCB"
    for _ in range(30):
        arm = est.select(context) if contextual else est.select()
        picks.append(arm)
        reward = float(rng.uniform() < 0.5)
        est.update(arm, reward, *([context] if contextual else []))
    return picks


def _tabular(est):
    rng, picks = _rs(), []
    for _ in range(40):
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
    X = _rs().normal(size=(60, 4))
    return est.fit_resample(X, (np.arange(60) < 15).astype(int))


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
    "embed.StarSpace": lambda e: e.fit(_rs().randint(0, 9, (20, 4)).tolist(), np.arange(20) % 2),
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
    "fairness.ExponentiatedGradientReduction": lambda e: e.fit(*_table(), np.arange(60) % 2),
    "gaussian_process.MultiOutputGaussianProcessRegressor": lambda e: e.fit(
        _table()[0], _table()[0][:, :2]),
    "graph.DeepWalk": lambda e: e.fit(_graph()),
    "graph.LINE": lambda e: e.fit(_graph()),
    "graph.Node2Vec": lambda e: e.fit(_graph()),
    "hmm.GaussianHMM": lambda e: e.fit(_table()[0]),
    "hmm.MultinomialHMM": lambda e: e.fit(_rs().randint(0, 3, 60)),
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
    "model_selection.BOHBSearchCV": lambda e: e.fit(*_table()),
    "model_selection.HalvingGridSearchCV": lambda e: e.fit(*_table()),
    "model_selection.HyperbandSearchCV": lambda e: e.fit(*_table()),
    "model_selection.RandomizedSearchCV": lambda e: e.fit(*_table()),
    "model_selection.TPESearchCV": lambda e: e.fit(*_table()),
    "multiclass.ClassifierChain": lambda e: e.fit(_table()[0], (_table()[0][:, :3] > 0) * 1),
    "multilabel.ClassifierChain": lambda e: e.fit(_table()[0], (_table()[0][:, :3] > 0) * 1),
    "multilabel.RAkEL": lambda e: e.fit(_table()[0], (_table()[0][:, :4] > 0) * 1),
    "ranking.LambdaMART": lambda e: e.fit(*_table(), [20, 20, 20]),
    "ranking.RankNet": lambda e: e.fit(*_table(), [20, 20, 20]),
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
        _table()[0], np.arange(1.0, 61.0), np.arange(60) % 3 > 0),
    "timeseries.ParticleFilter": _method("filter", np.ones((5, 1))),
    "tsclass.BOSS": lambda e: e.fit(*_series()),
    "tsclass.ShapeletTransform": lambda e: e.fit(*_series()),
    "tsclass.ShapeletTransformClassifier": lambda e: e.fit(*_series()),
}


def run(name, cls):
    """Fit one estimator with ``random_state=0``; return its state and its outputs."""
    arguments = {**ARGUMENTS.get(name, {}), **SEEDED_ARGUMENTS.get(name, {})}
    estimator = cls(**{**arguments, "random_state": 0})
    if name in RUN:
        return snapshot((RUN[name](estimator), estimator))
    X, y = _make_data(estimator)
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
