"""Test data for the registry tests: how to make an instance of each estimator, and the list
of public classes.

    PYTHONPATH=. python tests/registry_cases.py    # writes registry_names.txt
"""
import warnings
from pathlib import Path

import numpy as np

from nupyml.base import BaseEstimator
from nupyml.decomposition import PCA
from nupyml.feature_selection import f_classif
from nupyml.linear_model import LogisticRegression, Ridge
from nupyml.nn import Linear, ReLU, Sequential
from nupyml.preprocessing import MinMaxScaler, StandardScaler
from nupyml.registry import all_estimators, all_modules, public_classes
from nupyml.tree import DecisionTreeClassifier, DecisionTreeRegressor
from nupyml.utils.estimator_checks import _make_data, check_estimator


NAMES = Path(__file__).parent / "registry_names.txt"


def registry_lines():
    """``<group> <subpackage>.<Class>`` for each public class, sorted."""
    estimators = {name for name, _ in all_estimators()}
    modules = {name for name, _ in all_modules()}
    group = {(True, False): "estimator", (False, True): "module",
             (True, True): "estimator,module", (False, False): "other"}
    return sorted(f"{group[name in estimators, name in modules]} {name}" for name, _ in public_classes())


def _classifiers():
    return [LogisticRegression(), DecisionTreeClassifier(max_depth=3)]


def _regressors():
    return [Ridge(), DecisionTreeRegressor(max_depth=3)]


def _named(estimators):
    return [(f"e{i}", e) for i, e in enumerate(estimators)]


def sphere(x):
    return float(np.sum(np.asarray(x, float) ** 2))


def neg_sphere(x):
    return -sphere(x)


def grad_neg_sphere(x):
    return -2 * np.asarray(x, float)


def group(X):
    return (np.asarray(X)[:, 0] > 0).astype(int)


def linear(X, params):
    return np.asarray(X) @ params[:-1] + params[-1]


def prior_sampler(rng):
    return rng.normal(size=1)


def shifted_check_table(theta, rng):
    """The table that the check gives to an estimator with no tags, moved by
    ``theta``. The distance to the observed table is ``|theta| * sqrt(360)``,
    so ABC accepts each ``|theta| < 10 / sqrt(360)``."""
    X, _ = _make_data(BaseEstimator())
    return X + theta


def conditional(x, rng):
    return rng.normal()


def identity(x, *args):
    return x


def jacobian(x, *args):
    return np.eye(1)


_BOUNDS = (-1.0, 1.0)
_BOX = {"n_var": 2, "bounds": _BOUNDS}


# Keyword arguments that make a small, fast instance.
ARGUMENTS = {
    "signal.SOSFilter": {"sos": np.array([[1.0, 0, 0, 1.0, 0, 0]])},
    "cross_decomposition.CCA": {"n_components": 1},  # its data has one target
    "cross_decomposition.PLSCanonical": {"n_components": 1},  # its data has one target
    "decomposition.LatentDirichletAllocation": {"n_components": 3, "max_iter": 5, "random_state": 0},
    "ensemble.ExtraTreesRegressor": {"n_estimators": 5},
    "feature_selection.Boruta": {"n_iter": 5},
    "tsclass.RocketClassifier": {"n_kernels": 50},
    "tsclass.MiniRocket": {"n_features": 168},
    "tsclass.MiniRocketClassifier": {"n_features": 168},
    "graph.DeepWalk": {"n_dim": 8, "walk_length": 10, "n_walks": 2, "n_epochs": 1},
    "inference.GPLVM": {"n_iter": 10},
    "manifold.TSNEBarnesHut": {"max_iter": 50},
    "manifold.UMAP": {"n_epochs": 20},
    "metric_learning.LMNN": {"max_iter": 10},
    "nonparametric.BARTRegressor": {"n_trees": 5, "n_draws": 20, "burn_in": 10},
    "cluster.KMeans": {"n_clusters": 3},
    "cluster.MiniBatchKMeans": {"n_clusters": 3},
    "decomposition.FastICA": {"n_components": 2},
    "decomposition.KernelPCA": {"n_components": 2},
    "decomposition.NMF": {"n_components": 2, "max_iter": 20, "random_state": 0},
    "decomposition.PCA": {"n_components": 2},
    "decomposition.TruncatedSVD": {"n_components": 2},
    "ensemble.AdaBoostClassifier": {"n_estimators": 5},
    "ensemble.BaggingClassifier": {"n_estimators": 5},
    "ensemble.ExtraTreesClassifier": {"n_estimators": 5},
    "ensemble.GradientBoostingClassifier": {"n_estimators": 5},
    "ensemble.GradientBoostingRegressor": {"n_estimators": 5},
    "ensemble.HistGradientBoostingClassifier": {"max_iter": 5},
    "ensemble.HistGradientBoostingRegressor": {"max_iter": 5},
    "ensemble.RandomForestClassifier": {"n_estimators": 5},
    "ensemble.RandomForestRegressor": {"n_estimators": 5},
    "feature_selection.SelectKBest": {"score_func": f_classif, "k": 2},
    "kernel_approximation.Nystroem": {"n_components": 10},
    "mixture.BayesianGaussianMixture": {"n_components": 2},
    "mixture.GaussianMixture": {"n_components": 2},
    "nn.MLPClassifier": {"max_iter": 5},
    "nn.MLPRegressor": {"max_iter": 5},
    "outlier.IsolationForest": {"n_estimators": 10},
    "random_projection.GaussianRandomProjection": {"n_components": 2},
    "calibration.CalibratedClassifierCV": {"estimator": LogisticRegression()},
    "encoders.CyclicalEncoder": {"period": 12},
    "ensemble.BayesianCommitteeMachine": {"estimators": _regressors()},
    "ensemble.BayesianModelAveraging": {"estimators": _regressors()},
    "ensemble.EnsembleSelectionClassifier": {"estimators": _classifiers()},
    "ensemble.EnsembleSelectionRegressor": {"estimators": _regressors()},
    "ensemble.FeatureWeightedLinearStacking": {"estimators": _regressors()},
    "ensemble.KNORA": {"estimators": _classifiers()},
    "ensemble.StackingClassifier": {"estimators": _named(_classifiers())},
    "ensemble.StackingRegressor": {"estimators": _named(_regressors())},
    "ensemble.SuperLearner": {"estimators": _regressors()},
    "ensemble.VotingClassifier": {"estimators": _named(_classifiers())},
    "ensemble.VotingRegressor": {"estimators": _named(_regressors())},
    "evolutionary.CompactGA": {"n_bits": 8},
    "evolutionary.GAFeatureSelector": {"estimator": LogisticRegression(), "population_size": 6, "n_generations": 3},
    "evolutionary.GASearchCV": {"estimator": LogisticRegression(),
                                "param_space": {"C": (0.1, 10.0)}, "population_size": 6, "n_generations": 3},
    "evolutionary.NEAT": {"n_inputs": 4, "n_outputs": 1},
    "evolutionary.UMDA": {"n_bits": 8},
    "fairness.ExponentiatedGradientReduction": {"estimator": LogisticRegression()},
    "fairness.ThresholdOptimizer": {"estimator": LogisticRegression()},
    "feature_selection.RFE": {"estimator": Ridge()},
    "feature_selection.RFECV": {"estimator": Ridge()},
    "feature_selection.SelectFromModel": {"estimator": Ridge()},
    "feature_selection.SequentialFeatureSelector": {"estimator": Ridge()},
    "inference.APS": {"estimator": LogisticRegression()},
    "inference.ConformalClassifier": {"estimator": LogisticRegression()},
    "inference.ConformalRegressor": {"estimator": Ridge()},
    "inference.DeepEnsemble": {"estimator": Ridge()},
    "inference.EnbPI": {"estimator": Ridge()},
    "inference.JackknifePlus": {"estimator": Ridge()},
    "inference.RAPS": {"estimator": LogisticRegression()},
    "inference.VennAbersCalibrator": {"estimator": LogisticRegression()},
    "model_selection.BOHBSearchCV": {"estimator": LogisticRegression(),
                                     "param_distributions": {"C": [0.1, 1.0, 10.0]}},
    "model_selection.GridSearchCV": {"estimator": LogisticRegression(),
                                     "param_grid": {"C": [0.1, 1.0]}},
    "model_selection.HalvingGridSearchCV": {"estimator": LogisticRegression(),
                                            "param_grid": {"C": [0.1, 1.0]}},
    "model_selection.HyperbandSearchCV": {"estimator": LogisticRegression(),
                                          "param_distributions": {"C": [0.1, 1.0, 10.0]}},
    "model_selection.RandomizedSearchCV": {"estimator": LogisticRegression(),
                                           "param_distributions": {"C": [0.1, 1.0, 10.0]}},
    "model_selection.TPESearchCV": {"estimator": LogisticRegression(),
                                    "param_distributions": {"C": [0.1, 1.0, 10.0]}},
    # the check data has rows of 4 values, which are images of 2 x 2 pixels
    "image.PCANet": {"n_filters": (2, 2), "patch_size": 3, "block_size": 2},
    "multiclass.ClassifierChain": {"estimator": LogisticRegression()},
    "multiclass.MultiOutputClassifier": {"estimator": LogisticRegression()},
    "multiclass.MultiOutputRegressor": {"estimator": Ridge()},
    "multiclass.OneVsOneClassifier": {"estimator": LogisticRegression()},
    "multiclass.OneVsRestClassifier": {"estimator": LogisticRegression()},
    "multiclass.OutputCodeClassifier": {"estimator": LogisticRegression()},
    "pipeline.ColumnTransformer": {"transformers": [("scale", StandardScaler(), [0, 1])]},
    "pipeline.FeatureUnion": {"transformer_list": [("scale", StandardScaler()),
                                                   ("minmax", MinMaxScaler())]},
    "pipeline.Pipeline": {"steps": [("scale", StandardScaler()), ("pca", PCA(n_components=2)),
                                    ("lr", LogisticRegression())]},
    "rl.ActorCritic": {"n_features": 4, "n_actions": 2},
    "rl.EXP3": {"n_arms": 3},
    "rl.EpsilonGreedy": {"n_arms": 3},
    "rl.ExpectedSARSA": {"n_states": 5, "n_actions": 2},
    "rl.LinUCB": {"n_arms": 3, "n_features": 4},
    "rl.QLearning": {"n_states": 5, "n_actions": 2},
    "rl.REINFORCE": {"n_features": 4, "n_actions": 2},
    "rl.SARSA": {"n_states": 5, "n_actions": 2},
    "rl.ThompsonSampling": {"n_arms": 3},
    "rl.UCB1": {"n_arms": 3},
    "semi_supervised.SelfTrainingClassifier": {"estimator": LogisticRegression()},
    "streaming.Hedge": {"n_experts": 3},
    "timeseries.MSTL": {"periods": [7]},
    "text.PLSA": {"n_topics": 2, "max_iter": 5, "random_state": 0},
    "decomposition.SparseCoder": {"dictionary": np.eye(4)},
    "embed.metapath2vec": {"metapath": ["a", "b", "a"], "n_walks": 2, "walk_length": 10},
    "nn.KnowledgeDistillation": {
        "student": Sequential(Linear(4, 8, rng=0), ReLU(), Linear(8, 3, rng=0)),
        "teacher": Linear(4, 3, rng=0), "epochs": 3},
    "nn.MAF": {"n_features": 4, "n_transforms": 2, "hidden": (8,), "n_epochs": 5},
    "embed.struc2vec": {"n_walks": 2, "walk_length": 10, "epochs": 1},
    "embed.FastText": {"epochs": 2},
    "recommend.GRU4Rec": {"n_items": 10, "epochs": 2},
    "topic.LatentDirichletAllocation": {"n_topics": 2, "n_iter": 20, "random_state": 0},
    "tsclass.Rocket": {"n_kernels": 50},
    "embed.LorentzEmbedding": {"epochs": 10},
    "embed.PoincareEmbedding": {"epochs": 10},
    "tsclass.ShapeletTransform": {"n_shapelets": 10},
    "tsclass.ShapeletTransformClassifier": {"n_shapelets": 10, "n_estimators": 10},
    "evolutionary.AgeFitnessParetoOptimization": {"fitness": sphere, **_BOX},
    "evolutionary.CooperativeCoevolution": {"fitness": sphere, **_BOX},
    "evolutionary.GrammaticalEvolution": {"grammar": {"<e>": [["x"], ["<e>", "+", "<e>"]]},
                                          "fitness": sphere},
    "evolutionary.GreyWolfOptimizer": {"fitness": sphere, **_BOX},
    "evolutionary.HarmonySearch": {"fitness": sphere, **_BOX},
    "evolutionary.MOEAD": {"objectives": [sphere, sphere], **_BOX},
    "evolutionary.MemeticAlgorithm": {"fitness": sphere, **_BOX},
    "evolutionary.SHADE": {"fitness": sphere, **_BOX},
    "evolutionary.SPEA2": {"objectives": [sphere, sphere], **_BOX},
    "evolutionary.SurrogateAssistedEA": {"fitness": sphere, **_BOX},
    "evolutionary.WhaleOptimization": {"fitness": sphere, **_BOX},
    "inference.ABC": {"prior_sampler": prior_sampler, "simulator": shifted_check_table,
                      "epsilon": 10.0, "n_accept": 20, "max_trials": 2000},
    "inference.BayesianOptimization": {"func": sphere, "bounds": np.array([[-1.0, 1.0]])},
    "inference.DeterminantalPointProcess": {"L": np.eye(4)},
    "inference.EnsembleKalmanFilter": {"transition": identity, "observation": identity,
                                       "process_cov": np.eye(1), "obs_cov": np.eye(1)},
    "inference.GibbsSampler": {"conditional_samplers": [conditional, conditional]},
    "inference.HamiltonianMC": {"log_prob": neg_sphere, "grad_log_prob": grad_neg_sphere},
    "inference.MeanFieldVI": {"log_prob": neg_sphere, "dim": 2, "n_iter": 20},
    "inference.MetropolisHastings": {"log_prob": neg_sphere},
    "inference.MondrianConformalRegressor": {"estimator": Ridge(), "group_fn": group},
    "inference.NUTS": {"log_prob": neg_sphere, "grad_log_prob": grad_neg_sphere},
    "inference.NestedSampling": {"log_likelihood": neg_sphere,
                                 "bounds": np.array([[-1.0, 1.0], [-1.0, 1.0]])},
    "inference.RaoBlackwellisedParticleFilter": {"A": np.eye(1), "modes": [np.eye(1)],
                                                 "process_cov": np.eye(1), "obs_cov": np.eye(1)},
    "inference.SVGD": {"grad_log_prob": grad_neg_sphere},
    "inference.SequentialMonteCarlo": {"log_prior": neg_sphere, "log_likelihood": neg_sphere,
                                       "dim": 2, "n_particles": 20, "n_steps": 3},
    "inference.SliceSampler": {"log_prob": neg_sphere},
    "nonparametric.NonlinearLeastSquares": {"model": linear, "p0": np.zeros(5)},
    "pgm.GaussianBayesianNetwork": {"structure": {"a": [], "b": ["a"]}},
    "timeseries.ExtendedKalmanFilter": {"f": identity, "h": identity, "F_jac": jacobian,
                                        "H_jac": jacobian, "Q": np.eye(1), "R": np.eye(1),
                                        "x0": np.zeros(1)},
    "timeseries.KalmanFilter": {"F": np.eye(1), "H": np.eye(1), "Q": np.eye(1), "R": np.eye(1)},
    "timeseries.ParticleFilter": {"transition": identity, "likelihood": identity},
    "timeseries.UnscentedKalmanFilter": {"f": identity, "h": identity, "Q": np.eye(1),
                                         "R": np.eye(1), "x0": np.zeros(1)},
}


def first_failure(name, cls):
    """Run ``check_estimator`` on the test instance of ``cls``.

    Return None when every check passes, else ``{"check": ..., "error": ...}``
    for the first check that fails. The error is the exception type and the
    first line of its text.
    """
    estimator = cls(**ARGUMENTS.get(name, {}))
    for _, check in check_estimator(estimator, generate_only=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                check(cls.__name__, estimator)
            except Exception as exc:
                text = str(exc).strip() or type(exc).__name__
                line = f"{type(exc).__name__}: {text.splitlines()[0]}"
                return {"check": check.__name__, "error": line[:160]}
    return None


if __name__ == "__main__":
    NAMES.write_text("".join(line + "\n" for line in registry_lines()), encoding="utf-8")
