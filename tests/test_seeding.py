"""A seed is one stream: layers draw different weights, and only the seed decides a result."""
import copy
import importlib
import inspect
import itertools
import os
import pickle
import pkgutil
import subprocess
import sys

import numpy as np
import pytest

import nupyml
from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.hmm import GaussianHMM, HiddenSemiMarkovModel, MultinomialHMM
from nupyml.mixture import GaussianMixture
from nupyml.registry import all_estimators, all_modules
from nupyml.timeseries import DeepAR

from persistence_cases import same
from seeding_cases import FUNCTIONS, UNLISTED, check_arguments, draw_methods, run, snapshot

# Arguments with equal sizes where the class permits it, so equal shapes are frequent.
_AE = {"n_features": 4, "latent_dim": 4, "hidden": (4, 4)}
_NET = {"n_features": 4, "hidden": (4, 4)}
MODULES = {
    "gnn.APPNP": {"in_features": 4, "hidden": 4, "n_classes": 4},
    "gnn.ChebConv": {"in_features": 4, "out_features": 4},
    "gnn.GAT": {"in_features": 4, "hidden": 4, "n_classes": 4, "n_layers": 3},
    "gnn.GCN": {"in_features": 4, "hidden": 4, "n_classes": 4, "n_layers": 3},
    "gnn.GCNLayer": {"in_features": 4, "out_features": 4},
    "gnn.GATLayer": {"in_features": 4, "out_features": 4},
    "gnn.GraphSAGELayer": {"in_features": 4, "out_features": 4},
    "gnn.GraphSAGE": {"in_features": 4, "hidden": 4, "n_classes": 4, "n_layers": 3},
    "gnn.RGCNLayer": {"in_features": 4, "out_features": 4, "n_relations": 4, "n_bases": 4},
    "gnn.SGC": {"in_features": 4, "out_features": 4},
    "nn.AffineCoupling": {"dim": 4, "mask": [1, 0, 1, 0], "hidden": (4, 4)},
    "nn.ArcFaceLoss": {"in_features": 4, "n_classes": 4},
    "nn.AutoEncoder": _AE,
    "nn.BYOL": {**_NET, "embed_dim": 4, "proj_dim": 4},
    "nn.BarlowTwins": {**_NET, "embed_dim": 4},
    "nn.Bidirectional": {"input_size": 4, "hidden_size": 4},
    "nn.CapsuleLayer": {"n_in": 4, "d_in": 4, "n_out": 4, "d_out": 4},
    "nn.CausalConv1d": {"in_ch": 4, "out_ch": 4, "kernel_size": 2},
    "nn.CausalLanguageModel": {"vocab_size": 8, "embed_dim": 8, "num_heads": 2, "max_len": 8},
    "nn.CenterLoss": {"n_classes": 4, "n_features": 4},
    "nn.ConditionalNeuralProcess": {"x_dim": 2, "y_dim": 2, "hidden": 4, "r_dim": 4},
    "nn.ConditionalVAE": {**_AE, "n_classes": 4},
    "nn.Conv2d": {"in_channels": 4, "out_channels": 4, "kernel_size": 3},
    "nn.CosFaceLoss": {"in_features": 4, "n_classes": 4},
    "nn.DDPM": _NET,
    "nn.AttentionMILPooling": {"in_features": 4, "attention_size": 4, "gated": True},
    "nn.DeepSets": {"in_dim": 4, "hidden": 4, "out_dim": 4},
    "nn.DenoisingAutoEncoder": _AE,
    "nn.DifferentiableNeuralComputer": {"n_slots": 4, "slot_dim": 4, "input_dim": 4,
                                        "controller_dim": 4},
    "nn.Discriminator": _NET,
    "nn.Dropout": {},
    "nn.Embedding": {"num_embeddings": 4, "embedding_dim": 4},
    "nn.EnergyBasedModel": {"dim": 4, "hidden": 4},
    "nn.FiLM": {"condition_features": 4, "num_features": 4},
    "nn.GAN": {**_NET, "latent_dim": 4},
    "nn.FastGRNN": {"input_size": 4, "hidden_size": 4},
    "nn.FastGRNNCell": {"input_size": 4, "hidden_size": 4},
    "nn.GATv2": {"in_dim": 4, "out_dim": 4},
    "nn.GIN": {"in_dim": 4, "hidden": 4, "n_layers": 3},
    "nn.GRU": {"input_size": 4, "hidden_size": 4},
    "nn.Generator": {**_NET, "latent_dim": 4},
    "nn.Glow": {"dim": 4, "hidden": 4},
    "nn.GraphTransformer": {"dim": 4},
    "nn.GumbelSoftmax": {},
    "nn.HighwayNetwork": {"dim": 4},
    "nn.HyperNetwork": {"context_dim": 4, "in_dim": 4, "out_dim": 4, "hidden": 4},
    "nn.KAN": {"in_dim": 4, "out_dim": 4},
    "nn.LeNet5": {"n_classes": 4},
    "nn.LSTM": {"input_size": 4, "hidden_size": 4},
    "nn.Linear": {"in_features": 4, "out_features": 4},
    "nn.LinearAttention": {"embed_dim": 4},
    "nn.MADE": {"n_features": 4, "hidden": (4, 4)},
    "nn.MAF": {"n_features": 4, "n_transforms": 3, "hidden": (4, 4)},
    "nn.MaskedAutoEncoder": {**_NET, "embed_dim": 4},
    "nn.MaskedLinear": {"in_features": 4, "out_features": 4},
    "nn.Maxout": {"in_features": 4, "out_features": 4},
    "nn.MixtureDensityNetwork": {"in_dim": 4, "n_components": 4, "hidden": 4},
    "nn.MultiHeadAttention": {"embed_dim": 4, "num_heads": 2},
    "nn.NeuralODE": {"dim": 4, "hidden": 4},
    "nn.NeuralSplineFlow": {"dim": 4, "hidden": 4},
    "nn.NeuralTuringMachine": {"n_slots": 4, "slot_dim": 4, "input_dim": 4,
                               "controller_dim": 4},
    "nn.NoisePredictor": {**_NET, "time_dim": 4},
    "nn.PointNet": {"point_dim": 4, "n_classes": 4, "hidden": 4},
    "nn.PointerNetwork": {"hidden": 4},
    "nn.ProxyAnchorLoss": {"n_classes": 4, "dim": 4},
    "nn.RNN": {"input_size": 4, "hidden_size": 4},
    "nn.RealNVP": {"dim": 4, "hidden": (4, 4)},
    "nn.RelativePositionAttention": {"dim": 4, "max_len": 4},
    "nn.ResidualBlock": {"dim": 4, "hidden": 4},
    "nn.SequenceTagger": {"num_words": 4, "num_labels": 4, "embed_dim": 4, "hidden_size": 4,
                          "num_chars": 4, "char_dim": 4, "char_filters": 4},
    "nn.SetTransformer": {"in_dim": 4, "embed_dim": 4, "num_heads": 2, "out_dim": 4},
    "nn.SimCLR": {**_NET, "embed_dim": 4, "proj_dim": 4},
    "nn.SimSiam": {"in_dim": 4, "hidden": 4, "proj_dim": 4},
    "nn.SoftTripleLoss": {"n_classes": 4, "dim": 4},
    "nn.SparseAutoEncoder": _AE,
    "nn.SpectralNorm": {"layer": nn.Linear(4, 4, rng=0)},
    "nn.SpatialTransformer": {"in_h": 4, "in_w": 4},
    "nn.SqueezeExcitation": {"channels": 4, "reduction": 1},
    "nn.StateSpaceModel": {"in_dim": 4, "state_dim": 4, "out_dim": 4},
    "nn.StochasticDepth": {"block": nn.ReLU()},
    "nn.SwiGLU": {"dim": 4, "hidden_dim": 4},
    "nn.TemporalConvNet": {"in_ch": 4, "channels": 4},
    "nn.TransformerDecoderLayer": {"embed_dim": 4, "num_heads": 2, "ff_dim": 4},
    "nn.TransformerEncoderLayer": {"embed_dim": 4, "num_heads": 2, "ff_dim": 4},
    "nn.VAE": _AE,
    "nn.VGAE": {"in_dim": 4, "hidden": 4, "latent": 4},
    "nn.VQVAE": {"n_features": 4, "code_dim": 4, "n_codes": 4, "hidden": (4, 4)},
    "nn.VectorQuantizer": {"n_codes": 4, "code_dim": 4},
    "nn.VisionTransformer": {"img_size": 4, "patch_size": 2, "n_classes": 4, "embed_dim": 8,
                             "n_heads": 2},
    "nn.WARPLoss": {},
    "nn.WaveNet": {"in_ch": 4, "residual_ch": 4, "skip_ch": 4, "out_ch": 4},
}
# The target path of BYOL starts as a copy of the online path.
COPIES = {"nn.BYOL": "target"}

SEEDED = {name: cls for name, cls in all_modules()
          if {"rng", "random_state"} & set(inspect.signature(cls).parameters)}


def build(name, seed):
    cls = SEEDED[name]
    keyword = "rng" if "rng" in inspect.signature(cls).parameters else "random_state"
    # a normalisation layer changes the layer that it wraps
    return cls(**copy.deepcopy(MODULES[name]), **{keyword: seed})


def test_every_seeded_module_has_arguments():
    missing, stale = sorted(set(SEEDED) - set(MODULES)), sorted(set(MODULES) - set(SEEDED))
    assert not missing and not stale, (
        f"MODULES in tests/test_seeding.py: add the arguments of {missing}, remove {stale}")


def same_stream(a, b):
    """True when the first draws of one array are a multiple of those of the other."""
    n = min(a.size, b.size)
    a, b = a.ravel()[:n], b.ravel()[:n]
    return n > 2 and np.isclose(abs(a @ b), np.linalg.norm(a) * np.linalg.norm(b),
                                rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", sorted(MODULES))
def test_one_seed_gives_each_parameter_its_own_draws(name):
    # zero and constant initial values are not random draws
    drawn = [(path, p.data) for path, p in build(name, 0).named_parameters()
             if np.ptp(p.data) > 0 and not path.startswith(COPIES.get(name, " "))]
    repeated = [(p, q) for (p, a), (q, b) in itertools.combinations(drawn, 2) if same_stream(a, b)]
    assert not repeated


@pytest.mark.parametrize("name", sorted(MODULES))
def test_a_module_draws_from_one_generator(name):
    model = build(name, 0)
    held = {id(v): v for m in model.modules() for v in vars(m).values()
            if isinstance(v, np.random.RandomState)}
    assert len(held) <= 1
    # a generator for later noise continues the stream of the weights, not a copy of it
    if any(np.ptp(p.data) > 0 for p in model.parameters()):
        fresh = snapshot(np.random.RandomState(0))
        assert not any(same(snapshot(g), fresh) for g in held.values())


# Initial values that spread over a range and are not draws: the identity transform, the
# means of the mixture, the time constants of the state-space model and the weight of the
# layer that SpectralNorm wraps.
FIXED = {"nn.SpatialTransformer": {"loc.bias"},
         "nn.MixtureDensityNetwork": {"mu.bias"}, "nn.StateSpaceModel": {"a.bias"},
         "nn.SpectralNorm": {"weight"}}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_two_seeds_give_a_module_different_weights(name):
    first, second = (dict(build(name, seed).named_parameters()) for seed in (0, 1))
    equal = [path for path, p in first.items()
             if np.ptp(p.data) > 0 and path not in FIXED.get(name, ())
             and np.array_equal(p.data, second[path].data)]
    assert not equal


def under_two_global_seeds(make):
    """The result of ``make`` under two global seeds, and the calls that moved the global state."""
    results, moved = [], 0
    for global_seed in (1, 2):
        np.random.seed(global_seed)
        before = snapshot(np.random.get_state())
        results.append(make())
        moved += not same(before, snapshot(np.random.get_state()))
    return results, moved


@pytest.mark.parametrize("name", sorted(MODULES))
def test_only_the_seed_decides_a_module(name):
    def made():
        model = build(name, 0)
        # a conditional model samples for given labels, and is not called
        drawn = [method(3) for _, method in draw_methods(model)]
        return snapshot((model.state_dict(), drawn))

    (first, second), moved = under_two_global_seeds(made)
    assert same(first, second) and not moved


ESTIMATORS = dict(all_estimators())

# Estimators that the check data cannot run.
NOT_RUN = {
    "pgm.MarkovRandomField": "has no fit: it is built from factors, not from data",
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(set(ESTIMATORS) - set(NOT_RUN)))
def test_only_the_seed_decides_a_fit(name):
    (first, second), moved = under_two_global_seeds(lambda: run(name, ESTIMATORS[name]))
    assert same(first, second) and not moved


def public_functions():
    """The public functions of the subpackages, by ``<subpackage>.<name>``."""
    found = {}
    for info in pkgutil.iter_modules(nupyml.__path__):
        module = importlib.import_module(f"nupyml.{info.name}")
        for attr in module.__dict__.get("__all__", ()):
            value = getattr(module, attr)
            if inspect.isfunction(value) and value not in found.values():
                found[f"{info.name}.{attr}"] = value
    return found


def takes_a_seed(function):
    return bool({"rng", "random_state", "seed"} & set(inspect.signature(function).parameters))


def seeded_functions():
    """The public functions of the subpackages that take a seed."""
    found = {name for name, f in public_functions().items() if takes_a_seed(f)}
    return found - {"utils.check_random_state"}


def test_every_seeded_function_has_a_call():
    public = seeded_functions()
    missing, stale = sorted(public - set(FUNCTIONS)), sorted(set(FUNCTIONS) - public)
    assert not missing and not stale, (
        f"FUNCTIONS in tests/seeding_cases.py: add a call of {missing}, remove {stale}")


CALLS = {**FUNCTIONS, **UNLISTED}


@pytest.mark.parametrize("seed", [0, 5])
@pytest.mark.parametrize("name", sorted(CALLS))
def test_only_the_seed_decides_a_call(name, seed):
    (first, second), moved = under_two_global_seeds(lambda: snapshot(CALLS[name](seed)))
    assert same(first, second) and not moved


def required(function):
    return [p.name for p in inspect.signature(function).parameters.values()
            if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]


# A parameter that the check data holds no value for. A function that needs one of these
# is not called. A function with any other unknown parameter fails the test.
_NO_DATA = {
    "a function": """f fn grad grad_f grad_fn jacobian hessp prox prox_f prox_fs prox_g
        residuals score_fn scoring constraint constraint_jac eq_constraint eq_jac
        linear_oracle smooth_grad smooth_hess subgrad survival_pred_fn""",
    "a model, an estimator or another object of the library": """model model_control
        model_treated models estimator tagger obj module kernel""",
    "a file, a name or an export input": """path path_or_model name names language
        example_inputs vocabulary row weights""",
    "a matrix, a tensor or a factor of a given meaning": """A1 A2 A_ub D1 D2 K Kt L P R S W
        X_binned X_pool X_source X_target X_test X_train Xs Xt Y b_ub c cores core
        matrices matrix tensor shape mode rank ranks max_rank q v""",
    "a graph, a flow, a model of factors or a set system": """sink capacity graph graphs factors sets""",
    "an image, or a part or a setting of one": """area bg_seeds boxes desc1 desc2 dst edges
        fg_seeds frame1 frame2 frequency glcm hash1 hash2 hit ii img1 img2 init_snake lab lap
        marker markers mask points pts1 pts2 radii response src template x1 y0 n_seams""",
    "a signal, a filter or a series setting": """coeffs cutoff delays down up length order
        period sensors series sos width lsf knots r xi""",
    "text, a sequence, a corpus or transactions": """array candidate context corpus corpus_a
        corpus_b counts doc1 doc2 documents embeddings hypothesis max_len ngram senses sequence
        sequences start tokens topics transactions vocab frequencies external_utility
        frequent_itemsets min_utility""",
    "predictions, labels or scores of another form": """confidence correct deviation distributions
        errors estimate events durations times risk risk_scores survival_pred t log_probs
        logits logvar mu pred pred_a pred_b pred_decision probs forecast_samples
        base_forecasts score_a score_b target y2 relevance relevances list_of_relevances
        relevant similarity table data resid losses lambdas""",
    "ratings, rankings or games": """opponent_deviations opponent_ratings rating rating_a
        rating_b ratings rankings responses team_a team_b wins""",
    "logged actions, rewards, policies or groups of a study": """actions rewards dones values
        logged_propensity logging_policy target_policy target_propensity treatment features
        y_control_post y_control_pre y_treated_post y_treated_pre y_source y_train y_test""",
    "a number or an object that sets the problem": """alpha delta n n_bins n_features n_samples
        T tau thresh dim max_norm params inputs task_grads bundles bin_edges cost
        param_name param_range feature feature_a feature_b objectives""",
    "a name with another meaning in each function": """a b gamma k query reference source window
        x0 y1""",
}
NO_DATA = {p: reason for reason, names in _NO_DATA.items() for p in names.split()}


def unknown_parameters(function):
    """The required parameters that are in neither the check data nor ``NO_DATA``."""
    return [p for p in required(function)
            if p not in NO_DATA and check_arguments([p]) is None]


def test_each_parameter_of_a_function_has_data_or_a_reason():
    functions = {name: f for name, f in public_functions().items() if not takes_a_seed(f)}
    unknown = {name: unknown_parameters(f) for name, f in functions.items()
               if unknown_parameters(f)}
    assert not unknown, f"give check_arguments a value, or NO_DATA a reason: {unknown}"
    stale = set(NO_DATA) - {p for f in functions.values() for p in required(f)}
    assert not stale and not [p for p in NO_DATA if check_arguments([p]) is not None], stale


# A function without a seed runs when the check data holds each argument that it needs.
UNSEEDED = {name: f for name, f in public_functions().items()
            if not takes_a_seed(f) and check_arguments(required(f)) is not None}

# The check data has the parameter names of these functions, but not the values.
_CANNOT = {
    "negative features": ["feature_selection.chi2"],
    "one label for each node": ["graph.modularity"],
    "three colour channels": [f"image.{n}" for n in (
        "rgb_to_gray", "rgb_to_hsv", "hsv_to_rgb", "rgb_to_ycbcr", "ycbcr_to_rgb",
        "rgb_to_lab")],
    "one column of binary probabilities": ["metrics.brier_score_loss",
                                           "metrics.calibration_curve"],
    "one column of scores for each class": ["metrics.top_k_accuracy_score"],
    "label sequences": ["metrics.chunk_f1"],
    "integer columns": ["pgm.chow_liu", "pgm.hill_climb_structure"],
    "a signal longer than 90 samples": [f"signal.{n}" for n in (
        "stft", "spectrogram", "mel_spectrogram", "mfcc", "plp", "detect_endpoints", "yin")],
    "two or more groups as separate arguments": [
        "stats.kruskal_wallis", "stats.levene", "stats.bartlett", "utils.unique_labels"],
    "a long text": ["text.text_tiling"],
    "sentences as strings": ["text.luhn_scores", "text.luhn_summary"],
    "two strings": ["text.normalized_compression_distance"],
}
NOT_CALLED = {name: reason for reason, names in _CANNOT.items() for name in names}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(set(UNSEEDED) - set(NOT_CALLED)))
def test_two_calls_of_a_function_agree(name):
    function = UNSEEDED[name]
    (first, second), moved = under_two_global_seeds(
        lambda: snapshot(function(*check_arguments(required(function)))))
    assert same(first, second) and not moved


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(NOT_CALLED))
def test_a_function_that_is_not_called_cannot_run(name):
    with pytest.raises(Exception):
        UNSEEDED[name](*check_arguments(required(UNSEEDED[name])))


def test_the_seed_of_a_forecaster_decides_its_paths():
    model = DeepAR(epochs=2, random_state=0).fit(np.sin(np.arange(40.0)))
    paths = model.forecast(3, n_samples=4)[1]
    np.random.seed(1)
    assert np.array_equal(model.forecast(3, n_samples=4)[1], paths)
    assert np.array_equal(model.forecast(3, n_samples=4, random_state=0)[1], paths)
    assert not np.array_equal(model.forecast(3, n_samples=4, random_state=1)[1], paths)


def _mixture():
    return GaussianMixture(2, random_state=0).fit(np.random.RandomState(0).normal(size=(40, 2)))


def _gaussian_hmm():
    return GaussianHMM(2, random_state=0).fit(np.random.RandomState(0).normal(size=(40, 2)))


def _multinomial_hmm():
    return MultinomialHMM(2, random_state=0).fit(np.random.RandomState(0).randint(0, 3, 40))


def _semi_markov():
    X = np.random.RandomState(0).normal(size=(40, 2))
    return HiddenSemiMarkovModel(2, random_state=0).fit(X)


@pytest.mark.parametrize("make", [_mixture, _gaussian_hmm, _multinomial_hmm, _semi_markov])
def test_the_seed_of_a_model_decides_its_samples(make):
    model = make()
    drawn = snapshot(model.sample(20))
    np.random.seed(1)
    assert same(snapshot(model.sample(20)), drawn)
    assert same(snapshot(model.sample(20, random_state=0)), drawn)
    assert not same(snapshot(model.sample(20, random_state=1)), drawn)


@pytest.mark.parametrize("cls", [nn.EnergyBasedModel, nn.Glow, nn.RealNVP])
def test_the_generator_of_a_network_decides_its_samples_and_its_loss(cls):
    def drawn():
        model = cls(2, rng=0)
        outputs = [model.sample(3), model.sample(3)]
        if cls is nn.EnergyBasedModel:
            outputs.append(model.loss(np.ones((4, 2))).data)
        return snapshot([o.data if isinstance(o, Tensor) else o for o in outputs])

    np.random.seed(1)
    first = drawn()
    np.random.seed(2)
    assert same(drawn(), first)
    # the generator goes on, so a second call gives new draws
    assert not same(first[0], first[1])
    # an explicit seed wins
    model = cls(2, rng=0)
    np.testing.assert_array_equal(model.sample(3, rng=4), model.sample(3, rng=4))
    if cls is nn.EnergyBasedModel:
        x = np.ones((4, 2), "f4")
        assert model.loss(x, rng=4).data == model.loss(x, rng=4).data
        assert model.loss(x, rng=4).data != model.loss(x, rng=5).data
        # with no argument the loss goes on in the generator, as the samples do
        assert model.loss(x).data != model.loss(x).data


@pytest.mark.parametrize("cls", [nn.EnergyBasedModel, nn.Glow, nn.RealNVP])
def test_a_pickle_without_a_generator_draws_from_the_global_state(cls):
    old = cls(2, rng=0)
    del old._rng                 # the state that a version without the attribute wrote
    model = pickle.loads(pickle.dumps(old))
    np.random.seed(1)
    drawn = model.sample(3)
    np.testing.assert_array_equal(drawn, model.sample(3, rng=np.random.RandomState(1)))
    if cls is nn.EnergyBasedModel:
        assert np.isfinite(model.loss(np.ones((4, 2), "f4")).data)


def test_a_method_that_draws_with_a_size_is_found():
    class Model:
        def sample(self, x0, n_samples):
            pass

        def generate(self, max_len=20):
            pass

        def simulate(self, n):
            pass

        def draw(self, size):
            pass

        def rvs(self, n_samples=1):
            pass

    assert [name for name, _ in draw_methods(Model())] == ["generate", "simulate", "draw", "rvs"]


def test_the_hash_seed_does_not_order_the_pieces_of_a_tokenizer():
    code = ("from nupyml.text import UnigramTokenizer\n"
            "model = UnigramTokenizer(vocab_size=30, n_iter=2)\n"
            "print(list(model.fit(['the quick brown fox jumps over a lazy dog'] * 3).logp_.items()))")
    first, second = (subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60,
        env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2"))
    assert first == second


def test_the_networks_of_the_registry_data_are_the_same_in_each_process():
    code = ("from registry_cases import ARGUMENTS\n"
            "for name in ('student', 'teacher'):\n"
            "    network = ARGUMENTS['nn.KnowledgeDistillation'][name]\n"
            "    print([p.data.sum() for p in network.parameters()])")
    path = os.pathsep.join([os.path.dirname(__file__), *sys.path])
    first, second = (subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60,
        env={**os.environ, "PYTHONPATH": path}).stdout for _ in range(2))
    assert first == second


def test_a_parameter_without_data_or_a_reason_is_found():
    assert unknown_parameters(lambda X, model, a_new_name: None) == ["a_new_name"]
