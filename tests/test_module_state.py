"""Module discovery: parameters, children and buffers in state_dict, eval and save."""
import gc
import types

import numpy as np
import pytest

from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.nn import (
    GIN, KAN, MAF, MADE, VGAE, BYOL, DINOLoss, DeepSets, EnergyBasedModel,
    GATv2, Glow, HyperNetwork, NeuralODE, PointNet, RealNVP, SimSiam, WaveNet,
    Bidirectional, BarlowTwins, CapsuleLayer, CausalConv1d, GraphTransformer,
    HighwayNetwork, LinearAttention, ProxyAnchorLoss, SetTransformer,
    MaskedLinear, NeuralSplineFlow, PointerNetwork, SiameseNetwork,
    SpatialTransformer, StateSpaceModel, SqueezeExcitation, TemporalConvNet,
    VisionTransformer, CausalLanguageModel, NeuralTuringMachine,
    MixtureDensityNetwork, ConditionalNeuralProcess, RelativePositionAttention,
    DifferentiableNeuralComputer,
)
from nupyml.nn.flows import AffineCoupling
from nupyml.nn.module import Module, ModuleList, Parameter, Sequential


def rs(seed):
    return np.random.RandomState(seed)


TABLE = {
    "Linear": lambda s: nn.Linear(3, 4, rng=rs(s)),
    "Conv2d": lambda s: nn.Conv2d(2, 3, 3, rng=rs(s)),
    "LSTM": lambda s: nn.LSTM(3, 4, rng=rs(s)),
    "GRU": lambda s: nn.GRU(3, 4, rng=rs(s)),
    "FastGRNN": lambda s: nn.FastGRNN(3, 4, w_rank=2, rng=rs(s)),
    "MultiHeadAttention": lambda s: nn.MultiHeadAttention(8, 2, rng=rs(s)),
    "TransformerEncoderLayer": lambda s: nn.TransformerEncoderLayer(8, 2, rng=rs(s)),
    "Sequential": lambda s: Sequential(nn.Linear(3, 4, rng=rs(s)), nn.ReLU(), nn.Linear(4, 2, rng=rs(s + 1))),
    "ModuleList": lambda s: ModuleList([nn.Linear(3, 4, rng=rs(s)), nn.Linear(4, 2, rng=rs(s + 1))]),
    "BatchNorm1d": lambda s: nn.BatchNorm1d(3),
    "BatchNorm2d": lambda s: nn.BatchNorm2d(3),
    "MaskedLinear": lambda s: MaskedLinear(3, 4, rng=rs(s)),
    "MADE": lambda s: MADE(3, hidden=(6,), rng=rs(s)),
    "AffineCoupling": lambda s: AffineCoupling(4, [1, 0, 1, 0], hidden=(5,), rng=rs(s)),
    "RealNVP": lambda s: RealNVP(4, n_layers=2, hidden=(5,), rng=rs(s)),
    "DINOLoss": lambda s: DINOLoss(4),
    "CRF": lambda s: nn.CRF(3),
    "SequenceTagger": lambda s: nn.SequenceTagger(7, 3, embed_dim=4, hidden_size=3, num_layers=2, num_chars=5, char_dim=3, char_filters=4, rng=rs(s)),
    "Bidirectional": lambda s: Bidirectional(3, 4, rng=rs(s)),
    "BarlowTwins": lambda s: BarlowTwins(5, hidden=(6,), embed_dim=4, rng=rs(s)),
    "BYOL": lambda s: BYOL(5, hidden=(6,), embed_dim=4, proj_dim=3, rng=rs(s)),
    "CapsuleLayer": lambda s: CapsuleLayer(3, 4, 2, 3, rng=rs(s)),
    "CausalConv1d": lambda s: CausalConv1d(2, 3, 2, rng=rs(s)),
    "CausalLanguageModel": lambda s: CausalLanguageModel(vocab_size=11, embed_dim=8, num_heads=2, num_layers=2, max_len=16, rng=rs(s)),
    "ConditionalNeuralProcess": lambda s: ConditionalNeuralProcess(hidden=6, r_dim=5, rng=rs(s)),
    "AttentionMILPooling": lambda s: nn.AttentionMILPooling(3, 4, gated=True, rng=rs(s)),
    "DeepSets": lambda s: DeepSets(3, hidden=6, rng=rs(s)),
    "DifferentiableNeuralComputer": lambda s: DifferentiableNeuralComputer(n_slots=4, slot_dim=3, input_dim=3, controller_dim=6, rng=rs(s)),
    "EnergyBasedModel": lambda s: EnergyBasedModel(3, hidden=6, rng=rs(s)),
    "GATv2": lambda s: GATv2(3, 4, rng=rs(s)),
    "GIN": lambda s: GIN(3, hidden=5, n_layers=2, rng=rs(s)),
    "Glow": lambda s: Glow(4, n_flows=2, hidden=5, rng=rs(s)),
    "GraphTransformer": lambda s: GraphTransformer(4, rng=rs(s)),
    "HighwayNetwork": lambda s: HighwayNetwork(4, rng=rs(s)),
    "HyperNetwork": lambda s: HyperNetwork(3, 4, 2, hidden=5, rng=rs(s)),
    "KAN": lambda s: KAN(3, 2, n_basis=4, rng=rs(s)),
    "LinearAttention": lambda s: LinearAttention(4, rng=rs(s)),
    "MAF": lambda s: MAF(3, n_transforms=2, hidden=(5,), random_state=rs(s)),
    "MixtureDensityNetwork": lambda s: MixtureDensityNetwork(3, n_components=2, hidden=5, rng=rs(s)),
    "NeuralODE": lambda s: NeuralODE(3, hidden=5, rng=rs(s)),
    "NeuralSplineFlow": lambda s: NeuralSplineFlow(3, n_flows=2, n_bins=4, hidden=5, rng=rs(s)),
    "NeuralTuringMachine": lambda s: NeuralTuringMachine(n_slots=4, slot_dim=3, input_dim=3, controller_dim=6, rng=rs(s)),
    "PointerNetwork": lambda s: PointerNetwork(hidden=5, rng=rs(s)),
    "PointNet": lambda s: PointNet(point_dim=3, n_classes=2, hidden=6, rng=rs(s)),
    "ProxyAnchorLoss": lambda s: ProxyAnchorLoss(3, 4, rng=rs(s)),
    "RelativePositionAttention": lambda s: RelativePositionAttention(4, max_len=6, rng=rs(s)),
    "SetTransformer": lambda s: SetTransformer(3, embed_dim=8, num_heads=2, rng=rs(s)),
    "SiameseNetwork": lambda s: SiameseNetwork(nn.Linear(3, 4, rng=rs(s))),
    "SimSiam": lambda s: SimSiam(3, hidden=6, proj_dim=4, rng=rs(s)),
    "SpatialTransformer": lambda s: SpatialTransformer(4, 4, rng=rs(s)),
    "SqueezeExcitation": lambda s: SqueezeExcitation(4, rng=rs(s)),
    "StateSpaceModel": lambda s: StateSpaceModel(3, state_dim=4, rng=rs(s)),
    "TemporalConvNet": lambda s: TemporalConvNet(2, channels=4, n_layers=2, rng=rs(s)),
    "VGAE": lambda s: VGAE(3, hidden=5, latent=3, rng=rs(s)),
    "VisionTransformer": lambda s: VisionTransformer(8, 4, 2, embed_dim=8, depth=2, n_heads=2, rng=rs(s)),
    "WaveNet": lambda s: WaveNet(2, residual_ch=4, skip_ch=4, n_layers=2, rng=rs(s)),
}
# Classes whose seed does not change any array.
SEED_FREE = {"CRF", "BatchNorm1d", "BatchNorm2d", "DINOLoss"}
# BYOL trains only its online path, so parameters() is a subset of what is reachable.
SUBSET = {"BYOL"}
SKIP_TYPES = (type, types.FunctionType, types.ModuleType, types.BuiltinFunctionType,
              types.MethodType, np.ndarray, Tensor)


def reachable(root, kind):
    """Every `kind` instance reachable from root by referents, found without Module code."""
    seen, found, stack = set(), {}, [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, kind):
            found[id(obj)] = obj
        if isinstance(obj, SKIP_TYPES) or isinstance(obj, (str, bytes, int, float, bool, np.random.RandomState)):
            continue
        stack.extend(gc.get_referents(obj))
    return found


def test_batchnorm_running_statistics_round_trip():
    bn = nn.BatchNorm1d(3)
    bn(Tensor(rs(0).normal(5, 2, (64, 3))))
    bn2 = nn.BatchNorm1d(3)
    bn2.load_state_dict(bn.state_dict())
    bn.eval()
    bn2.eval()
    x = rs(1).normal(5, 2, (4, 3))
    assert np.array_equal(bn(Tensor(x)).data, bn2(Tensor(x)).data)
    assert set(bn.state_dict()) == {"weight", "bias", "running_mean", "running_var"}


def test_causal_language_model_state_and_eval():
    m = CausalLanguageModel(vocab_size=11, embed_dim=8, num_heads=2, num_layers=2,
                            max_len=16, rng=rs(0))
    assert sum(v.size for v in m.state_dict().values()) == 2075
    m.eval()
    assert not any(layer.training for layer in m.layers)
    m.train()
    assert all(layer.training for layer in m.layers)


def test_tied_parameter_is_yielded_once():
    class Tied(Module):
        def __init__(self):
            super().__init__()
            self.a = Parameter(np.ones(3))
            self.b = self.a
            self.inner = nn.Linear(2, 2, rng=rs(0))
            self.inner_again = self.inner

    m = Tied()
    ps = m.parameters()
    assert len(ps) == 3
    assert sum(p is m.a for p in ps) == 1
    assert len(m.modules()) == 2


def test_module_cycle_is_visited_once():
    parent = nn.Linear(2, 2, rng=rs(0))
    child = Sequential(nn.ReLU())
    parent.child = child
    child.parent = parent
    assert len(parent.modules()) == 3
    assert len(parent.parameters()) == 2


def test_nested_containers_get_path_names():
    class Nested(Module):
        def __init__(self):
            super().__init__()
            self.blocks = {"conv": [nn.Linear(2, 2, rng=rs(0)), (nn.Linear(2, 3, rng=rs(1)),)]}

    names = [n for n, _ in Nested().named_parameters()]
    assert names == ["blocks.conv.0.weight", "blocks.conv.0.bias",
                     "blocks.conv.1.0.weight", "blocks.conv.1.0.bias"]


def test_strict_load_errors_cover_buffers():
    bn = nn.BatchNorm1d(3)
    state = bn.state_dict()
    del state["running_var"]
    with pytest.raises(KeyError):
        bn.load_state_dict(state)
    state = bn.state_dict()
    state["running_mean"] = np.zeros(4)
    with pytest.raises(ValueError):
        bn.load_state_dict(state)


def test_save_and_load_keep_buffers(tmp_path):
    bn = nn.BatchNorm2d(2)
    bn(Tensor(rs(0).normal(3, 1, (8, 2, 3, 3))))
    bn.save(tmp_path / "bn.npz")
    other = nn.BatchNorm2d(2)
    other.load(tmp_path / "bn.npz")
    assert np.array_equal(other.running_mean, bn.running_mean)
    assert np.array_equal(other.running_var, bn.running_var)


def test_table_size():
    assert len(TABLE) >= 40


@pytest.mark.parametrize("name", sorted(TABLE))
def test_parameters_match_gc_reachability(name):
    m = TABLE[name](0)
    expected = set(reachable(m, Parameter))
    named = {id(p) for _, p in m.named_parameters()}
    assert named == expected
    assert expected or name == "DINOLoss"
    got = {id(p) for p in m.parameters()}
    if name in SUBSET:
        assert got < expected
    else:
        assert got == expected
    assert len(m.parameters()) == len(got)


@pytest.mark.parametrize("name", sorted(TABLE))
def test_state_dict_round_trip(name):
    a, b = TABLE[name](0), TABLE[name](7)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) == set(sb)
    if name not in SEED_FREE:
        assert any(not np.array_equal(sa[k], sb[k]) for k in sa)
    b.load_state_dict(sa)
    sb = b.state_dict()
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("name", sorted(TABLE))
def test_eval_reaches_every_module(name):
    m = TABLE[name](0)
    all_modules = reachable(m, Module)
    assert {id(x) for x in m.modules()} == set(all_modules)
    m.eval()
    assert all(x.training is False for x in all_modules.values())
    m.train()
    assert all(x.training is True for x in all_modules.values())


def test_buffers_are_in_state_dict_for_declared_classes():
    assert {"mask"} <= set(MaskedLinear(2, 2, rng=rs(0)).state_dict())
    assert {"center"} <= set(DINOLoss(3).state_dict())
    assert {"mask"} <= {k.split(".")[-1] for k in AffineCoupling(4, [1, 0, 1, 0], rng=rs(0)).state_dict()}
    maf = MAF(3, n_transforms=1, hidden=(5,), random_state=rs(0))
    assert "transforms.0.out_mask" in maf.state_dict()
    assert "transforms.0.masks.0" in maf.state_dict()


def test_report_counts(capsys):
    passed = 0
    for name, make in TABLE.items():
        m = make(0)
        expected = set(reachable(m, Parameter))
        got = {id(p) for _, p in m.named_parameters()}
        passed += got == expected
    print(f"classes: {len(TABLE)} passed: {passed}")
    assert passed == len(TABLE)


def test_a_container_that_holds_itself_is_walked_once():
    class Tree(Module):
        def __init__(self):
            self.lin = nn.Linear(2, 2, rng=0)
            self.loop = [nn.Linear(2, 1, rng=1)]
            self.loop.append(self.loop)
            root = {"child": {"layer": nn.Linear(1, 1, rng=2)}}
            root["child"]["parent"] = root
            self.tree = root

    m = Tree()
    assert sorted(m.state_dict()) == ["lin.bias", "lin.weight", "loop.0.bias", "loop.0.weight",
                                     "tree.child.layer.bias", "tree.child.layer.weight"]
    assert len(m.modules()) == 4
    m.eval()
    assert all(not child.training for child in m.modules())


def test_load_state_dict_refuses_an_unexpected_key():
    m = nn.Linear(2, 2, rng=0)
    state = m.state_dict()
    state["extra"] = np.zeros(1)
    with pytest.raises(KeyError, match="unexpected=\\['extra'\\]"):
        m.load_state_dict(state)


def test_state_dict_holds_copies_of_buffers():
    bn = nn.BatchNorm1d(3)
    state = bn.state_dict()
    state["running_mean"] += 5.0
    assert np.array_equal(bn.running_mean, np.zeros(3))


def test_a_mask_buffer_is_not_the_array_of_the_caller():
    mask = np.array([1.0, 0.0, 1.0, 0.0])
    first, second = AffineCoupling(4, mask, rng=0), AffineCoupling(4, mask, rng=1)
    state = first.state_dict()
    state["mask"] = 1.0 - mask
    first.load_state_dict(state)
    assert np.array_equal(mask, [1.0, 0.0, 1.0, 0.0])
    assert np.array_equal(second.mask, [1.0, 0.0, 1.0, 0.0])


def test_an_integer_buffer_keeps_its_dtype_and_value():
    class Counter(Module):
        buffers = ("steps",)

        def __init__(self):
            self.steps = np.array([2**60 + 1], dtype=np.int64)

    a, b = Counter(), Counter()
    b.steps[0] = 0
    b.load_state_dict(a.state_dict())
    assert b.steps.dtype == np.int64 and int(b.steps[0]) == 2**60 + 1


@pytest.mark.parametrize("buffer_first", [True, False])
def test_a_buffer_list_that_another_attribute_holds_is_saved(buffer_first):
    class Masked(Module):
        buffers = ("masks",)

        def __init__(self, seed):
            masks = [np.random.RandomState(seed).rand(3)]
            if buffer_first:
                self.masks = masks
                self.config = {"masks": masks}
            else:
                self.config = {"masks": masks}
                self.masks = masks

    a, b = Masked(0), Masked(1)
    assert list(a.state_dict()) == ["masks.0"]
    b.load_state_dict(a.state_dict())
    assert np.array_equal(b.masks[0], np.random.RandomState(0).rand(3))


def test_set_mask_copies_the_array_of_the_caller():
    mask = np.ones((2, 3))
    layer = MaskedLinear(2, 3, rng=0)
    layer.set_mask(mask)
    layer.mask[0, 0] = 0.0
    assert mask[0, 0] == 1.0


def test_load_state_dict_copies_a_parameter():
    m = nn.Linear(2, 2, rng=0)
    state = m.state_dict()
    m.load_state_dict(state)
    state["weight"] += 1.0
    assert not np.array_equal(m.weight.data, state["weight"])
