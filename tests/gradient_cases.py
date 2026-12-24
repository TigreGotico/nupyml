"""One call for each module, loss and function of the tape, for tests/test_gradient_sweep.py.

A float array is an input whose gradient is checked. ``Fixed`` holds an array that needs no
gradient. The model is made with the small sizes of tests/test_seeding.py, or by ``model``.

``by_design`` names the parameters and inputs whose gradient on the tape is not the slope of the
value, each with the reason. The sweep fails when such an entry is not true any more.
"""
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from nupyml import gnn, nn
from nupyml.autograd import functional as F

_r = np.random.RandomState(7)


@dataclass
class Fixed:
    value: Any


@dataclass
class Case:
    inputs: tuple
    call: Callable = None       # (model, *inputs) -> tensor or tuple; the default is model(*inputs)
    model: Callable = None      # () -> module
    by_design: dict = field(default_factory=dict)       # start of a leaf name -> reason


def case(*inputs, call=None, model=None, by_design={}):
    return Case(inputs, call, model, by_design)


def normal(*shape):
    return _r.normal(size=shape)


def steps(model, x):
    """Calls a model that takes a list with the input of each time step."""
    return model([x[:, t] for t in range(x.shape[1])])


def method(name, **options):
    return lambda model, *inputs: getattr(model, name)(*inputs, **options)


def function(f, *inputs, **options):
    return case(*inputs, call=lambda _, *x: f(*x, **options), model=nn.ReLU)


X, Y, Z = normal(5, 4), normal(5, 4), normal(5, 4)
SEQUENCE, IMAGES, MAPS = normal(2, 3, 4), normal(2, 4, 4), normal(2, 4, 4, 4)
P, Q = (1 / (1 + np.exp(-normal(5, 4))) for _ in range(2))      # numbers in (0, 1)
V, W = normal(6), normal(6)
LABELS = Fixed(np.array([0, 1, 2, 1, 0]))
BITS = Fixed((normal(5, 4) > 0).astype(float))
BIT_ROW = Fixed(np.array([1.0, 0, 1, 1, 0, 0]))
GRAPH = Fixed(np.array([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 0, 1],
                        [0, 0, 0, 1, 0]], float))
RELATIONS = Fixed(np.stack([GRAPH.value, np.tril(GRAPH.value), np.triu(GRAPH.value), np.eye(5)]))
BOXES = np.array([[0.1, 0.2, 2.0, 1.7], [1.0, 1.1, 3.2, 2.9], [0.3, 0.1, 1.4, 2.2]])
OTHER_BOXES = BOXES + 0.3 * _r.uniform(-1, 1, size=(3, 4))
MASK = Fixed((GRAPH.value + np.eye(5))[:3, :3] > 0)
COUNTS = [50, 20, 5, 9]
EMBEDDINGS, OTHER_SEQUENCE = np.random.RandomState(8).normal(size=(2, 2, 3, 4))


def _loss(cls, *inputs, **options):
    return case(*inputs, model=lambda: cls(**options))


CASES = {
    # layers
    "nn.Linear": case(X),
    "nn.Conv2d": case(MAPS),
    "nn.Conv2d/stride and padding": case(MAPS, model=lambda: nn.Conv2d(4, 2, 3, 2, 1, rng=0)),
    "nn.MaxPool2d": case(MAPS, model=nn.MaxPool2d),
    "nn.AvgPool2d": case(MAPS, model=nn.AvgPool2d),
    "nn.Flatten": case(MAPS, model=nn.Flatten),
    "nn.Dropout": case(X),
    "nn.Embedding": case(Fixed(np.array([[0, 1], [3, 2]]))),
    "nn.BatchNorm1d": case(X, model=lambda: nn.BatchNorm1d(4)),
    "nn.BatchNorm1d/eval": case(X, model=lambda: nn.BatchNorm1d(4).eval()),
    "nn.BatchNorm2d": case(MAPS, model=lambda: nn.BatchNorm2d(4)),
    "nn.LayerNorm": case(X, model=lambda: nn.LayerNorm(4)),
    "nn.RMSNorm": case(X, model=lambda: nn.RMSNorm(4)),
    "nn.GroupNorm": case(MAPS, model=lambda: nn.GroupNorm(2, 4)),
    "nn.InstanceNorm": case(MAPS, model=lambda: nn.InstanceNorm(4)),
    "nn.Sequential": case(X, model=lambda: nn.Sequential(nn.Linear(4, 3, rng=0), nn.Tanh())),
    "nn.StochasticDepth": case(X, model=lambda: nn.StochasticDepth(nn.Linear(4, 4, rng=0), rng=1)),
    "nn.MaskedLinear": case(X),
    **{f"nn.{cls.__name__}": case(X, model=cls) for cls in (
        nn.ReLU, nn.LeakyReLU, nn.GELU, nn.Tanh, nn.Sigmoid, nn.Softmax, nn.SiLU, nn.Mish,
        nn.ELU, nn.SELU, nn.Softplus, nn.GLU)},
    "nn.SwiGLU": case(X),
    "nn.PReLU": case(X, model=nn.PReLU),
    "nn.PReLU/one slope for each channel": case(X, model=lambda: nn.PReLU(4)),
    "nn.Maxout": case(X),
    "nn.GumbelSoftmax": case(X),
    "nn.GumbelSoftmax/hard": case(X, model=lambda: nn.GumbelSoftmax(hard=True, rng=0), by_design={
        "input 0": "straight-through estimator"}),
    "nn.FiLM": case(X, Y),
    "nn.ReZero": case(X, model=lambda: nn.ReZero(nn.Linear(4, 4, rng=0))),
    "nn.ScaleNorm": case(X, model=lambda: nn.ScaleNorm(4)),
    "nn.WeightNorm": case(X, model=lambda: nn.WeightNorm(nn.Linear(4, 3, rng=0))),
    "nn.WeightNorm/convolution": case(MAPS, model=lambda: nn.WeightNorm(nn.Conv2d(4, 2, 3, rng=0))),
    # the power iteration of a training call moves the singular vectors with the weight
    "nn.SpectralNorm": case(X, model=lambda: nn.SpectralNorm(nn.Linear(4, 3, rng=0), rng=0).eval()),
    # recurrent layers and attention
    "nn.RNN": case(SEQUENCE),
    "nn.RNN/lengths and h0": case(SEQUENCE, normal(2, 4), call=lambda m, x, h: m(
        x, h, lengths=[3, 2], reverse=True)),
    "nn.GRU": case(SEQUENCE),
    "nn.GRU/lengths": case(SEQUENCE, call=lambda m, x: m(x, lengths=[3, 2])),
    "nn.FastGRNN": case(SEQUENCE),
    "nn.FastGRNN/lengths and h0": case(SEQUENCE, Y[:2], call=lambda m, x, h: m(
        x, h, lengths=[3, 2], reverse=True)),
    "nn.FastGRNN/low rank": case(SEQUENCE, model=lambda: nn.FastGRNN(4, 4, 2, 3, rng=0)),
    "nn.FastGRNNCell": case(X, Y),
    "nn.LSTM": case(SEQUENCE),
    "nn.LSTM/lengths": case(SEQUENCE, call=lambda m, x: m(x, lengths=[3, 2])),
    "nn.Bidirectional": case(SEQUENCE),
    "nn.MultiHeadAttention": case(SEQUENCE),
    "nn.MultiHeadAttention/cross": case(SEQUENCE, normal(2, 5, 4)),
    "nn.MultiHeadAttention/mask": case(SEQUENCE, call=lambda m, x: m(x, mask=MASK.value)),
    "nn.TransformerEncoderLayer": case(SEQUENCE),
    "nn.TransformerDecoderLayer": case(SEQUENCE),
    "nn.LinearAttention": case(SEQUENCE),
    "nn.RelativePositionAttention": case(SEQUENCE),
    "nn.PositionalEncoding": case(SEQUENCE, model=lambda: nn.PositionalEncoding(4)),
    "nn.RotaryPositionalEmbedding": function(
        lambda x: nn.RotaryPositionalEmbedding(4).rotate(x), SEQUENCE),
    # architectures
    "nn.ResidualBlock": case(X),
    "nn.HighwayNetwork": case(X),
    "nn.SqueezeExcitation": case(MAPS),
    "nn.CausalConv1d": case(IMAGES),
    "nn.TemporalConvNet": case(IMAGES),
    "nn.WaveNet": case(IMAGES),
    "nn.CausalLanguageModel": case(Fixed(np.array([[1, 2, 3], [4, 5, 6]]))),
    "nn.MixtureDensityNetwork": case(X),
    "nn.MixtureDensityNetwork/nll": case(X, Fixed(normal(5)), call=method("nll")),
    "nn.SiameseNetwork": case(X, Y, model=lambda: nn.SiameseNetwork(nn.Linear(4, 3, rng=0))),
    "nn.MatryoshkaLoss": case(X, Y, model=lambda: nn.MatryoshkaLoss(nn.InfoNCELoss(), [2, 4])),
    "nn.MatryoshkaEncoder": case(X, model=lambda: nn.MatryoshkaEncoder(nn.Linear(4, 4, rng=0), 2)),
    "nn.DeepSets": case(SEQUENCE),
    "nn.AttentionMILPooling": case(SEQUENCE),
    "nn.AttentionMILPooling/mask": case(SEQUENCE, call=lambda m, x: m(
        x, mask=np.array([[True, True, False], [False, True, False]]))),
    "nn.SetTransformer": case(SEQUENCE),
    "nn.PointNet": case(SEQUENCE),
    "nn.PointerNetwork": case(Fixed(normal(4)), Fixed([2, 0, 3, 1]), call=lambda m, *x: F.softmax(
        m(*x))),
    "nn.NeuralODE": case(X),
    "nn.StateSpaceModel": case(SEQUENCE),
    "nn.KAN": case(X),
    "nn.HyperNetwork": case(X, Y),
    "nn.CapsuleLayer": case(SEQUENCE, model=lambda: nn.CapsuleLayer(3, 4, 2, 3, rng=0), by_design={
        "": "the couplings of the routing are constant"}),
    "nn.CapsuleLayer/one step": case(SEQUENCE, call=method("lengths"), model=lambda:
                                     nn.CapsuleLayer(3, 4, 2, 3, routing_iters=1, rng=0)),
    "nn.SpatialTransformer": case(IMAGES),
    "nn.VisionTransformer": case(IMAGES),
    "nn.LeNet5": case(np.random.RandomState(8).normal(size=(2, 32, 32))),
    "nn.NeuralTuringMachine": case(SEQUENCE, call=steps),
    "nn.DifferentiableNeuralComputer": case(SEQUENCE, call=steps),
    "nn.DifferentiableNeuralComputer/ring": case(
        SEQUENCE, call=steps, model=lambda: nn.DifferentiableNeuralComputer(
            4, 4, 4, 4, rng=0, addressing="ring")),
    "nn.ConditionalNeuralProcess": case(normal(4, 2), normal(4, 2), normal(3, 2)),
    "nn.ConditionalNeuralProcess/loss": case(normal(4, 2), normal(4, 2), normal(3, 2),
                                             normal(3, 2), call=method("loss")),
    "nn.CRF": case(SEQUENCE, Fixed(np.array([[0, 1, 3], [2, 2, 0]])), model=lambda: nn.CRF(4)),
    "nn.CRF/lengths": case(SEQUENCE, Fixed(np.array([[0, 1, 3], [2, 2, 0]])), Fixed([3, 2]),
                           model=lambda: nn.CRF(4)),
    "nn.SequenceTagger": case(
        Fixed(np.array([[1, 2, 3], [3, 1, 0]])), Fixed(np.array([[0, 1, 2], [3, 0, 1]])),
        Fixed(np.array([[[1, 2, 3], [2, 1, 1], [3, 3, 2]], [[1, 1, 2], [2, 3, 1], [1, 2, 2]]])),
        call=method("loss")),
    # graphs
    "gnn.GCN": case(X, GRAPH),
    "gnn.GCNLayer": case(X, Fixed(gnn.layers.normalize_adjacency(GRAPH.value))),
    "gnn.GAT": case(X, GRAPH),
    "gnn.GATLayer": case(X, GRAPH),
    "gnn.GraphSAGE": case(X, GRAPH),
    "gnn.GraphSAGELayer": case(X, GRAPH),
    "gnn.SGC": case(X, GRAPH),
    "gnn.APPNP": case(X, GRAPH),
    "gnn.ChebConv": case(X, GRAPH),
    "gnn.RGCNLayer": case(X, RELATIONS),
    "gnn.RGCNLayer/no bases": case(X, RELATIONS, model=lambda: gnn.RGCNLayer(4, 3, 4, rng=0)),
    "nn.GATv2": case(X, GRAPH),
    "nn.GIN": case(X, GRAPH),
    "nn.GIN/graph embedding": case(X, GRAPH, call=method("graph_embedding")),
    "nn.GraphTransformer": case(X, GRAPH, normal(5, 5)),
    "nn.VGAE": case(X, GRAPH),
    "nn.VGAE/loss": case(X, GRAPH, call=method("loss")),
    # generative models
    "nn.AutoEncoder": case(X),
    "nn.DenoisingAutoEncoder": case(X),
    "nn.SparseAutoEncoder": case(P, Fixed(nn.MSELoss()), call=method("loss"), by_design={
        "input 0": "the input is also the target, and the method keeps it constant"}),
    "nn.VAE": case(X),
    "nn.ConditionalVAE": case(X, LABELS),
    "nn.VectorQuantizer": case(X, call=lambda m, x: m(x)[:2], by_design={
        "input 0": "straight-through estimator", "codebook": "straight-through estimator"}),
    "nn.VQVAE": case(X, call=method("loss"), model=lambda: nn.VQVAE(
        4, 4, 4, (12,), rng=0), by_design={
        "input 0": "straight-through estimator", "encoder": "straight-through estimator",
        "quantizer": "straight-through estimator"}),
    "nn.MaskedAutoEncoder": case(Fixed(X), call=method("loss")),
    "nn.Generator": case(X),
    "nn.Discriminator": case(X),
    "nn.GAN": case(X, by_design={"discriminator": "the forward pass is the generator"}),
    "nn.AffineCoupling": case(X),
    "nn.AffineCoupling/inverse": case(X, call=method("inverse")),
    "nn.RealNVP": case(X, model=lambda: nn.RealNVP(4, 3, hidden=(12,), rng=0)),
    "nn.RealNVP/loss": case(X, call=method("loss"), model=lambda: nn.RealNVP(
        4, 3, hidden=(12,), rng=0)),
    "nn.Glow": case(X, call=method("log_prob")),
    "nn.NeuralSplineFlow": case(X, call=method("log_prob")),
    "nn.MAF": case(X, call=method("log_prob"), model=lambda: nn.MAF(
        4, 3, (16, 16), random_state=0)),
    "nn.MADE": case(X),
    "nn.MADE/loss": case(BITS, call=method("loss")),
    "nn.DDPM": case(Fixed(X), call=method("loss")),
    "nn.NoisePredictor": case(X, Fixed(np.array([1, 5, 9, 2, 0]))),
    "nn.EnergyBasedModel": case(X, call=method("energy")),
    "nn.EnergyBasedModel/loss": case(Fixed(X), call=method("loss", rng=0), by_design={
        "net": "the samples of the model are constant"}),
    # self-supervised learning
    "nn.SimCLR": case(X, Y, call=method("loss")),
    "nn.BarlowTwins": case(X, Y, call=method("loss")),
    "nn.BYOL": case(X, Y, call=method("loss"), by_design={
        "target": "the target path follows the online path without a gradient",
        "input": "each view is also the input of the target path"}),
    "nn.SimSiam": case(X, Y, call=method("loss"), by_design={
        "encoder": "stop-gradient of the method", "projector": "stop-gradient of the method",
        "input": "stop-gradient of the method"}),
    "nn.DINOLoss": _loss(nn.DINOLoss, X, Fixed(Y), n_dim=4),
    "nn.VICRegLoss": _loss(nn.VICRegLoss, X, Y),
    # classification losses
    "nn.CrossEntropyLoss": _loss(nn.CrossEntropyLoss, X, LABELS),
    "nn.NLLLoss": _loss(nn.NLLLoss, X, LABELS),
    "nn.BCELoss": _loss(nn.BCELoss, P, BITS),
    "nn.BCEWithLogitsLoss": _loss(nn.BCEWithLogitsLoss, X, BITS),
    "nn.FocalLoss": _loss(nn.FocalLoss, X, LABELS),
    "nn.LabelSmoothingCrossEntropy": _loss(nn.LabelSmoothingCrossEntropy, X, LABELS),
    "nn.KLDivLoss": _loss(nn.KLDivLoss, X, Fixed(P)),
    "nn.DistillationLoss": _loss(nn.DistillationLoss, X, Fixed(Y), LABELS),
    "nn.ClassBalancedLoss": _loss(nn.ClassBalancedLoss, X, LABELS, samples_per_class=COUNTS,
                                  gamma=1.5),
    "nn.BalancedSoftmaxLoss": _loss(nn.BalancedSoftmaxLoss, X, LABELS, samples_per_class=COUNTS),
    "nn.LogitAdjustmentLoss": _loss(nn.LogitAdjustmentLoss, X, LABELS,
                                    priors=np.array(COUNTS) / sum(COUNTS)),
    "nn.SeesawLoss": case(
        X, LABELS, model=lambda: nn.SeesawLoss(COUNTS),
        by_design={"input 0": "both factors are constant, as in equation 5 of the paper"}),
    "nn.SeesawLoss/without compensation": _loss(nn.SeesawLoss, X, LABELS, class_counts=COUNTS, q=0),
    "nn.PolyLoss": _loss(nn.PolyLoss, X, LABELS),
    "nn.GHMLoss": _loss(nn.GHMLoss, V, BIT_ROW),
    "nn.SymmetricCrossEntropy": _loss(nn.SymmetricCrossEntropy, X, LABELS),
    "nn.GeneralizedCrossEntropy": _loss(nn.GeneralizedCrossEntropy, X, LABELS),
    "nn.AsymmetricLoss": _loss(nn.AsymmetricLoss, X, BITS),
    "nn.EvidentialLoss": _loss(nn.EvidentialLoss, X, LABELS, n_classes=4),
    "nn.MMCELoss": _loss(nn.MMCELoss, X, LABELS),
    "nn.LDAMLoss": _loss(nn.LDAMLoss, X, LABELS, class_counts=COUNTS),
    "nn.LDAMLoss/weights": _loss(nn.LDAMLoss, X, LABELS, class_counts=COUNTS, scale=5.0,
                                 weight=[1, 2, 4, 3]),
    "nn.CTCLoss": case(X[:, None], Fixed([[1, 2]]), call=lambda m, x, y: m(F.log_softmax(x), y),
                       model=nn.CTCLoss),
    # regression losses
    **{f"nn.{cls.__name__}": _loss(cls, X, Y) for cls in (
        nn.MSELoss, nn.MAELoss, nn.HuberLoss, nn.SmoothL1Loss, nn.LogCoshLoss, nn.QuantileLoss,
        nn.CharbonnierLoss)},
    "nn.WingLoss": _loss(nn.WingLoss, X, Y, w=1.0),
    "nn.TukeyBiweightLoss": _loss(nn.TukeyBiweightLoss, X, Y),
    "nn.BarronLoss": _loss(nn.BarronLoss, X, Y),
    "nn.BarronLoss/Cauchy": _loss(nn.BarronLoss, X, Y, alpha=0.0),
    "nn.TweedieLoss": _loss(nn.TweedieLoss, X, P),
    "nn.PoissonNLLLoss": _loss(nn.PoissonNLLLoss, X, P),
    "nn.PoissonNLLLoss/rate": _loss(nn.PoissonNLLLoss, P, Q, log_input=False),
    "nn.MSLELoss": _loss(nn.MSLELoss, P, Q),
    "nn.SMAPELoss": _loss(nn.SMAPELoss, X, Y),
    # losses for images and boxes
    "nn.DiceLoss": _loss(nn.DiceLoss, P, BITS),
    "nn.TverskyLoss": _loss(nn.TverskyLoss, P, BITS),
    "nn.IoULoss": _loss(nn.IoULoss, P, BITS),
    "nn.FocalTverskyLoss": _loss(nn.FocalTverskyLoss, X, BITS),
    "nn.BoundaryLoss": _loss(nn.BoundaryLoss, P, BITS),
    "nn.ActiveContourLoss": _loss(nn.ActiveContourLoss, IMAGES, Fixed(IMAGES > 0)),
    "nn.SSIMLoss": _loss(nn.SSIMLoss, _r.uniform(size=(2, 12, 12)), _r.uniform(size=(2, 12, 12))),
    **{f"nn.BoxRegressionLoss/{mode}": _loss(nn.BoxRegressionLoss, OTHER_BOXES, BOXES, mode=mode)
       for mode in ("iou", "giou", "diou", "ciou", "eiou", "siou")},
    "nn.BoxRegressionLoss2": _loss(nn.BoxRegressionLoss2, OTHER_BOXES, BOXES),
    # metric and ranking losses
    "nn.HingeEmbeddingLoss": _loss(nn.HingeEmbeddingLoss, V, Fixed(2 * BIT_ROW.value - 1)),
    "nn.MarginRankingLoss": _loss(nn.MarginRankingLoss, V, W, Fixed(2 * BIT_ROW.value - 1)),
    "nn.ContrastiveLoss": _loss(
        nn.ContrastiveLoss, X, Y, Fixed(BIT_ROW.value[:5]), margin=4.0),
    "nn.TripletLoss": _loss(nn.TripletLoss, X, Y, Z),
    "nn.BatchHardTripletLoss": _loss(
        nn.BatchHardTripletLoss, X, Fixed(np.array([0, 1, 1, 0, 0]))),
    "nn.BatchHardTripletLoss/a class with one sample": _loss(nn.BatchHardTripletLoss, X, LABELS),
    "nn.NPairsLoss": _loss(nn.NPairsLoss, X, Y),
    "nn.InfoNCELoss": _loss(nn.InfoNCELoss, X, Y),
    "nn.SupConLoss": _loss(nn.SupConLoss, X, LABELS),
    "nn.AngularLoss": _loss(nn.AngularLoss, X, Y, Z),
    "nn.CircleLoss": _loss(nn.CircleLoss, P[0], Q[0], gamma=4.0),
    "nn.MultiSimilarityLoss": _loss(nn.MultiSimilarityLoss, V, BIT_ROW, beta=4.0),
    "nn.MultiSimilarityLoss/matrix": _loss(nn.MultiSimilarityLoss, X, BITS, beta=4.0),
    "nn.CosFaceLoss": case(X, LABELS),
    "nn.ArcFaceLoss": case(X, LABELS),
    "nn.CenterLoss": case(X, LABELS),
    "nn.ProxyAnchorLoss": case(X, LABELS),
    "nn.SoftTripleLoss": case(X, LABELS),
    "nn.GE2ELoss": case(EMBEDDINGS, model=nn.GE2ELoss),
    "nn.GE2ELoss/contrast": case(EMBEDDINGS, model=lambda: nn.GE2ELoss("contrast")),
    "nn.WARPLoss": _loss(nn.WARPLoss, X, LABELS, rng=0),
    "nn.WARPLoss/several labels": _loss(nn.WARPLoss, X, BITS, rng=0),
    "nn.PermutationInvariantLoss": _loss(nn.PermutationInvariantLoss, SEQUENCE, OTHER_SEQUENCE),
    "nn.RankNetLoss": _loss(nn.RankNetLoss, V, W, BIT_ROW),
    "nn.ListNetLoss": _loss(nn.ListNetLoss, V, Fixed(W)),
    "nn.ListMLELoss": _loss(nn.ListMLELoss, V, Fixed(W)),
    "nn.ApproxNDCGLoss": _loss(nn.ApproxNDCGLoss, V, BIT_ROW),
    # losses of generative models
    "nn.VAELoss": _loss(nn.VAELoss, P, Fixed(Q), X, Y),
    "nn.VAELoss/mse": _loss(nn.VAELoss, P, Fixed(Q), X, Y, recon_loss="mse"),
    "nn.WassersteinLoss": _loss(nn.WassersteinLoss, V, W),
    **{f"nn.{cls.__name__}/{name}": case(*inputs, call=method(name), model=cls)
       for cls in (nn.GANLoss, nn.NonSaturatingGANLoss, nn.WGANLoss)
       for name, inputs in (("discriminator_loss", (V, W)), ("generator_loss", (V,)))},
    # functions
    "nn.gradient_penalty": case(Fixed(X), Fixed(Y), call=lambda m, *x: nn.gradient_penalty(
        m, *x, rng=0), model=lambda: nn.Sequential(nn.Linear(4, 3, rng=0), nn.Tanh(),
                                                   nn.Linear(3, 1, rng=1)),
                                by_design={"layers.2.bias": "a constant has no slope"}),
    "nn.kl_divergence_normal": function(nn.kl_divergence_normal, X, Y),
    "nn.drop_path": function(nn.drop_path, X, Fixed(0.5), Fixed(True), rng=1),
    "nn.scaled_dot_product_attention": function(
        lambda *x: nn.scaled_dot_product_attention(*x), X, Y, Z),
    "nn.gumbel_softmax": function(nn.gumbel_softmax, X, tau=0.5, rng=1),
    "nn.soft_dtw": function(nn.soft_dtw, V, W[:4]),
    "nn.lovasz_hinge": function(nn.lovasz_hinge, V, BIT_ROW),
    "nn.crps_ensemble": function(nn.crps_ensemble, X, Fixed(Y[:, 0])),
    "nn.energy_score": function(nn.energy_score, SEQUENCE, Fixed(Y[:2])),
    "nn.distribution_focal_loss": function(nn.distribution_focal_loss, X, Fixed(3 * P[:, 0]),
                                           Fixed(np.arange(4.0))),
    "nn.region_mutual_information": function(nn.region_mutual_information, P, BITS),
    "functional.softmax": function(F.softmax, X, axis=0),
    "functional.log_softmax": function(F.log_softmax, X, axis=0),
    "functional.normalize": function(F.normalize, X),
    "functional.pairwise_cosine": function(F.pairwise_cosine, X, Y),
    "functional.leaky_relu": function(F.leaky_relu, X),
    "functional.gelu": function(F.gelu, X),
    "functional.conv2d": function(F.conv2d, MAPS, normal(2, 4, 2, 2), normal(2), padding=1),
    "functional.max_pool2d": function(F.max_pool2d, MAPS, stride=1),
    "functional.avg_pool2d": function(F.avg_pool2d, MAPS, stride=1),
    "functional.embedding": function(lambda w: F.embedding(np.array([0, 2, 2]), w), X),
    "functional.dropout": function(F.dropout, X, rng=1),
}

# Losses that are not finite at inputs of 1e3 and 1e30, with the reason.
_OVERFLOW = "the true value is larger than the largest float"
NOT_FINITE_WHEN_LARGE = {
    "nn.VAELoss": _OVERFLOW, "nn.VAELoss/mse": _OVERFLOW, "nn.kl_divergence_normal": _OVERFLOW,
    "nn.PoissonNLLLoss": _OVERFLOW, "nn.TweedieLoss": _OVERFLOW,
    "nn.PoissonNLLLoss/rate": "a rate is not negative",
    "nn.MSLELoss": "a target is not below -1",
    "nn.region_mutual_information": "a prediction is a probability",
}

# Models whose fixed input is a graph or a table of indices, which stay arrays.
ARRAYS_ONLY = {
    "gnn.GCN", "gnn.SGC", "gnn.APPNP", "gnn.ChebConv", "gnn.RGCNLayer", "nn.GIN",
    "nn.GraphTransformer", "nn.VGAE", "nn.CRF", "nn.SequenceTagger",
    "nn.CausalLanguageModel", "nn.ConditionalVAE", "nn.Embedding", "nn.NoisePredictor",
}

# Public names without a gradient: a container, or a function that gives plain arrays.
NO_GRADIENT = {
    "nn.ModuleList", "export.OnnxModule",
    "nn.ctc_greedy_decode", "nn.linear_beta_schedule", "nn.cosine_beta_schedule",
    "nn.timestep_embedding", "nn.clip_grad_norm", "nn.mixup", "nn.cutmix", "nn.causal_mask",
    "nn.magnitude_prune", "nn.quantize_weights", "nn.low_rank_approximation", "nn.pcgrad",
    "nn.ddim_sample", "nn.ModernHopfieldNetwork",
}
