# Losses, optimizers and schedulers
<!-- agent-hint
covers: the nn losses, optimizers and learning-rate schedulers, and what each one is sensitive to
source: nupyml/nn/losses.py, nupyml/nn/optim.py, nupyml/nn/__init__.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: graphical-models.md
-->

A loss defines what "wrong" means. An optimizer decides what to do with the gradient. Both are `nupyml.nn` classes.

## Example

```python
import numpy as np
from nupyml import nn
from nupyml.autograd import Tensor

logits = Tensor(np.array([[2.0, -1.0, 0.5]]), requires_grad=True)
loss = nn.CrossEntropyLoss()(logits, np.array([0]))
loss.backward()
print(round(float(loss.data), 4))
print(logits.grad.round(4))
# 0.2413
# [[-0.2144  0.0391  0.1753]]
```

## Choosing a loss

- `MSELoss` squares the error. One large mistake dominates many small ones. Use it when large errors cost much more. Avoid it when outliers are noise.
- `MAELoss` is linear and resists outliers. Its gradient has constant size, so it converges poorly near the optimum.
- `HuberLoss` is quadratic near zero and linear far away.
- `CrossEntropyLoss` and `BCEWithLogitsLoss` take logits and apply the squashing inside. Softmax followed by a log underflows to `log(0) = -inf` for a confident wrong prediction, and the gradient becomes `nan`. The fused loss lets the log undo the exp algebraically.

The target of a regression loss can be an array or a `Tensor`. A `Tensor` with `requires_grad=True`, or one that a model computed, gets a gradient like the prediction. Pass `target.detach()` to keep it constant, for example when the target comes from a second copy of the model.

## Loss families

The `nn` package holds 70 classes whose names end in `Loss`, and several loss functions.

| Purpose | Names |
| :--- | :--- |
| Regression | `MSELoss`, `MAELoss`, `HuberLoss`, `SmoothL1Loss`, `LogCoshLoss`, `QuantileLoss`, `TweedieLoss`, `WingLoss`, `PoissonNLLLoss`, `CharbonnierLoss`, `MSLELoss`, `SMAPELoss`, `BarronLoss`, `TukeyBiweightLoss`, `WassersteinLoss` |
| Classification and imbalance | `CrossEntropyLoss`, `NLLLoss`, `BCELoss`, `BCEWithLogitsLoss`, `FocalLoss`, `LabelSmoothingCrossEntropy`, `ClassBalancedLoss`, `BalancedSoftmaxLoss`, `PolyLoss`, `GHMLoss`, `SeesawLoss`, `SymmetricCrossEntropy`, `GeneralizedCrossEntropy`, `AsymmetricLoss`, `LogitAdjustmentLoss`, `LDAMLoss` |
| Segmentation and detection | `DiceLoss`, `TverskyLoss`, `FocalTverskyLoss`, `IoULoss`, `BoundaryLoss`, `ActiveContourLoss`, `lovasz_hinge`, `region_mutual_information`, `BoxRegressionLoss`, `BoxRegressionLoss2`, `distribution_focal_loss` |
| Metric learning | `ContrastiveLoss`, `TripletLoss`, `BatchHardTripletLoss`, `NPairsLoss`, `InfoNCELoss`, `SupConLoss`, `ArcFaceLoss`, `CosFaceLoss`, `CenterLoss`, `CircleLoss`, `MultiSimilarityLoss`, `AngularLoss`, `ProxyAnchorLoss`, `SoftTripleLoss`, `GE2ELoss` |
| Ranking | `RankNetLoss`, `ListNetLoss`, `ListMLELoss`, `ApproxNDCGLoss`, `MarginRankingLoss`, `WARPLoss` |
| Probabilistic | `EvidentialLoss`, `crps_ensemble`, `energy_score`, `KLDivLoss`, `MMCELoss`, `CTCLoss` |
| Self-supervised | `DINOLoss`, `VICRegLoss`, `DistillationLoss` |
| Source separation | `PermutationInvariantLoss` |
| Other | `SSIMLoss`, `soft_dtw`, `HingeEmbeddingLoss`, `VAELoss`, `gradient_penalty` |

`BoxRegressionLoss` covers the IoU, GIoU, DIoU, CIoU, EIoU and SIoU losses. `BoxRegressionLoss2` is the same class with EIoU as the default.

`SSIMLoss` compares images through an 11 by 11 Gaussian window. The two images have one shape, and its last two axes are the image.

`CTCLoss` is infinite, with a NaN gradient, when the input is too short to spell a target. Set `zero_infinity=True` to give such a sequence loss 0 and gradient 0. `gradient_penalty` returns a scalar tensor. Add it, times a factor, to the loss of the critic. The critic must give the same output for the same input, so it can have no active dropout.

`LDAMLoss` gives a rare class a larger margin. `WARPLoss` puts more weight on a right label that ranks low, and `WSABIEClassifier` trains a joint embedding of inputs and labels with it. `GE2ELoss` compares each utterance with the centre of each speaker. `PermutationInvariantLoss` is for a model whose outputs have no fixed order: it takes the best match of outputs and targets.

```python
targets = np.array([[[1.0, 1.0], [5.0, 5.0]]])
swapped = Tensor(targets[:, ::-1].copy())
invariant = nn.PermutationInvariantLoss()
print(float(invariant(swapped, targets).data), invariant.last_permutation_.tolist())
# 0.0 [[1, 0]]
```

## Optimizers

The optimizers form a line of reasoning. The gradient says which way is downhill here. It does not say how far to step.

| Optimizer | Idea |
| :--- | :--- |
| `SGD` | Step against the gradient. The step size is your problem |
| `SGD(momentum=...)` | Accumulate a velocity. In a ravine, opposite gradients cancel and aligned gradients add |
| `RMSprop` | Divide each parameter's step by a running RMS of its own gradients |
| `Adam` | Momentum for the direction, RMS scaling for the size, and a bias correction |
| `AdamW` | Handles weight decay correctly |

No optimizer escapes a local minimum by design. In high dimensions most critical points are saddles, and noise plus momentum carries the parameters off a saddle.

More optimizers: `Adagrad`, `Adadelta`, `Nadam`, `RAdam`, `Adamax`, `AMSGrad`, `Lion`, `Lookahead`, `AdaBelief`, `Yogi`, `AdaBound`, `Adafactor`, `LAMB`, `SAM`, `SWA`, `EMA`, `NaturalGradient`, `Shampoo`, `LARS`, `LARC`, `NovoGrad`, `Adan` and `pcgrad`.

## Schedulers and utilities

| Group | Names |
| :--- | :--- |
| Schedulers | `StepLR`, `CosineAnnealingLR`, `WarmupLR`, `ExponentialLR`, `PolynomialLR`, `CyclicalLR`, `OneCycleLR` |
| Utilities | `clip_grad_norm`, `DataLoader`, `Parameter`, `mixup`, `cutmix`, `drop_path`, `GaussianNoiseAugment`, `MaskingAugment` |
| Compression | `magnitude_prune`, `quantize_weights`, `low_rank_approximation`, `KnowledgeDistillation` |

`quantize_weights` keeps a weight of exactly 0 at 0, so it can follow `magnitude_prune`. It rounds the values and keeps them in floating point, so the memory use does not change.

---
[← Layers and architectures](layers-and-architectures.md) · [Home](../index.md) · [Probabilistic graphical models and hidden Markov models →](graphical-models.md)
