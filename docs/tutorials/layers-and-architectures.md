# Layers and architectures
<!-- agent-hint
covers: the nn package: Module, layers, recurrent and attention blocks, architectures, generative and self-supervised models, and MLP wrappers
source: nupyml/nn/__init__.py, nupyml/nn/module.py, nupyml/nn/recurrent.py, nupyml/nn/attention.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: losses-and-optimizers.md
-->

`nupyml.nn` builds layers on the autograd engine. No layer computes its own gradient. A layer defines `forward` with `Tensor` operations, and the backward pass follows from the tape. A new layer needs one `forward` method.

## Example

```python
import numpy as np
from nupyml import nn
from nupyml.autograd import Tensor

rng = np.random.RandomState(0)
model = nn.Sequential(nn.Linear(4, 8, rng=rng), nn.ReLU(), nn.Linear(8, 2, rng=rng))
out = model(Tensor(rng.normal(size=(5, 4))))
print(out.shape, len(list(model.parameters())))
# (5, 2) 4
```

## Train and eval modes

`Dropout` and `BatchNorm1d` behave differently in training and in inference. Call `model.eval()` before you predict and `model.train()` before you train.

## Layers

| Group | Classes |
| :--- | :--- |
| Dense and convolution | `Linear`, `Conv2d` (im2col), `MaxPool2d`, `AvgPool2d`, `CausalConv1d`, `Flatten` |
| Normalisation | `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`, `ScaleNorm` |
| Weight normalisation | `WeightNorm`, `SpectralNorm`, which wrap a `Linear` or `Conv2d` layer |
| Activation and gating | `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Mish`, `ELU`, `SELU`, `Softplus`, `Tanh`, `Sigmoid`, `Softmax`, `GLU`, `SwiGLU`, `PReLU`, `Maxout`, `GumbelSoftmax`, `gumbel_softmax`, `FiLM` |
| Regularisation | `Dropout`, `StochasticDepth` |
| Sequence | `Embedding`, `RNN`, `GRU`, `LSTM`, `FastGRNN`, `FastGRNNCell`, `Bidirectional`, `CRF`, `SequenceTagger` |
| Attention | `MultiHeadAttention`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `PositionalEncoding`, `RotaryPositionalEmbedding`, `ALiBi`, `LinearAttention`, `RelativePositionAttention` |
| Containers | `Module`, `Sequential`, `ModuleList`, `ReZero` |

`FiLM` scales and shifts the features of one input by amounts that a second input gives. `gumbel_softmax` draws a category and lets a gradient pass through the draw. `ReZero` adds a layer to its input with a learned factor that starts at 0, so a deep stack starts as the identity.

```python
block = nn.ReZero(nn.Linear(4, 4, rng=rng))
x = Tensor(rng.normal(size=(2, 4)))
print(bool(np.array_equal(block(x).data, x.data)))
# True
```

## Recurrent layers

A recurrent layer keeps a hidden state: `h_t = f(x_t, h_{t-1})`. The same weights apply at every step, so one parameter set handles any length.

Backpropagation through T steps multiplies by the recurrent matrix T times. Factors below 1 vanish. Factors above 1 explode. A plain `RNN` cannot learn dependencies more than about 10 steps apart. `clip_grad_norm` fixes exploding gradients. Nothing fixes vanishing gradients except the architecture.

`LSTM` and `GRU` make the state persist. The LSTM cell state updates by addition, so a path exists along which the gradient flows unchanged. Gates learn when to write, erase and read that path.

## Attention

An RNN passes information along a chain. Two tokens that are 500 steps apart need 500 sequential updates. Attention connects every position to every other position in one step, and it runs in parallel. The cost is quadratic in the length. An RNN costs linear time and keeps O(1) state for streaming.

Attention is a soft dictionary lookup. Each position emits a query, a key and a value. The query is compared with every key, a softmax turns the scores into weights, and the output is the weighted sum of the values. Attention has no sense of order, so `PositionalEncoding` exists.

## Architectures

| Group | Classes |
| :--- | :--- |
| Images | `LeNet5`, `VisionTransformer` |
| Sets and graphs | `DeepSets`, `SetTransformer`, `AttentionMILPooling`, `GIN`, `GATv2`, `GraphTransformer`, `PointNet`, `VGAE` |
| Sequence models | `TemporalConvNet` (dilated causal), `WaveNet` (gated, dilated, causal), `StateSpaceModel` (linear recurrence with learned real decays), `PointerNetwork`, `EchoStateNetwork`, `CausalLanguageModel`, `Bidirectional` |
| Building blocks | `ResidualBlock`, `HighwayNetwork`, `SqueezeExcitation`, `HyperNetwork`, `SpatialTransformer`, `CapsuleLayer` (dynamic routing), `KAN`, `NeuralODE`, `MixtureDensityNetwork`, `SiameseNetwork`, `DeepBeliefNetwork`, `BernoulliRBM`, `NeuralTuringMachine`, `DifferentiableNeuralComputer`, `ModernHopfieldNetwork`, `ConditionalNeuralProcess`, `EnergyBasedModel` |

`DifferentiableNeuralComputer` learns when to write, which slots to free, and whether to read by content or in the order of the writes. `addressing="ring"` writes the slots in turn and reads by content only.

## Read a digit with LeNet-5

`LeNet5` is a small classifier for one centred character in a gray picture of 32x32 pixels, such as a digit of a meter or a clock. It gives one logit for each class. Train it on your pictures with `CrossEntropyLoss` and an optimizer. The paper scales the background to -0.1 and the ink to 1.175.

This example makes the 8x8 digits four times larger and trains on 500 of them.

```python
import numpy as np
from nupyml import nn
from nupyml.datasets import load_digits

digits = load_digits()
images = -0.1 + 1.275 * np.kron(digits.images[:700] / 16, np.ones((4, 4)))
labels = digits.target[:700]

model = nn.LeNet5(rng=0)
optimizer = nn.Adam(model.parameters(), lr=0.005)
loss = nn.CrossEntropyLoss()
rng = np.random.RandomState(0)
for epoch in range(8):
    for batch in np.array_split(rng.permutation(500), 16):
        optimizer.zero_grad()
        loss(model(images[batch]), labels[batch]).backward()
        optimizer.step()

accuracy = (model(images[500:]).data.argmax(axis=1) == labels[500:]).mean()
print(accuracy > 0.85)
# True
```

The output layer is a dense layer. The paper uses distances to fixed codes of the characters.

## Multiple instance learning

A label can belong to a set of rows when no single row has a label. An example is a clip that holds a wake word at an unknown time. The set is a bag. The multiple instance assumption says that a bag is positive when one or more of its rows are positive.

`AttentionMILPooling` gives one weight to each row of a bag and returns the weighted mean. The weights come from a small network, so training selects the rows that matter. `AttentionMILClassifier` puts an instance network in front of the pooling and one logistic unit behind it. `fit` takes a list of bags of any length and one label for each bag.

```python
import numpy as np
from nupyml import nn

rng = np.random.RandomState(0)
y = np.arange(60) % 2
X = [rng.normal(size=(rng.randint(3, 8), 2)) for _ in range(60)]
for bag, label in zip(X, y):
    bag[0, 0] += 4 * label  # one row of each positive bag holds the event

model = nn.AttentionMILClassifier(learning_rate=0.02, random_state=0).fit(X, y)
print(model.score(X, y) > 0.9)
print(int(np.argmax(model.attention_weights(X)[1])))
# True
# 0
```

The weights of one bag sum to 1. They rank the rows of that bag and are not probabilities of a row label. Read them only for a bag that the model finds positive.

## Generative and self-supervised models

| Group | Classes and functions |
| :--- | :--- |
| Autoencoders | `AutoEncoder`, `DenoisingAutoEncoder`, `SparseAutoEncoder`, `VAE`, `ConditionalVAE`, `VQVAE`, `VectorQuantizer` |
| Adversarial | `GAN`, `Generator`, `Discriminator`, `WGANLoss`, `GANLoss`, `NonSaturatingGANLoss` |
| Flows | `RealNVP`, `MAF`, `MADE`, `Glow`, `NeuralSplineFlow`, `AffineCoupling` |
| Diffusion | `DDPM`, `NoisePredictor`, `ddim_sample`, `cosine_beta_schedule`, `linear_beta_schedule` |
| Self-supervised | `SimCLR`, `BYOL`, `BarlowTwins`, `SimSiam`, `MaskedAutoEncoder`, `KnowledgeDistillation` |

Read the generative modules in this order: autoencoder, GAN, VQ-VAE, flows, diffusion, MADE, RBM. Each one gives up something that the previous one kept and gets something back. Which one gives up what is more instructive than any single model. `nupyml/nn/vqvae.py` implements the straight-through estimator, which is a deliberate wrong derivative that is the honest choice.

## Estimator wrappers

`MLPClassifier` and `MLPRegressor` wrap a multilayer perceptron behind `fit` and `predict`. They accept the solvers `adam`, `sgd` and `lbfgs`, and the options `early_stopping` and `warm_start`. They pass `check_estimator` and work in pipelines.

## Saving weights

`Module.save(path)` writes `state_dict()` to an npz file, and `Module.load(path)` reads it back. `state_dict()` holds the parameters and the buffers of the module and of each child. [Export to ONNX](../10-export-onnx.md) writes a module for another runtime.

---
[← Automatic differentiation](autograd.md) · [Home](../index.md) · [Losses, optimizers and schedulers →](losses-and-optimizers.md)
