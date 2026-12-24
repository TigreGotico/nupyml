# nupyml.nn
<!-- agent-hint
covers: public classes and functions of nupyml.nn, with signatures
source: nupyml/nn/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ALiBi` | class | `(n_heads)` | Attention with Linear Biases: penalise distant tokens, no position vectors. |
| `AMSGrad` | class | `(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08)` | Adam with a NON-DECREASING second-moment (Reddi et al., 2018). |
| `ActiveContourLoss` | class | `(weight=1.0, eps=1e-08)` | Penalise the BOUNDARY, not just per-pixel overlap (Chen et al., 2019). |
| `AdaBelief` | class | `(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08)` | Adam that adapts to the BELIEF in the gradient (Zhuang et al., 2020). |
| `AdaBound` | class | `(params, lr=0.001, final_lr=0.1, betas=(0.9, 0.999), gamma=0.001, eps=1e-08)` | Adam that TRANSITIONS into SGD via dynamic learning-rate bounds |
| `Adadelta` | class | `(params, rho=0.95, eps=1e-06)` | Adagrad's fix that needs NO learning rate (Zeiler, 2012). |
| `Adafactor` | class | `(params, lr=0.01, beta2=0.999, eps=1e-30)` | Sublinear-memory Adam by FACTORING the second moment (Shazeer & Stern, 2018). |
| `Adagrad` | class | `(params, lr=0.01, eps=1e-10)` | Per-parameter learning rates from the ACCUMULATED squared gradient. |
| `Adam` | class | `(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0, decoupled=False)` | Adaptive Moment Estimation: momentum and per-parameter scaling together. |
| `AdamW` | class | `(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01)` | Adam with weight decay DECOUPLED from the adaptive scaling. |
| `Adamax` | class | `(params, lr=0.002, betas=(0.9, 0.999), eps=1e-08)` | Adam with the INFINITY norm for the second moment (Kingma & Ba, 2015). |
| `Adan` | class | `(params, lr=0.01, betas=(0.98, 0.92, 0.99), eps=1e-08, weight_decay=0.0)` | Adaptive Nesterov Momentum -- look-ahead on the gradient DIFFERENCE |
| `AffineCoupling` | class | `(dim, mask, hidden=(64,), rng=None)` | One RealNVP layer: copy half, affine-transform the other half. |
| `AngularLoss` | class | `(alpha_deg=45.0)` | Constrain the ANGLE at the negative, not a distance (Wang et al., 2017). |
| `ApproxNDCGLoss` | class | `(temperature=1.0)` | Optimise the RANKING metric directly, smoothly (Qin et al., 2010). |
| `ArcFaceLoss` | class | `(in_features, n_classes, scale=30.0, margin=0.5, rng=None)` | CosFace's cousin: the margin goes on the ANGLE, not the cosine. |
| `AsymmetricLoss` | class | `(gamma_pos=1.0, gamma_neg=4.0, clip=0.05)` | Asymmetric loss for long-tailed MULTI-LABEL classification (Ben-Baruch, 2020). |
| `AttentionMILClassifier` | class | `(hidden_layer_sizes=(64,), attention_size=32, gated=False, learning_rate=0.001, alpha=0.0001, batch_size=16, max_iter=100, tol=0.0001, n_iter_no_change=10, random_state=None)` | Binary classifier for bags of instances, trained from one label per bag. |
| `AttentionMILPooling` | class | `(in_features, attention_size=128, gated=False, rng=None)` | Weighted mean of the instances of a bag, with learned weights. |
| `AutoEncoder` | class | `(n_features, latent_dim, hidden=(64,), rng=None, output_activation=<class 'nupyml.nn.layers.Sigmoid'>)` | Encoder and decoder trained to reconstruct the input through a bottleneck. |
| `AvgPool2d` | class | `(kernel_size=2, stride=None)` |  |
| `BCELoss` | class | `(eps=1e-12)` | Binary cross-entropy over probabilities in (0, 1). |
| `BCEWithLogitsLoss` | class | `()` | Binary cross-entropy from logits, computed the stable way. |
| `BYOL` | class | `(n_features, hidden=(64,), embed_dim=32, proj_dim=16, tau=0.99, rng=None)` | Bootstrap Your Own Latent -- self-supervision with NO negatives at all |
| `BalancedSoftmaxLoss` | class | `(samples_per_class)` | Correct the softmax for the TRAINING class prior (Ren et al., 2020). |
| `BarlowTwins` | class | `(n_features, hidden=(64,), embed_dim=32, lambda_=0.005, rng=None)` | Redundancy-reduction self-supervision (Zbontar et al., 2021). |
| `BarronLoss` | class | `(alpha=1.0, c=1.0)` | ONE outlier-tolerant loss with a tunable shape (Barron, 2019). |
| `BatchHardTripletLoss` | class | `(margin=1.0)` | Triplet loss that mines its own hardest triples inside each batch. |
| `BatchNorm1d` | class | `(num_features, eps=1e-05, momentum=0.1)` | Normalise each feature across the batch, then re-scale it learnably. |
| `BatchNorm2d` | class | `(num_features, eps=1e-05, momentum=0.1)` |  |
| `BernoulliRBM` | class | `(n_components=64, learning_rate=0.05, batch_size=32, n_iter=20, cd_k=1, random_state=None)` | An RBM over binary units, trained by contrastive divergence. |
| `Bidirectional` | class | `(input_size, hidden_size, cell='lstm', rng=None)` | Read a sequence BOTH ways and combine (Schuster & Paliwal, 1997). |
| `BoundaryLoss` | class | `()` | Weight errors by their distance to the true BOUNDARY (Kervadec et al., 2019). |
| `BoxRegressionLoss` | class | `(mode='ciou')` | IoU-family losses for bounding boxes: the metric IS the objective |
| `BoxRegressionLoss2` | class | `(mode='eiou')` | ``BoxRegressionLoss`` with EIoU as the default mode (Zhang 2021). |
| `CRF` | class | `(num_labels, reduction='mean')` | Scores whole label paths on top of the emissions of a network. |
| `CTCBeamSearch` | class | `(beam_width=100, blank=0, alphabet=None, separator=' ', language_model=None, lm_weight=0.5, word_score=0.0, phrases=None, phrase_score=0.5, min_log_prob=-inf)` | Decode CTC log-probabilities into the most probable label sequences. |
| `CTCLoss` | class | `(blank=0, reduction='mean', zero_infinity=False)` | CTC loss over log-probabilities, summing across every valid alignment. |
| `CapsuleLayer` | class | `(n_in, d_in, n_out, d_out, routing_iters=3, rng=None)` | Vector neurons routed by AGREEMENT, not by pooling (Sabour et al., 2017). |
| `CausalConv1d` | class | `(in_ch, out_ch, kernel_size, dilation=1, rng=None)` | A dilated CAUSAL 1-D convolution: output t depends only on inputs <= t. |
| `CausalLanguageModel` | class | `(vocab_size, embed_dim=64, num_heads=4, num_layers=2, max_len=128, rng=None)` | A decoder-only (GPT-style) language model over token ids. |
| `CenterLoss` | class | `(n_classes, n_features, rng=None)` | Pull each sample toward a learned centre for its class. |
| `CharbonnierLoss` | class | `(eps=0.001)` | A smooth L1 that large errors move little (Charbonnier / pseudo-Huber): ``sqrt((y-p)^2 + eps^2)``. |
| `CircleLoss` | class | `(margin=0.25, gamma=64.0)` | Weight each pair by HOW FAR it still has to move (Sun et al., 2020). |
| `ClassBalancedLoss` | class | `(samples_per_class, beta=0.999, gamma=0.0)` | Reweight classes by their EFFECTIVE number of samples (Cui et al., 2019). |
| `ConditionalNeuralProcess` | class | `(x_dim=1, y_dim=1, hidden=32, r_dim=32, rng=None)` | Learn to regress a whole FAMILY of functions, with uncertainty |
| `ConditionalVAE` | class | `(n_features, latent_dim, n_classes, hidden=(64,), rng=None, output_activation=<class 'nupyml.nn.layers.Sigmoid'>)` | A VAE that is told the class, so generation can be steered. |
| `ContrastiveLoss` | class | `(margin=1.0)` | Pull matching pairs together, and push non-matching pairs past a margin. |
| `Conv2d` | class | `(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, rng=None)` | Slide learned filters over an image. |
| `CosFaceLoss` | class | `(in_features, n_classes, scale=30.0, margin=0.35, rng=None)` | Softmax classification with an additive margin on the cosine. |
| `CosineAnnealingLR` | class | `(optimizer, T_max, eta_min=0.0)` | Decay the learning rate along a cosine curve from ``lr`` to ``eta_min``. |
| `CrossEntropyLoss` | class | `()` | Negative log-likelihood over softmax probabilities, from raw logits. |
| `CyclicalLR` | class | `(optimizer, max_lr, step_size=2000)` | Triangular cycling between a low and high LR (Smith, 2017). |
| `DDPM` | class | `(n_features, T=200, hidden=(128, 128), schedule='linear', rng=None)` | Denoising diffusion probabilistic model. |
| `DINOLoss` | class | `(n_dim, student_temp=0.1, teacher_temp=0.04, center_momentum=0.9)` | Self-distillation: match a SHARPENED teacher (Caron et al., 2021). |
| `DataLoader` | class | `(X, y=None, batch_size=32, shuffle=True, random_state=None)` | Iterate over (X, y) [or just X] in shuffled mini-batches. |
| `DeepBeliefNetwork` | class | `(hidden_layer_sizes=(64, 32), learning_rate=0.05, n_iter=20, readout_epochs=200, readout_lr=0.1, random_state=None)` | Stack RBMs and train them ONE LAYER AT A TIME (Hinton et al., 2006). |
| `DeepSets` | class | `(in_dim, hidden=64, out_dim=1, rng=None)` | Permutation-INVARIANT network over a set (Zaheer et al., 2017). |
| `DenoisingAutoEncoder` | class | `(n_features, latent_dim, hidden=(64,), noise='gaussian', noise_level=0.3, rng=None, output_activation=<class 'nupyml.nn.layers.Sigmoid'>)` | Corrupt the input, reconstruct the original. |
| `DiceLoss` | class | `(smooth=1.0)` | 1 - Dice coefficient: optimise OVERLAP, not per-pixel correctness. |
| `DifferentiableNeuralComputer` | class | `(n_slots=16, slot_dim=8, input_dim=8, controller_dim=64, rng=None, addressing='dynamic')` | The NTM's successor: memory it can ALLOCATE and free (Graves et al., 2016). |
| `Discriminator` | class | `(n_features, hidden=(64, 64), rng=None)` | Data in, one logit out: high means real. |
| `DistillationLoss` | class | `(temperature=4.0, alpha=0.5)` | Train a small model to imitate a big one's soft predictions. |
| `Dropout` | class | `(p=0.5, rng=None)` |  |
| `ELU` | class | `(alpha=1.0)` | Exponential Linear Unit: linear for positive x, ``alpha*(e^x - 1)`` below. |
| `EMA` | class | `(params, decay=0.999)` | Exponential Moving Average of the weights -- a smoothed "shadow" model. |
| `EchoStateNetwork` | class | `(n_reservoir=200, spectral_radius=0.95, sparsity=0.1, leak=1.0, ridge=1e-06, washout=10, random_state=None)` | A random recurrent RESERVOIR with only the readout trained (Jaeger, 2001). |
| `Embedding` | class | `(num_embeddings, embedding_dim, rng=None)` | A learned vector per discrete token. |
| `EnergyBasedModel` | class | `(dim, hidden=64, langevin_steps=20, langevin_lr=0.1, rng=None)` | Learn an unnormalised density and SAMPLE it with Langevin (LeCun, Du & Mordatch). |
| `EvidentialLoss` | class | `(n_classes, lam=0.1)` | Make a classifier say how much it does NOT know (Sensoy et al., 2018). |
| `ExponentialLR` | class | `(optimizer, gamma=0.95)` | Multiply the LR by ``gamma`` every epoch -- smooth geometric decay. |
| `FastGRNN` | class | `(input_size, hidden_size, w_rank=None, u_rank=None, rng=None)` | FastGRNN over a sequence: a :class:`FastGRNNCell` at each time step. |
| `FastGRNNCell` | class | `(input_size, hidden_size, w_rank=None, u_rank=None, rng=None)` | One time step of FastGRNN, a gated recurrent cell with one gate. |
| `FiLM` | class | `(condition_features, num_features, rng=None)` | Scale and shift each feature map by amounts that another input gives. |
| `Flatten` | class | `()` |  |
| `FocalLoss` | class | `(gamma=2.0, alpha=None)` | Cross-entropy that stops easy examples from drowning out hard ones. |
| `FocalTverskyLoss` | class | `(alpha=0.3, beta=0.7, gamma=1.33, eps=1e-06)` | Tversky index, focused on hard regions (Abraham & Khan, 2019). |
| `GAN` | class | `(latent_dim, n_features, hidden=(64, 64), rng=None, loss=None, output_activation=None)` | A generator and a discriminator, plus the alternating training step. |
| `GANLoss` | class | `()` | The original minimax objective. |
| `GATv2` | class | `(in_dim, out_dim, rng=None)` | Graph Attention Network v2 -- learn how much each neighbour matters |
| `GE2ELoss` | class | `(method='softmax', init_w=10.0, init_b=-5.0)` | Generalised end-to-end loss for speaker verification. |
| `GELU` | class | `()` |  |
| `GHMLoss` | class | `(bins=10)` | Gradient Harmonizing Mechanism for classification (Li et al., 2019). |
| `GIN` | class | `(in_dim, hidden=32, n_layers=2, eps=0.0, rng=None)` | Graph Isomorphism Network -- the maximally-expressive message-passing GNN |
| `GLU` | class | `(dim=-1)` | Gated Linear Unit: split the input, and let one half GATE the other. |
| `GRU` | class | `(input_size, hidden_size, rng=None)` | Gated Recurrent Unit: the LSTM's idea with two gates instead of three. |
| `GaussianNoiseAugment` | class | `(sigma=0.1, rng=None)` | The simplest augmentation that defines a non-trivial invariance. |
| `GeneralizedCrossEntropy` | class | `(q=0.7)` | An interpolation between CE and MAE for noisy labels (Zhang & Sabuncu, 2018). |
| `Generator` | class | `(latent_dim, n_features, hidden=(64, 64), rng=None, output_activation=None, batchnorm=True)` | Noise in, data out. |
| `Glow` | class | `(dim, n_flows=4, hidden=32, rng=None)` | A normalizing flow with invertible LINEAR mixing (Kingma & Dhariwal, 2018). |
| `GraphTransformer` | class | `(dim, rng=None)` | Attention over a GRAPH, with edge features (Dwivedi & Bresson, 2020). |
| `GroupNorm` | class | `(num_groups, num_channels, eps=1e-05)` | Normalise within groups of channels -- batch-independent. |
| `GumbelSoftmax` | class | `(tau=1.0, hard=False, axis=-1, rng=None)` | :func:`gumbel_softmax` as a layer with its own noise generator. |
| `HighwayNetwork` | class | `(dim, rng=None)` | A layer that LEARNS how much to transform vs pass through (Srivastava, 2015). |
| `HingeEmbeddingLoss` | class | `(margin=1.0, squared=False)` | ``max(0, 1 - y*z)`` over +/-1 targets: the SVM loss, as an nn module. |
| `HuberLoss` | class | `(delta=1.0)` | Quadratic for small errors, linear for large ones. |
| `HyperNetwork` | class | `(context_dim, in_dim, out_dim, hidden=16, rng=None)` | A network that GENERATES another network's weights (Ha et al., 2017). |
| `InfoNCELoss` | class | `(temperature=0.07)` | Contrastive loss with a temperature. The engine of self-supervised learning. |
| `InstanceNorm` | class | `(num_features, eps=1e-05)` | Normalise each channel of each example independently -- for style. |
| `IoULoss` | class | `(smooth=1.0)` | 1 - Jaccard index: ``\|X and Y\| / \|X or Y\|``. |
| `KAN` | class | `(in_dim, out_dim, n_basis=8, grid_range=(-2, 2), rng=None)` | Kolmogorov-Arnold Network: learnable activations on the EDGES (Liu, 2024). |
| `KLDivLoss` | class | `()` | KL divergence between a target distribution and a predicted one. |
| `KnowledgeDistillation` | class | `(student, teacher, temperature=4.0, alpha=0.5, lr=0.01, epochs=30, batch_size=32, random_state=None)` | Train a small STUDENT to mimic a large TEACHER's soft predictions |
| `LAMB` | class | `(params, lr=0.001, betas=(0.9, 0.999), eps=1e-06, weight_decay=0.0)` | Layer-wise Adaptive Moments for large-BATCH training (You et al., 2020). |
| `LARC` | class | `(params, lr=0.01, momentum=0.9, weight_decay=0.0001, eps=1e-08)` | LARS with the trust ratio CLIPPED to 1 (Ginsburg, 2018). |
| `LARS` | class | `(params, lr=0.01, momentum=0.9, weight_decay=0.0001, eps=1e-08, clip=False)` | Layer-wise Adaptive Rate Scaling -- one trust ratio per layer (You, 2017). |
| `LDAMLoss` | class | `(class_counts, max_margin=0.5, scale=1.0, weight=None)` | Cross-entropy with a larger margin for rare classes. |
| `LRScheduler` | class | `(optimizer)` | Base class: set the ``lr`` of ``optimizer`` at each ``step`` (one epoch). |
| `LSTM` | class | `(input_size, hidden_size, rng=None)` | Long Short-Term Memory: a protected cell state, controlled by gates. |
| `LabelSmoothingCrossEntropy` | class | `(eps=0.1)` | Cross-entropy against softened targets rather than one-hot ones. |
| `LayerNorm` | class | `(normalized_shape, eps=1e-05)` | Normalise each sample across its own features. |
| `LeNet5` | class | `(n_classes=10, rng=None)` | LeNet-5 (LeCun, Bottou, Bengio and Haffner, 1998, "Gradient-based |
| `LeakyReLU` | class | `(negative_slope=0.01)` |  |
| `Linear` | class | `(in_features, out_features, bias=True, rng=None)` | A fully connected layer: ``y = x @ W + b``. |
| `LinearAttention` | class | `(embed_dim, rng=None)` | Attention in LINEAR time via a kernel feature map (Katharopoulos, 2020). |
| `Lion` | class | `(params, lr=0.0001, betas=(0.9, 0.99), weight_decay=0.0)` | Lion: a sign-based optimizer, discovered by program SEARCH. |
| `ListMLELoss` | class | `()` | Listwise ranking loss: the Plackett-Luce likelihood of the correct order |
| `ListNetLoss` | class | `()` | Rank a whole LIST at once, not pair by pair (Cao et al., 2007). |
| `LogCoshLoss` | class | `()` | ``log(cosh(x))``: MSE near zero, MAE far away, smooth everywhere. |
| `LogitAdjustmentLoss` | class | `(priors, tau=1.0)` | Bake the class PRIOR into the loss for long-tailed data (Menon et al., 2020). |
| `Lookahead` | class | `(base_optimizer, k=5, alpha=0.5)` | Wrap any optimizer: let it explore, then pull back toward a slow average. |
| `MADE` | class | `(n_features, hidden=(64, 64), rng=None)` | Masked autoencoder for distribution estimation, over binary data. |
| `MAELoss` | class | `()` |  |
| `MAF` | class | `(n_features, n_transforms=5, hidden=(32, 32), lr=0.01, n_epochs=200, random_state=None)` | Masked Autoregressive Flow: stack autoregressive transforms (Papamakarios, 2017). |
| `MLPClassifier` | class | `(hidden_layer_sizes=(100,), activation='relu', solver='adam', alpha=0.0001, batch_size=32, learning_rate=0.001, max_iter=200, tol=0.0001, n_iter_no_change=10, early_stopping=False, validation_fraction=0.1, warm_start=False, random_state=None, verbose=False)` |  |
| `MLPRegressor` | class | `(hidden_layer_sizes=(100,), activation='relu', solver='adam', alpha=0.0001, batch_size=32, learning_rate=0.001, max_iter=200, tol=0.0001, n_iter_no_change=10, early_stopping=False, validation_fraction=0.1, warm_start=False, random_state=None, verbose=False)` |  |
| `MMCELoss` | class | `(kernel_width=0.2)` | Make CONFIDENCE match ACCURACY, differentiably (Kumar et al., 2018). |
| `MSELoss` | class | `()` |  |
| `MSLELoss` | class | `()` | Mean squared error in LOG space -- penalise relative, not absolute, error. |
| `MarginRankingLoss` | class | `(margin=0.0)` | ``max(0, -y*(s1 - s2) + margin)``: learn an ORDER, not a value. |
| `MaskedAutoEncoder` | class | `(n_features, hidden=(64,), embed_dim=32, mask_ratio=0.5, rng=None)` | Hide part of the input, then predict what was hidden. |
| `MaskedLinear` | class | `(in_features, out_features, rng=None)` | A Linear layer with a fixed binary mask applied to its weights. |
| `MaskingAugment` | class | `(p=0.3, rng=None)` | Randomly zero a fraction of features. |
| `MatryoshkaEncoder` | class | `(encoder, dim, normalize=True)` | Run an encoder and keep the first ``dim`` values of each embedding. |
| `MatryoshkaLoss` | class | `(loss, dims, weights=None, normalize=False)` | Apply an embedding loss to the first ``m`` values of each vector, for each ``m``. |
| `MaxPool2d` | class | `(kernel_size=2, stride=None)` | Downsample by keeping the largest activation per window. |
| `Maxout` | class | `(in_features, out_features, pieces=2, rng=None)` | Each output is the largest of ``pieces`` affine functions of the input. |
| `Mish` | class | `()` | Mish: ``x * tanh(softplus(x))``. Smoother still than SiLU. |
| `MixtureDensityNetwork` | class | `(in_dim, n_components=3, hidden=32, rng=None)` | Predict a DISTRIBUTION over the target, not a point (Bishop, 1994). |
| `ModernHopfieldNetwork` | class | `(patterns, beta=8.0)` | Associative memory that IS attention (Ramsauer et al., 2020). |
| `Module` | class | `()` | Base class. Parameters, child modules and buffers are found by walking |
| `ModuleList` | class | `(modules=())` |  |
| `MultiHeadAttention` | class | `(embed_dim, num_heads, rng=None)` | Run several attention operations in parallel over slices of the features. |
| `MultiSimilarityLoss` | class | `(alpha=2.0, beta=50.0, base=0.5)` | Weight pairs by their similarity RELATIVE to the other pairs (Wang, 2019). |
| `NLLLoss` | class | `()` | Negative log likelihood over log-probabilities. |
| `NPairsLoss` | class | `()` | One anchor against many negatives at once, as a softmax. |
| `Nadam` | class | `(params, lr=0.002, betas=(0.9, 0.999), eps=1e-08)` | Adam with Nesterov momentum: look ahead before you step. |
| `NaturalGradient` | class | `(params, lr=0.1, damping=0.001, decay=0.95)` | Precondition the gradient by the (diagonal) FISHER information. |
| `NeuralODE` | class | `(dim, hidden=32, n_steps=10, rng=None)` | Continuous-depth network: the hidden state evolves by an ODE (Chen, 2018). |
| `NeuralSplineFlow` | class | `(dim, n_flows=4, n_bins=8, hidden=32, rng=None, min_bin=0.001)` | A normalizing flow with expressive SPLINE couplings (Durkan et al., 2019). |
| `NeuralTuringMachine` | class | `(n_slots=16, slot_dim=8, input_dim=8, controller_dim=32, rng=None)` | A controller with an addressable external MEMORY (Graves et al., 2014). |
| `NoisePredictor` | class | `(n_features, hidden=(128, 128), time_dim=32, rng=None)` | eps_theta(x_t, t): given a noisy sample and its noise level, name the noise. |
| `NonSaturatingGANLoss` | class | `()` | The fix everyone actually uses: flip the generator's objective. |
| `NovoGrad` | class | `(params, lr=0.01, betas=(0.95, 0.98), eps=1e-08, weight_decay=0.0)` | Adam's adaptivity with ONE second-moment number per layer (Ginsburg, 2019). |
| `OneCycleLR` | class | `(optimizer, max_lr, total_steps, pct_start=0.3)` | The 1cycle policy: warm up to a peak, then anneal below the start |
| `Optimizer` | class | `(params, lr)` | Base class: update ``params`` from their gradients with step size ``lr``. |
| `PReLU` | class | `(num_parameters=1, init=0.25)` | ``max(0, x) + a * min(0, x)`` with a learned slope ``a``. |
| `Parameter` | class | `(data)` |  |
| `PermutationInvariantLoss` | class | `(pair_loss=None)` | Loss of the best one-to-one match of estimated and true sources. |
| `PointNet` | class | `(point_dim=3, n_classes=2, hidden=64, rng=None)` | A network invariant to the ORDER of its inputs (Qi et al., 2017). |
| `PointerNetwork` | class | `(hidden=32, rng=None)` | An output distribution over the INPUT positions (Vinyals et al., 2015). |
| `PoissonNLLLoss` | class | `(log_input=True, eps=1e-08)` | Negative log-likelihood for COUNT targets under a Poisson model. |
| `PolyLoss` | class | `(epsilon=1.0)` | Cross-entropy plus a first-order polynomial correction (Leng et al., 2022). |
| `PolynomialLR` | class | `(optimizer, total_iters, power=1.0)` | Decay the LR to zero along a polynomial of the training fraction. |
| `PositionalEncoding` | class | `(embed_dim, max_len=5000)` | Add position information, since attention is order-blind. |
| `ProxyAnchorLoss` | class | `(n_classes, dim, margin=0.1, alpha=32.0, rng=None)` | Metric learning against learnable class PROXIES (Kim et al., 2020). |
| `QuantileLoss` | class | `(quantile=0.5)` | Pinball loss: fit a QUANTILE instead of the mean. |
| `RAdam` | class | `(params, lr=0.001, betas=(0.9, 0.999), eps=1e-08)` | Rectified Adam: fix Adam's unreliable, high-variance early steps. |
| `RMSNorm` | class | `(dim, eps=1e-08)` | Root-mean-square norm: scale by the RMS, skip the mean-centering. |
| `RMSprop` | class | `(params, lr=0.01, alpha=0.99, eps=1e-08, weight_decay=0.0)` |  |
| `RNN` | class | `(input_size, hidden_size, rng=None)` | The plain recurrent layer: ``h = tanh(x @ W_ih + h @ W_hh + b)``. |
| `RankNetLoss` | class | `()` | Learn an ORDER from pairwise preferences (Burges et al., 2005). |
| `ReLU` | class | `()` |  |
| `ReZero` | class | `(layer)` | A residual connection ``x + a * layer(x)`` with ``a`` starting at 0. |
| `RealNVP` | class | `(dim, n_layers=6, hidden=(64,), rng=None)` | A stack of coupling layers, with the masks alternating. |
| `RelativePositionAttention` | class | `(dim, max_len=64, rng=None)` | Attention with a learned bias for each relative position (after Shaw et al., 2018). |
| `ResidualBlock` | class | `(dim, hidden=None, rng=None)` | A pre-norm residual MLP block: ``x + FF(norm(x))``. |
| `RotaryPositionalEmbedding` | class | `(dim, base=10000.0)` | RoPE: rotate q and k so their dot product depends on relative position. |
| `SAM` | class | `(base_optimizer, rho=0.05)` | Sharpness-Aware Minimisation -- seek FLAT minima (Foret et al., 2021). |
| `SELU` | class | `()` | Scaled ELU: an activation that keeps activations normalised BY ITSELF. |
| `SGD` | class | `(params, lr=0.01, momentum=0.0, nesterov=False, weight_decay=0.0)` | Stochastic gradient descent, optionally with momentum. |
| `SMAPELoss` | class | `()` | Symmetric mean absolute percentage error -- a bounded relative loss. |
| `SSIMLoss` | class | `(c1=0.0001, c2=0.0009)` | Optimise for perceived STRUCTURE, not per-pixel error (Wang et al., 2004). |
| `SWA` | class | `(params)` | Stochastic Weight Averaging -- average the weights along the SGD trajectory. |
| `ScaleNorm` | class | `(dim, eps=1e-05)` | ``g * x / \|x\|`` along the last axis, with one learned length ``g``. |
| `SeesawLoss` | class | `(class_counts, p=0.8, q=2.0)` | Rebalance the punishment of negative classes for long-tailed data |
| `SequenceTagger` | class | `(num_words, num_labels, embed_dim=64, hidden_size=64, num_layers=1, cell='lstm', num_chars=None, char_dim=16, char_filters=32, char_kernel=3, dropout=0.0, crf=True, rng=None)` | One label for each token: embedding, BiLSTM or BiGRU stack, linear, CRF. |
| `Sequential` | class | `(*layers)` |  |
| `SetTransformer` | class | `(in_dim, embed_dim=32, num_heads=4, out_dim=1, rng=None)` | Attention-based set model with pooling-by-attention (Lee et al., 2019). |
| `Shampoo` | class | `(params, lr=0.01, eps=0.0001, update_freq=1, weight_decay=0.0)` | Precondition each gradient by the geometry of its OWN history (Gupta, 2018). |
| `SiLU` | class | `()` | SiLU / Swish: ``x * sigmoid(x)``. A smooth ReLU that dips below zero. |
| `SiameseNetwork` | class | `(encoder)` | Twin encoders with SHARED weights, for learning a similarity metric. |
| `Sigmoid` | class | `()` |  |
| `SimCLR` | class | `(n_features, hidden=(64,), embed_dim=32, proj_dim=16, temperature=0.5, rng=None)` | Contrastive self-supervised learning. |
| `SimSiam` | class | `(in_dim, hidden=64, proj_dim=32, rng=None)` | Self-supervised learning with NO negatives, no collapse (Chen & He, 2021). |
| `SmoothL1Loss` | class | `(beta=1.0)` | Huber with ``delta = beta``, scaled so the quadratic region has slope 1. |
| `SoftTripleLoss` | class | `(n_classes, dim, n_centers=2, gamma=10.0, margin=0.01, scale=20.0, random_state=None)` | Give each class SEVERAL centres, not one (Qian et al., 2019). |
| `Softmax` | class | `(axis=-1)` |  |
| `Softplus` | class | `()` | ``log(1 + e^x)``: a smooth ReLU whose output is strictly positive. |
| `SparseAutoEncoder` | class | `(n_features, latent_dim, hidden=(64,), rho=0.05, beta=1.0, rng=None, output_activation=<class 'nupyml.nn.layers.Sigmoid'>)` | Wide bottleneck, but most units must stay off. |
| `SpatialTransformer` | class | `(in_h, in_w, rng=None)` | Let the network WARP its own input before reading it (Jaderberg, 2015). |
| `SpectralNorm` | class | `(layer, n_power_iterations=1, dim=None, eps=1e-12, rng=None)` | Divide the weight of a layer by its largest singular value. |
| `SqueezeExcitation` | class | `(channels, reduction=4, rng=None)` | Channel attention: recalibrate features by their global importance |
| `StateSpaceModel` | class | `(in_dim, state_dim=16, out_dim=1, rng=None)` | A trainable linear state-space (diagonal SSM) for long sequences |
| `StepLR` | class | `(optimizer, step_size, gamma=0.1)` |  |
| `StochasticDepth` | class | `(block, survival_prob=0.8, rng=None)` | Randomly SKIP an entire residual block during training. |
| `SupConLoss` | class | `(temperature=0.1)` | Supervised contrastive loss (Khosla et al., 2020). |
| `SwiGLU` | class | `(dim, hidden_dim=None, rng=None)` | GLU with a SiLU gate and its own weights -- the modern transformer FFN. |
| `SymmetricCrossEntropy` | class | `(alpha=1.0, beta=1.0, clip=-4.0)` | CE + reverse-CE, for NOISY labels (Wang et al., 2019). |
| `Tanh` | class | `()` |  |
| `TemporalConvNet` | class | `(in_ch, channels=16, n_layers=3, kernel_size=2, rng=None)` | A stack of dilated causal convolutions with residuals (Bai et al., 2018). |
| `TransformerDecoderLayer` | class | `(embed_dim, num_heads, ff_dim=None, rng=None)` | One decoder-only (GPT-style) block: causal self-attention + feed-forward. |
| `TransformerEncoderLayer` | class | `(embed_dim, num_heads, ff_dim=None, dropout=0.0, rng=None)` | Attention, then a feed-forward network, each wrapped in a residual. |
| `TripletLoss` | class | `(margin=1.0)` | Require the positive to be closer than the negative, by a margin. |
| `TukeyBiweightLoss` | class | `(c=4.685)` | Cap an outlier's influence ENTIRELY once it is far enough (Beaton, 1974). |
| `TverskyLoss` | class | `(alpha=0.3, beta=0.7, smooth=1.0)` | Dice, with false positives and false negatives priced separately. |
| `TweedieLoss` | class | `(power=1.5)` | Deviance for the Tweedie family, over a log-link prediction. |
| `VAE` | class | `(n_features, latent_dim, hidden=(64,), rng=None, output_activation=<class 'nupyml.nn.layers.Sigmoid'>)` | Variational autoencoder: an autoencoder that is actually a generative model. |
| `VAELoss` | class | `(beta=1.0, recon_loss='bce')` | Negative ELBO: reconstruction + beta * KL. |
| `VGAE` | class | `(in_dim, hidden=32, latent=16, rng=None)` | Embed a graph by RECONSTRUCTING its edges, probabilistically (Kipf & Welling). |
| `VICRegLoss` | class | `(sim_coef=25.0, var_coef=25.0, cov_coef=1.0)` | Variance-Invariance-Covariance regularisation (Bardes et al., 2022). |
| `VQVAE` | class | `(n_features, code_dim=8, n_codes=32, hidden=(64,), beta=0.25, rng=None, output_activation=<class 'nupyml.nn.layers.Sigmoid'>)` | An autoencoder whose bottleneck is a codebook lookup. |
| `VectorQuantizer` | class | `(n_codes, code_dim, beta=0.25, rng=None)` | Snap each input vector to its nearest codebook entry. |
| `VisionTransformer` | class | `(img_size, patch_size, n_classes, embed_dim=32, depth=2, n_heads=4, rng=None)` | A plain transformer over image PATCHES (Dosovitskiy et al., 2021). |
| `WARPLoss` | class | `(margin=1.0, rng=None)` | Weighted approximate-rank pairwise loss, for ranking many labels. |
| `WGANLoss` | class | `()` | Wasserstein GAN: replace the classifier with a distance estimate. |
| `WSABIEClassifier` | class | `(n_components=32, margin=1.0, learning_rate=0.01, max_norm=10.0, max_iter=50, random_state=None)` | Classify among many labels by a dot product in a shared small space. |
| `WarmupLR` | class | `(optimizer, warmup_steps)` | Ramp the learning rate UP, then decay it as ``1/sqrt(step)``. |
| `WassersteinLoss` | class | `()` | The critic loss that made GANs trainable. |
| `WaveNet` | class | `(in_ch, residual_ch=16, skip_ch=16, out_ch=1, n_layers=4, kernel_size=2, rng=None)` | Dilated causal convolutions with GATED activations (van den Oord, 2016). |
| `WeightNorm` | class | `(layer, dim=None)` | Write the weight of a layer as a length ``g`` times a direction ``v``. |
| `WingLoss` | class | `(w=10.0, eps=2.0)` | Wing loss for regression of small targets (Feng et al., 2018). |
| `Yogi` | class | `(params, lr=0.01, betas=(0.9, 0.999), eps=0.001)` | Control Adam's second-moment GROWTH additively (Zaheer et al., 2018). |
| `causal_mask` | function | `(T)` | Lower-triangular mask: position i may see only positions <= i. |
| `clip_grad_norm` | function | `(params, max_norm)` | Rescale all gradients so their combined norm never exceeds ``max_norm``. |
| `cosine_beta_schedule` | function | `(T, s=0.008)` | Nichol & Dhariwal (2021): destroy the signal more gently in the middle. |
| `crps_ensemble` | function | `(forecast_samples, y)` | A PROPER score for probabilistic forecasts (Gneiting & Raftery, 2007). |
| `ctc_greedy_decode` | function | `(log_probs, blank=0)` | Decode by taking the best label per frame, then collapsing. |
| `cutmix` | function | `(X, y, alpha=1.0, n_classes=None, rng=None)` | Paste a PATCH of one image onto another, and mix labels by patch area. |
| `ddim_sample` | function | `(ddpm, n, n_steps=20, eta=0.0, rng=None)` | Sample a trained diffusion model DETERMINISTICALLY, in few steps |
| `distribution_focal_loss` | function | `(logits, target, bin_edges)` | Learn a DISTRIBUTION over box offsets, not a point (Li et al., 2020). |
| `drop_path` | function | `(x, drop_prob, training, rng=None)` | Per-EXAMPLE stochastic depth: drop the block for some rows of the batch. |
| `energy_score` | function | `(forecast_samples, y)` | The multivariate CRPS -- a proper score for VECTOR forecasts (Gneiting, 2008). |
| `gradient_penalty` | function | `(critic, real, fake, rng=None)` | Penalise the critic's gradient norm away from 1 (WGAN-GP). |
| `gumbel_softmax` | function | `(logits, tau=1.0, hard=False, axis=-1, rng=None)` | A differentiable sample of a categorical variable. |
| `kl_divergence_normal` | function | `(mu, logvar)` | ``KL(N(mu, sigma^2) \|\| N(0, 1))``, in closed form. |
| `linear_beta_schedule` | function | `(T, beta_start=0.0001, beta_end=0.02)` | How fast to destroy the data. |
| `lovasz_hinge` | function | `(logits, labels)` | A differentiable surrogate for the IoU (Jaccard) loss (Berman et al., 2018). |
| `low_rank_approximation` | function | `(W, rank)` | Factor a weight matrix ``W (m x n)`` into ``A (m x r) @ B (r x n)`` via SVD. |
| `magnitude_prune` | function | `(model, sparsity=0.5)` | Zero the smallest-magnitude weights GLOBALLY (Han et al., 2015). |
| `mixup` | function | `(X, y, alpha=0.2, n_classes=None, rng=None)` | Train on BLENDS of pairs of examples, with blended labels. |
| `pcgrad` | function | `(task_grads)` | PCGrad: project away CONFLICTING task gradients (Yu et al., 2020). |
| `quantize_weights` | function | `(model, bits=8)` | Round each parameter to ``2**bits`` uniform levels (post-training). |
| `region_mutual_information` | function | `(pred, target)` | Tie a segmentation to its target through MUTUAL INFORMATION (Zhao et al., 2019). |
| `scaled_dot_product_attention` | function | `(q, k, v, mask=None)` | ``softmax(Q K' / sqrt(d)) V``. |
| `soft_dtw` | function | `(x, y, gamma=1.0)` | A DIFFERENTIABLE dynamic time warping distance (Cuturi & Blondel, 2017). |
| `timestep_embedding` | function | `(t, dim)` | Sinusoidal embedding of the timestep, as in transformer position encoding. |

---
[← nupyml.neighbors](neighbors.md) · [Home](../index.md) · [nupyml.nonparametric →](nonparametric.md)
