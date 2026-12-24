# Tutorials
<!-- agent-hint
covers: one page for each family of estimators and layers, with the ideas behind the algorithms, and a page for the choice of an algorithm
source: docs/tutorials/
generated: no
verify: diff <(ls docs/tutorials/*.md | grep -v index.md | xargs -n1 basename | sort) <(grep -o '([a-z0-9-]*\.md)' docs/tutorials/index.md | tr -d '()' | sort -u)
see: ../index.md
-->

Each page explains one family: what its algorithms assume, when they are the wrong tool and how they differ. Read them after [Estimators](../02-estimators.md) and [Neural networks](../03-neural-networks.md).

## Pages

| Page | What you get there |
| :--- | :--- |
| [Which algorithm for which task](which-algorithm.md) | The algorithm to start with for each task, and when to change. |
| [Linear models and discriminant analysis](linear-models.md) | Loss and penalty: the linear models and discriminant analysis. |
| [Trees and ensembles](trees-and-ensembles.md) | CART, bagging, boosting, stacking and mixtures. |
| [Support vector machines and kernel approximation](svm.md) | Margins, the kernel trick, SMO and kernel approximation. |
| [Neighbours, naive Bayes, Gaussian processes and wrappers](neighbors-bayes-gp.md) | Neighbours, naive Bayes, Gaussian processes, calibration and wrappers. |
| [Clustering and mixtures](clustering.md) | What each clustering algorithm assumes, and Gaussian mixtures with EM. |
| [Decomposition, manifolds and covariance](decomposition-and-manifolds.md) | PCA, NMF, ICA, manifold learning and covariance estimates. |
| [Data preparation](data-preparation.md) | Scalers, encoders, vectorisers, imputers, selectors and data sets. |
| [Evaluation, metrics and tuning](evaluation-and-tuning.md) | Cross-validation without leaks, search, and the choice of a metric. |
| [Automatic differentiation](autograd.md) | Forward and reverse mode, the tape, the VJP and gradcheck. |
| [Layers and architectures](layers-and-architectures.md) | Layers, recurrent and attention blocks, architectures and generative models. |
| [Losses, optimizers and schedulers](losses-and-optimizers.md) | What each loss and optimizer is sensitive to. |
| [Probabilistic graphical models and hidden Markov models](graphical-models.md) | Bayesian networks, inference and hidden Markov models. |
| [Anomaly detection and drift](anomaly-and-drift.md) | Anomaly scores, out-of-distribution detection, rejectors and drift detectors. |
| [Text, topics and language models](text-and-topics.md) | Topic models, ranking, language models, stems, sound keys, language identification and generation metrics. |
| [Multi-label and active learning](multilabel-and-active.md) | Label sets and the choice of examples to label. |
| [Optimal transport and metric learning](optimal-transport.md) | Transport distances and metric learning. |
| [Graphs and embeddings](graphs-and-embeddings.md) | Graph algorithms, graph networks and embeddings of words, nodes, items and facts. |
| [Survival, change points and copulas](survival-changepoint-copula.md) | Censored data, change points, control charts and dependence. |
| [Encoders and feature engineering](encoders.md) | Target encoders that bound leakage, and feature selectors. |
| [Image processing and vision](image.md) | Descriptors, filters, thresholds, morphology, colour, hashes, motion, quality, segmentation and geometry. |
| [Imbalanced data and recommenders](imbalance-and-recommenders.md) | Resampling, balanced ensembles, recommenders and ratings from comparisons. |
| [AutoML searchers and meta-learning](automl-and-meta.md) | Budgeted search and meta-learning. |
| [Other families](other-families.md) | Time series, speech, stream sketches, causal, explain, fairness, rl, evolutionary, optimize and more. |

The [API reference](../api/index.md) lists every public class and function. The [library map](../04-library-map.md) groups them by area.
