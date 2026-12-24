# Library map
<!-- agent-hint
covers: what each area of nupyml holds, with the subpackages and a figure of the public classes
source: docs/api/surface.json, docs/img/plot_library_map.py
generated: tools/regenerate.py --aggregates (figure, alt text and table rows)
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 05-benchmarks.md
-->

nupyml has many subpackages. This page groups them into areas and shows how large each area is. [The API reference](api/index.md) lists every name.

## Example

```python
import nupyml.cluster
import nupyml.nn

print("KMeans" in nupyml.cluster.__all__, "Linear" in nupyml.nn.__all__)
print(nupyml.cluster.__doc__.splitlines()[0])
# True True
# Clustering: finding structure without labels.
```

![Public classes by library area: Neural networks has the most, and Export has the fewest. Bars add the public functions of each area.](img/library_map.png)

`img/plot_library_map.py` makes this figure from `api/surface.json`.

## Areas

The figure shows the number of public classes of each area. A public name is an entry of `__all__`.

| Area | Subpackages | What it holds |
| :--- | :--- | :--- |
| Estimator contract | `base`, `utils`, `dummy`, `registry`, `persistence` | Base classes, input checks, baseline estimators, the list of public classes and save and load without pickle. |
| Linear, kernel and nonparametric models | `linear_model`, `svm`, `discriminant`, `kernel_approximation`, `random_projection`, `gaussian_process`, `nonparametric`, `ordinal`, `isotonic` | Regularised, outlier-resistant and Bayesian linear models, margins, kernels, Gaussian processes, GAMs. |
| Trees and ensembles | `tree`, `ensemble` | CART, forests, boosting variants, stacking and mixtures. |
| Other supervised learning | `neighbors`, `naive_bayes`, `multiclass`, `multilabel`, `semi_supervised`, `calibration`, `active`, `imbalance`, `meta` | Neighbours, naive Bayes, multi-class and multi-label wrappers, calibration, resampling, active and few-shot learning. |
| Unsupervised learning | `cluster`, `mixture`, `decomposition`, `manifold`, `cross_decomposition`, `covariance`, `matrix`, `tensor` | Clustering, mixtures, factorisation, embeddings, covariance estimates and low-rank recovery. |
| Anomaly and drift | `anomaly`, `outlier`, `drift` | Outlier scores, out-of-distribution detection and stream drift detectors. |
| Data preparation | `preprocessing`, `feature_extraction`, `impute`, `feature_selection`, `encoders`, `datasets` | Scalers, encoders, vectorisers, imputers, feature selectors and data sets. |
| Evaluation and tuning | `model_selection`, `metrics`, `pipeline`, `explain`, `fairness` | Splitters, searches, metrics, pipelines, explanations and fairness measures. |
| Neural networks | `nn`, `autograd`, `gnn` | The autograd engine, layers, losses, optimizers, architectures and graph networks. |
| Statistics and probabilistic models | `stats`, `inference`, `pgm`, `hmm`, `causal`, `survival`, `changepoint`, `copula` | Regression with inference, MCMC, conformal prediction, graphical models, causal and survival methods. |
| Time series and sequences | `timeseries`, `tsclass`, `sequence`, `signal` | Forecasting, series classification, sequence taggers, sequence distances and signal transforms. |
| Text and embeddings | `text`, `topic`, `embed` | Language models, topic models and embeddings. |
| Export | `export` | ONNX files for modules, taggers and estimators, the int16 weight table of a tagger and the NLTK converter. |
| Graphs and transport | `graph`, `optimal_transport`, `metric_learning` | Graph algorithms, optimal transport and learned distances. |
| Vision | `image` | Descriptors, filters, segmentation and geometry. |
| Recommendation and ranking | `recommend`, `ranking` | Matrix factorisation, neural recommenders and learning to rank. |
| Search and streaming | `search`, `streaming`, `patterns` | Nearest-neighbour indexes, sketches, online learners and pattern mining. |
| Optimisation and decision making | `optimize`, `evolutionary`, `rl` | Numerical optimisation, evolutionary search and reinforcement learning. |

## How to find a class

1. Find the area in the table.
2. Open the tutorial for that family in the [tutorials index](tutorials/index.md).
3. Open the page of the subpackage in the [API reference](api/index.md) for signatures.
4. Read the module docstring of the subpackage. It explains what the family assumes and when it is the wrong tool.

## Reference

| File | Content |
| :--- | :--- |
| `api/surface.json` | Subpackage to class and function names |
| `api/generate.py` | Builds `api/` from the installed package |
| `img/library_map.json` | The data of the figure above |

---
[← Neural networks](03-neural-networks.md) · [Home](index.md) · [Benchmarks →](05-benchmarks.md)
