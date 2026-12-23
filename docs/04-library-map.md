# Library map
<!-- agent-hint
covers: what each area of nupyml holds, with the subpackages and the number of public classes
source: docs/api/surface.json, docs/img/plot_library_map.py
generated: docs/img/plot_library_map.py (figure and table rows)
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

![Public classes by library area: Neural networks has the most at 219, and Export and Vision have the fewest at 4. The library has 821 public classes in 78 modules. Bars add the public functions of each area.](img/library_map.png)

`img/plot_library_map.py` makes this figure from `api/surface.json`.

## Areas

Counts are public classes. A public name is an entry of `__all__`.

| Area | Subpackages | Public classes | What it holds |
| :--- | :--- | ---: | :--- |
| Neural networks | `nn`, `autograd`, `gnn` | 219 | The autograd engine, layers, losses, optimizers, architectures and graph networks. |
| Linear, kernel and nonparametric models | `linear_model`, `svm`, `discriminant`, `kernel_approximation`, `random_projection`, `gaussian_process`, `nonparametric`, `ordinal`, `isotonic` | 77 | Regularised, outlier-resistant and Bayesian linear models, margins, kernels, Gaussian processes, GAMs. |
| Statistics and probabilistic models | `stats`, `inference`, `pgm`, `hmm`, `causal`, `survival`, `changepoint`, `copula` | 73 | Regression with inference, MCMC, conformal prediction, graphical models, causal and survival methods. |
| Unsupervised learning | `cluster`, `mixture`, `decomposition`, `manifold`, `cross_decomposition`, `covariance`, `matrix`, `tensor` | 57 | Clustering, mixtures, factorisation, embeddings, covariance estimates and low-rank recovery. |
| Optimisation and decision making | `optimize`, `evolutionary`, `rl` | 54 | Numerical optimisation, evolutionary search and reinforcement learning. |
| Data preparation | `preprocessing`, `feature_extraction`, `impute`, `feature_selection`, `encoders`, `datasets` | 48 | Scalers, encoders, vectorisers, imputers, feature selectors and data sets. |
| Other supervised learning | `neighbors`, `naive_bayes`, `multiclass`, `multilabel`, `semi_supervised`, `calibration`, `active`, `imbalance`, `meta` | 48 | Neighbours, naive Bayes, multi-class and multi-label wrappers, calibration, resampling, active and few-shot learning. |
| Trees and ensembles | `tree`, `ensemble` | 47 | CART, forests, boosting variants, stacking and mixtures. |
| Time series and sequences | `timeseries`, `tsclass`, `sequence`, `signal` | 45 | Forecasting, series classification, sequence taggers, sequence distances and signal transforms. |
| Text and embeddings | `text`, `topic`, `embed` | 40 | Language models, topic models and embeddings. |
| Evaluation and tuning | `model_selection`, `metrics`, `pipeline`, `explain`, `fairness` | 33 | Splitters, searches, metrics, pipelines, explanations and fairness measures. |
| Anomaly and drift | `anomaly`, `outlier`, `drift` | 24 | Outlier scores, out-of-distribution detection and stream drift detectors. |
| Search and streaming | `search`, `streaming`, `patterns` | 17 | Nearest-neighbour indexes, sketches, online learners and pattern mining. |
| Recommendation and ranking | `recommend`, `ranking` | 15 | Matrix factorisation, neural recommenders and learning to rank. |
| Estimator contract | `base`, `utils`, `dummy`, `registry`, `persistence` | 8 | Base classes, input checks, baseline estimators, the list of public classes and save and load without pickle. |
| Graphs and transport | `graph`, `optimal_transport`, `metric_learning` | 8 | Graph algorithms, optimal transport and learned distances. |
| Export | `export` | 4 | ONNX files for modules, taggers and estimators, the int16 weight table of a tagger and the NLTK converter. |
| Vision | `image` | 4 | Descriptors, filters, segmentation and geometry. |

## How to find a class

1. Find the area in the table.
2. Open the tutorial for that family in the [tutorials index](tutorials/index.md).
3. Open the page of the subpackage in the [API reference](api/index.md) for signatures.
4. Read the module docstring of the subpackage. It explains what the family assumes and when it is the wrong tool.

## Reference

| File | Content |
| :--- | :--- |
| `api/surface.json` | Subpackage to class and function names, with counts |
| `api/generate.py` | Builds `api/` from the installed package |
| `img/library_map.json` | The data of the figure and the table above |

---
[← Neural networks](03-neural-networks.md) · [Home](index.md) · [Benchmarks →](05-benchmarks.md)
