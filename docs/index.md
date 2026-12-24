# nupyml documentation
<!-- agent-hint
covers: the reading order of the docs and one line for each page
source: docs/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: ../README.md
-->

nupyml is a machine learning and neural network library with the scikit-learn API. It needs only numpy and scipy at run time, and it is written to be read.

![Best baseline score for 26 of 35 benchmark tasks on a 0 to 1 scale: 9 tasks reach 0.99 or more, and the lowest is diabetes_regression at 0.365.](img/bench_scoreboard.png)

`img/plot_bench_scoreboard.py` makes this figure from `bench/results.json`. The [benchmarks page](05-benchmarks.md) lists all tasks.

## Quickstart

```bash
uv venv && uv pip install --prerelease=allow nupyml
```

```python
from nupyml.datasets import load_breast_cancer
from nupyml.model_selection import train_test_split, RandomizedSearchCV
from nupyml.pipeline import make_pipeline
from nupyml.preprocessing import StandardScaler
from nupyml.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

pipe = make_pipeline(StandardScaler(), SVC())
search = RandomizedSearchCV(pipe, {"svc__C": [0.1, 1, 10]}, n_iter=3, cv=5,
                            scoring="roc_auc", random_state=0).fit(Xtr, ytr)
print(search.best_params_, search.score(Xte, yte))
# {'svc__C': 1} 0.9883040935672515
```

## Pages

| Page | What you get there |
| :--- | :--- |
| [Install and first model](01-install.md) | Install from PyPI or from a clone, and fit a first model |
| [Estimators](02-estimators.md) | The estimator contract, pipelines, cross-validation, search, metrics and `check_estimator` |
| [Neural networks](03-neural-networks.md) | Tensor, Module, a training loop, sequence lengths, `gradcheck`, save and load |
| [Library map](04-library-map.md) | What each area of the library holds, with class counts |
| [Benchmarks](05-benchmarks.md) | The bench suite: write a submission or a task, run the harness |
| [Reading guide](06-reading-guide.md) | The order in which to read the code, and the files worth reading |
| [Contributing](07-contributing.md) | Add an estimator or a layer, test rules, commit rules |
| [Statistics and inference](08-statistics.md) | Regression with p-values, diagnostics, hypothesis tests, comparison of models, MCMC and conformal prediction |
| [Sequence labelling](09-sequence-labelling.md) | Five taggers on hashed feature ids: input forms, weights, fitted tables. A joint intent and slot model. A neural tagger on word and character ids |
| [Export to ONNX](10-export-onnx.md) | Write an `nn` module as an ONNX file, read it back, and the classes that export |
| [Export taggers](11-export-taggers.md) | The ONNX graph of a tagger and the int16 weight table |
| [Export estimators](12-export-estimators.md) | The ONNX graph of a fitted linear model, tree, forest, gradient boosting, scaler, PCA, naive Bayes, k-means or pipeline |
| [Save and load](13-save-load.md) | Write a fitted estimator to one file with no pickle, and read it back |
| [Export to torch and loom](14-export-torch-loom.md) | The torch twin of a tagger or a layer stack, and the loom file of a linear tagger |
| [Signal processing](15-signal.md) | Borders, windows, the inverse STFT, mel bands, peaks, source location from delays and DTW on frames |
| [Tutorials](tutorials/index.md) | One page per family: the ideas behind the algorithms, and a page that helps you to choose one |
| [API reference](api/index.md) | Every public class and function, generated from the package |
| [Timeline](https://tigregotico.github.io/nupyml/) | The algorithms by year, each with its source, links and import line |

## Design in one paragraph

Every estimator follows one contract: `fit`, `predict` or `transform`, parameters set in `__init__` and never changed there, and learned attributes with a trailing underscore. Estimators therefore compose in a `Pipeline` and work with the `*SearchCV` classes. `check_estimator` runs the checks of the contract on an estimator. Each class that fails a check is listed in `tests/conformance_xfail.json`. Where the fast way differs from the obvious way, the code says why.
