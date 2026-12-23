# nupyml
<!-- agent-hint
covers: what nupyml does, how to install it, one quickstart and the link table into docs/
source: pyproject.toml, nupyml/__init__.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: docs/index.md
-->

nupyml is a machine learning and neural network library with the scikit-learn API. Its only run-time dependencies are numpy and scipy. It has classic estimators, a tape-based autograd engine with `nn` layers and optimizers, and many specialised families. The code is written to be read.

## Install

```bash
pip install --pre nupyml
```

nupyml needs Python 3.11 or later. All releases are prereleases. Give the prerelease option, so that the installer still takes the newest alpha after a stable release exists.

## Quickstart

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

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Documentation index](docs/index.md) | Reading order of all pages |
| [Install and first model](docs/01-install.md) | Install and a first fit |
| [Estimators](docs/02-estimators.md) | The estimator contract, pipelines, search and metrics |
| [Neural networks](docs/03-neural-networks.md) | Autograd, layers, optimizers and a training loop |
| [Library map](docs/04-library-map.md) | What each area of the library holds |
| [Benchmarks](docs/05-benchmarks.md) | The bench suite and its scoreboard |
| [Reading guide](docs/06-reading-guide.md) | The order in which to read the code |
| [Contributing](docs/07-contributing.md) | Add an estimator, test it, submit it |
| [Statistics and inference](docs/08-statistics.md) | Regression inference, MCMC and conformal prediction |
| [Sequence labelling](docs/09-sequence-labelling.md) | Taggers on hashed feature ids |
| [Export to ONNX](docs/10-export-onnx.md) | Write an `nn` module as an ONNX file and read it back |
| [Export taggers](docs/11-export-taggers.md) | The ONNX graph of a tagger and the int16 weight table |
| [Export estimators](docs/12-export-estimators.md) | The ONNX graph of a fitted estimator or pipeline |
| [Save and load](docs/13-save-load.md) | Write a fitted estimator to one file with no pickle |
| [Export to torch and loom](docs/14-export-torch-loom.md) | A torch twin of a model, and the loom file of a linear tagger |
| [Tutorials](docs/tutorials/index.md) | One page per family of algorithms |
| [API reference](docs/api/index.md) | Every public class and function |
| [Timeline](https://tigregotico.github.io/nupyml/) | The algorithms by year, each with its source |

## License

Apache-2.0.
