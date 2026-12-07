# Install and first model
<!-- agent-hint
covers: how to install nupyml from PyPI or from a clone, and fit a first model
source: pyproject.toml, nupyml/__init__.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 02-estimators.md
-->

This page installs nupyml and fits a first model. The package needs Python 3.10 or later, numpy 2.0 or later and scipy 1.13 or later.

## Example

```python
from nupyml.datasets import load_iris
from nupyml.model_selection import train_test_split
from nupyml.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
model = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
print(model.predict(Xte[:5]), yte[:5])
print(round(model.score(Xte, yte), 4))
# [0 0 0 0 0] [0 0 0 0 0]
# 0.9556
```

## Steps

1. Install the package from PyPI in a virtual environment. All releases are prereleases. Give the prerelease option, so that the installer still takes the newest alpha after a stable release exists.

   ```bash
   uv venv && uv pip install --prerelease=allow nupyml
   ```

   `pip install --pre nupyml` does the same without `uv`.

2. Run the example above. The first call to `load_iris` reads a data set that ships inside the package.

3. To change the code or run the tests, clone the repository and install it with the test extra. The extra adds pytest, scikit-learn, pandas, matplotlib, onnx and onnxruntime. None of them is necessary at run time. `nupyml.export` imports onnx when it runs, and `set_output(transform="pandas")` imports pandas.

   ```bash
   git clone https://github.com/TigreGotico/nupyml
   cd nupyml
   uv venv && uv pip install -e ".[test]"
   ```

4. Run one test file. The full suite takes 10 to 15 minutes on CI.

   ```bash
   .venv/bin/python -m pytest tests/test_base.py -q
   ```

## Two front doors

nupyml has two APIs with one style.

- Estimators follow the scikit-learn contract: `fit`, `predict`, `transform`, `get_params`, `set_params` and `clone`. See [Estimators](02-estimators.md).
- The neural network stack is a small PyTorch-shaped API over a tape-based autograd engine. See [Neural networks](03-neural-networks.md).

The `examples/` directory holds three runnable scripts: `classic_ml_tour.py`, `mlp_moons.py` and `char_transformer.py` (a character-level transformer).

## Optional pandas integration

pandas is not required. When it is installed, transformers record `feature_names_in_`, check column names at `transform` time and can return a data frame. The call `StandardScaler().set_output(transform="pandas").fit_transform(df)` returns a data frame.

## Limits

- Everything runs on the CPU. nupyml starts no threads and no processes, and no estimator has an `n_jobs` argument. The BLAS library of numpy can use more than one thread for matrix products.
- Pure numpy and scipy code has no compiled kernels. scikit-learn runs compiled code, and nupyml does not aim at its speed.

## Reference

| Item | Value |
| :--- | :--- |
| Python | 3.10 or later |
| Run-time dependencies | `numpy>=2.0`, `scipy>=1.13` |
| Test extra | `pytest`, `scikit-learn>=1.7`, `pandas`, `matplotlib>=3.10`, `onnx>=1.17`, `onnxruntime>=1.20` |
| ONNX extra (`nupyml[onnx]`) | `onnx>=1.17` |
| License | Apache-2.0 |

---
[Home](index.md) · [Estimators →](02-estimators.md)
