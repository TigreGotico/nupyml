# nupyml

<!-- agent-hint: numpy and scipy only at runtime. Tests are in tests/ and compare with scikit-learn, scipy or a closed form. Run one test file, never the full suite. Never edit nupyml/version.py. -->

nupyml is a machine learning and neural network library. It needs only numpy
and scipy. The code is written to be read.

## Repo map

| Path | Content |
| :--- | :--- |
| `nupyml/base.py`, `nupyml/utils/` | `BaseEstimator`, `clone`, estimator checks |
| `nupyml/linear_model/`, `svm/`, `tree/`, `ensemble/`, `neighbors/`, `naive_bayes/` | Supervised models |
| `nupyml/cluster/`, `mixture/`, `decomposition/`, `manifold/`, `anomaly/` | Unsupervised models |
| `nupyml/nn/`, `autograd/`, `optimize/` | Neural networks, automatic differentiation, optimizers |
| `nupyml/preprocessing/`, `feature_extraction/`, `impute/`, `text/` | Data preparation |
| `nupyml/model_selection/`, `metrics/`, `pipeline/` | Evaluation and tuning |
| `nupyml/search/` | Approximate nearest-neighbour search and sketches |
| `nupyml/stats/`, `inference/`, `pgm/`, `hmm/`, `timeseries/` | Statistics and probabilistic models |
| `nupyml/data/` | Packaged `.npz` data sets |
| `tests/` | One `test_<topic>.py` file per topic |
| `bench/` | Benchmark tasks and scoreboard; `tests/test_bench.py` runs it |
| `docs/` | Documentation, starting at `docs/index.md` |
| `examples/` | Runnable example scripts |
| `site/`, `tools/timeline/` | The timeline page, and its entries and scripts |

## Setup and tests

```bash
uv venv && uv pip install --python .venv/bin/python -e ".[test]" --prerelease=allow
.venv/bin/python -m pytest tests/test_<name>.py -q
```

Run only the test files that your change touches. The full suite takes 10 to
15 minutes on CI.

After a change of a public name, a figure source or a timeline entry, and after
a merge of `dev`, rebuild the generated files. Do not edit them by hand.

```bash
PYTHONPATH=. python tools/regenerate.py
```

Do not change the pictures, their data or `registry_count.json` in a feature
pull request. See "Refresh the aggregates" in `docs/07-contributing.md`.

## Rules

- Runtime code imports only numpy, scipy and the standard library. scikit-learn
  is for tests only. pandas is imported only inside `set_output`, when the
  caller asks for pandas output. onnx is imported only inside `nupyml.export`,
  and torch only inside `to_torch`.
- Each estimator subclasses `BaseEstimator`. Parameters go in `__init__`.
  Learned attributes end in an underscore.
- Each test compares with an independent source: scikit-learn, scipy or a
  closed form. A test never reads its expected value from the code under test.
- A new algorithm needs a timeline entry with its source, in
  `tools/timeline/entries/<family>.txt`. Run `python tools/timeline/verify.py`
  to look up the source, and commit `records.json` with the entry.
- Use conventional commits. Mark a breaking change with `!`.
- Never edit `nupyml/version.py` by hand. The release workflow sets it.
- Open pull requests against `dev`.
