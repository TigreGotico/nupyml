# Contributing
<!-- agent-hint
covers: how to add an estimator or a layer, how to test it, and the commit and pull request rules
source: AGENTS.md, nupyml/base.py, nupyml/utils/estimator_checks.py, tests/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 08-statistics.md
-->

This page shows how to add an estimator or a layer, how to test it and how to submit the change. The rules come from `AGENTS.md` and from the code that enforces them.

## Example

```python
import numpy as np
from nupyml.base import BaseEstimator, RegressorMixin, check_is_fitted
from nupyml.utils import check_X_y, check_array
from nupyml.utils.estimator_checks import check_estimator


class MeanRegressor(BaseEstimator, RegressorMixin):
    """Predict the training mean, shifted by an offset."""

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.mean_ = float(y.mean())
        return self

    def predict(self, X):
        check_is_fitted(self, "mean_")
        X = check_array(X)
        return np.full(len(X), self.mean_ + self.offset)


print(len(check_estimator(MeanRegressor())))
est = MeanRegressor(offset=1.0).fit(np.zeros((3, 2)), np.array([1.0, 2.0, 3.0]))
print(est.predict(np.zeros((2, 2))))
# 13
# [3. 3.]
```

## Add an estimator

1. Put the class in the subpackage of its family. Subclass `BaseEstimator` and the mixin for its kind.
2. Store each parameter unchanged in `__init__`. Add no validation there.
3. Learn in `fit` only. End each learned attribute with an underscore. Return `self`.
4. When `fit` takes input that is not a table of numbers, set the tag `input` in `_estimator_tags`, for example `_estimator_tags = {"input": "text"}`. Run `check_estimator` on the class. See [Estimators](02-estimators.md) for the input kinds.
5. Export the name in the `__all__` of the subpackage. [The API reference](api/index.md) and `nupyml.registry` are built from `__all__`. Run `PYTHONPATH=. python docs/api/generate.py` to rebuild the reference. A class is public when no part of its module path and no part of its name starts with an underscore, or when a public package holds it under a public name. `tests/test_registry_contract.py` fails when a public class is not in `__all__`. Give an internal class a name that starts with an underscore, and do not import it into a public package under a public name.
6. Update the class counts in `tests/test_registry.py`. That test runs `check_estimator` on the class. A class that needs a constructor argument gets an entry in `ARGUMENTS` of `tests/registry_cases.py`. When the class fails a check, run `benchmarks/conformance_report.py --only <subpackage>` to list it in `tests/conformance_xfail.json`.
7. Run `python benchmarks/registry_count.py`. It writes the class counts to `benchmarks/results/registry_count.json`.
8. Run `PYTHONPATH=. python docs/img/plot_library_map.py`. It writes the figure and its data. Then copy the new counts into the alt text and the table of [the library map](04-library-map.md).
9. Add a test file `tests/test_<topic>.py`. One file covers one topic.
10. When you add a public function to `nupyml.feature_selection`, `nupyml.metrics`, `nupyml.ranking.metrics`, `nupyml.sequence.distance` or `nupyml.utils`, a saved file can name it, and `tests/test_persistence.py` fails. Check that the function reads and writes no file, starts no process and imports nothing outside `nupyml`, `numpy`, `scipy` and the standard library. Then run `PYTHONPATH=. python tests/test_persistence.py`. It writes `tests/loadable_functions.json`. See [Save and load](13-save-load.md).

## Add a layer

1. Subclass `nn.Module`. Store parameters as `nn.Parameter` and child layers as attributes. Keep each child in an attribute, or in a list, tuple or dict of an attribute. The module finds its children by a walk of its attributes.
2. Define `forward` with `Tensor` operations. The backward pass follows from the tape.
3. Check each new primitive with `gradcheck`. See [Neural networks](03-neural-networks.md).
4. Test that `eval()` and `state_dict()` reach all parameters.
5. A public class or function that takes a seed makes one generator from it with `check_random_state` and passes the generator down. Add the arguments of a module to `MODULES` in `tests/test_seeding.py`, or a call of a function to `FUNCTIONS` in `tests/seeding_cases.py`.

## Test rules

- Run only the test files that your change touches. The full suite takes 10 to 15 minutes on CI.
- Each test compares with an independent source: scikit-learn, scipy or a closed form. A test never reads its expected value from the code under test.
- Test that a method does what it claims. A shrinkage estimator shrinks. A conformal interval covers. Add adversarial cases, malformed input and boundary conditions next to the normal case.
- Compare numerically with a reference when one exists. Otherwise compare held-out accuracy.
- A test that needs a package names it in the `test` extra. Only the pandas integration test skips itself when pandas is missing, with `pytest.importorskip`.
- Runtime code imports only numpy, scipy and the standard library, with two optional imports inside functions: pandas in `set_output`, and onnx in `nupyml.export`. scikit-learn is for tests only.

```bash
uv pip install -e ".[test]"
.venv/bin/python -m pytest tests/test_<name>.py -q
.venv/bin/python -m pytest tests/test_docs.py -q
```

`tests/test_docs.py` checks the generated API pages, the figure data, the examples on the documentation pages and the links.

## Code style

- Readability comes first and speed second. When you optimise, keep the clear version legible and explain the optimisation where it lives.
- The library has no compiled extension. Pure numpy and scipy only.
- A docstring or comment states a fact that the code cannot show, such as a constraint, a unit or a source.

## Commits and pull requests

- Use conventional commits. Mark a breaking change with `!`. Use `feat:` only for a user-visible feature.
- Never edit `nupyml/version.py` by hand. The release workflow sets it.
- Open pull requests against `dev`.
- To add a benchmark entry or task, see [Benchmarks](05-benchmarks.md).

---
[← Reading guide](06-reading-guide.md) · [Home](index.md) · [Statistics and inference →](08-statistics.md)
