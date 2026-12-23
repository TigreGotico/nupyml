# Contributing
<!-- agent-hint
covers: how to add an estimator or a layer, how to test it, and the commit and pull request rules
source: AGENTS.md, nupyml/base.py, nupyml/utils/estimator_checks.py, tests/, tools/regenerate.py, tools/timeline/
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
5. Export the name in the `__all__` of the subpackage. [The API reference](api/index.md) and `nupyml.registry` are built from `__all__`. A class is public when no part of its module path and no part of its name starts with an underscore, or when a public package holds it under a public name. `tests/test_registry_contract.py` fails when a public class is not in `__all__`. Give an internal class a name that starts with an underscore, and do not import it into a public package under a public name.
6. A class that needs a constructor argument gets an entry in `ARGUMENTS` of `tests/registry_cases.py`. `tests/test_registry.py` runs `check_estimator` on the class. When the class fails a check, run `benchmarks/conformance_report.py --only <subpackage>` to list it in `tests/conformance_xfail.json`.
7. Add a test file `tests/test_<topic>.py`. One file covers one topic.
8. When you add a public function to `nupyml.feature_selection`, `nupyml.metrics`, `nupyml.ranking.metrics`, `nupyml.sequence.distance` or `nupyml.utils`, a saved file can name it. Check that the function reads and writes no file, starts no process and imports nothing outside `nupyml`, `numpy`, `scipy` and the standard library. See [Save and load](13-save-load.md).
9. Add a [timeline entry](#add-a-timeline-entry) with the source of the algorithm.
10. Run `PYTHONPATH=. python tools/regenerate.py` and commit the files that it changed. See [Rebuild the generated files](#rebuild-the-generated-files).

## Rebuild the generated files

Do not edit a generated file by hand. This command writes the files that a pull request keeps current, and lists the files that changed:

```bash
PYTHONPATH=. python tools/regenerate.py
```

It writes the API reference, `tests/registry_names.txt`, `tests/loadable_functions.json` and the timeline data. It also writes the figures of `bench/results.json` and `benchmarks/results/onnx_support.json`, with their data, alt texts and tables. `tests/test_registry.py` compares the registry with `registry_names.txt`, and names each class that the list and the registry do not share. The command also reports each public name that has no timeline entry. With `--check` it changes nothing and exits with code 1 when one of these files is stale. It uses no network and it runs no benchmark. `--help` gives the details.

A new subpackage needs one more line, in `AREAS` of `docs/img/plot_library_map.py`.

## Refresh the aggregates

An aggregate counts the whole library, so each new class changes it. A feature pull request does not change these files:

- `docs/img/library_map.json` and `docs/img/library_map.png`
- the alt text and the table of the library map
- `benchmarks/results/registry_count.json`

Refresh them in a `chore:` pull request after a group of merges, and before a release:

```bash
PYTHONPATH=. python tools/regenerate.py --aggregates
NUPYML_CHECK_AGGREGATES=1 python -m pytest tests/test_docs.py -q
```

Without `NUPYML_CHECK_AGGREGATES`, the tests skip the check of the aggregates.

## Merge `dev` into a branch

1. Run `git fetch origin`, then `git --attr-source=origin/dev merge origin/dev`. The option reads `.gitattributes` from `dev`, also when the branch does not have the file yet.
2. When a generated file or an aggregate has a conflict, take the side of `dev`: `git checkout --theirs -- <file>`. For a documentation page, do this only for a generated part. `tests/test_registry.py` holds no count: take the side of `dev` there too.
3. When the branch changed an [aggregate](#refresh-the-aggregates), take the file of `dev`, also with no conflict: `git checkout origin/dev -- <file>`.
4. When `tools/timeline/records.json` or `links.json` has a conflict, keep the blocks of both sides. Each key is one block. Do not drop a record with `"via": "read"` or `"reference"`, because `verify.py` cannot find it again. Then run `python tools/timeline/verify.py`, which looks up each source that has no record.
5. Run `PYTHONPATH=. python tools/regenerate.py`.
6. Commit the merge and the files that the command changed.

The files in `tools/timeline/entries/`, `tools/timeline/helpers.txt` and `tests/registry_names.txt` use the `union` merge of git, which keeps the lines of both sides. The tests report a name that is there twice, and `regenerate.py` reports a `+` line that the merge moved or removed. GitHub does not use `.gitattributes`: when GitHub reports a conflict, do these steps in a clone and push.

## Add a layer

1. Subclass `nn.Module`. Store parameters as `nn.Parameter` and child layers as attributes. Keep each child in an attribute, or in a list, tuple or dict of an attribute. The module finds its children by a walk of its attributes.
2. Define `forward` with `Tensor` operations. The backward pass follows from the tape.
3. Check each new primitive with `gradcheck`. See [Neural networks](03-neural-networks.md).
4. Test that `eval()` and `state_dict()` reach all parameters.
5. A public class or function that takes a seed makes one generator from it with `check_random_state` and passes the generator down. Add the arguments of a module to `MODULES` in `tests/test_seeding.py`, or a call of a function to `FUNCTIONS` in `tests/seeding_cases.py`.

## Add a timeline entry

A new algorithm needs an entry on [the timeline page](https://tigregotico.github.io/nupyml/) with its source. `tests/test_timeline.py` fails when a public class or function has no entry and is not in `tools/timeline/helpers.txt`. The pull request that adds a public name also adds its timeline entry, or adds the name to `helpers.txt`.

The source is the earliest public work that gives the algorithm in the form that nupyml has. Put an older work that has only a part of the idea, and a later version of the source, on `+` lines. For example, the source of the random forest is Breiman (2001), because the class uses bootstrap samples and random features at each split. The random decision forests of Ho (1995) are on a `+` line.

1. Add a line to `tools/timeline/entries/<family>.txt`, next to a related algorithm:

   ```text
   cluster.KMeans | k-means | 1967 | MacQueen | Some methods for classification and analysis of multivariate observations | K-means clustering | | Splits the points into k groups and moves each centre to the mean of its group until nothing changes. |
   ```

   The fields are the names, the plain name, the year, the surnames of all authors, the title, the Wikipedia page, the ids, one sentence and a note. The ids are `doi:`, `arxiv:`, `acl:` or `url:` values. A line that starts with `+` adds another source: year, surnames, title, ids. Write a note only when one of the sources confirms it. Write `1981?` for the year when an older source can exist. The page then shows a warning.
2. Look up the source. The script asks public bibliographies for each new source and prints `ok`, `YEAR` or `NONE`. It refuses a book review, an abstract and a record with an author that the entry does not name, so read the record that it found. Commit `tools/timeline/records.json` with the entry. The page marks a source with no matching record.

   ```bash
   python tools/timeline/verify.py
   ```
3. Run `PYTHONPATH=. python tools/regenerate.py`.
4. Look at the page. The `Pages` workflow builds and deploys it from `dev`.

   ```bash
   python -m http.server -d site 8080
   ```

`PYTHONPATH=. python tools/timeline/check_links.py` checks the links of the page over the network. Run it by hand after `regenerate.py`, and commit `links.json`.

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
