# Save and load
<!-- agent-hint
covers: nupyml.save and nupyml.load for a fitted estimator, the file layout, the node kinds, the errors and the limits
source: nupyml/persistence.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_persistence.py tests/test_docs.py -q
see: 12-export-estimators.md, 03-neural-networks.md, 02-estimators.md
-->

`nupyml.save` writes a fitted estimator to one file, and `nupyml.load` returns an equal object. The file holds no pickle. Each array and each value of the loaded object is equal to the original, bit for bit. An array that is a view is restored as a contiguous copy, so a matrix product can add in another order and the last bits of a result can differ (the round-trip test allows a difference of 1e-12 of the largest value).

## Example

```python
import json
import os
import tempfile

import numpy as np
import nupyml
from nupyml.datasets import load_iris
from nupyml.decomposition import PCA
from nupyml.linear_model import LogisticRegression
from nupyml.pipeline import Pipeline
from nupyml.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
train, test = np.arange(150) % 5 != 0, np.arange(150) % 5 == 0
model = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=3)),
                  ("clf", LogisticRegression())]).fit(X[train], y[train])

path = os.path.join(tempfile.mkdtemp(), "iris.npz")
nupyml.save(model, path)
loaded = nupyml.load(path)
print(type(loaded).__name__, [name for name, _ in loaded.steps])
print(np.array_equal(loaded.predict(X[test]), model.predict(X[test])))
print(np.array_equal(loaded.predict_proba(X[test]), model.predict_proba(X[test])))

with np.load(path, allow_pickle=False) as archive:
    header = json.loads(archive["header"].tobytes().decode())
    print(sorted(archive.files)[:4], len(archive.files))
print(header["format"], [o["__estimator__"] for o in header["objects"]])
# Pipeline ['scale', 'pca', 'clf']
# True
# True
# ['a0', 'a1', 'a2', 'a3'] 11
# 1 ['pipeline.Pipeline', 'preprocessing.StandardScaler', 'decomposition.PCA', 'linear_model.LogisticRegression', 'preprocessing.LabelEncoder']
```

`save(obj, path)` takes a fitted `BaseEstimator`: a classic estimator, a `Pipeline` or a tagger of `nupyml.sequence`. It also takes a `nupyml.export.NltkVocabulary`, the ids of a tagger that comes from NLTK. `load(path)` takes no other argument. `save` adds no suffix to `path`.

## What the file holds

The file is an `.npz` archive that `np.savez` writes without compression.

| Entry | Content |
| :--- | :--- |
| `header` | A strict JSON document, stored as a `uint8` array |
| `a0`, `a1`, ... | One array of the object each |

The header has four keys.

| Key | Content |
| :--- | :--- |
| `format` | The file format, 1 |
| `nupyml` | The version of nupyml that wrote the file |
| `objects` | One entry for each estimator and each helper object, in the order in which `save` found them |
| `root` | The node of the saved object |

An object that occurs twice in the tree is stored once, and `load` restores it as one object. This holds for an estimator, a helper object and an array. A cycle of objects ends. A chain of 5000 linked objects needs no recursion, because `save` visits the objects through a queue.

## Node kinds

| Node | Python value |
| :--- | :--- |
| JSON scalar | `None`, `bool`, `int`, `float`, `str` |
| `{"__float__": "nan"}` | A `float` that is `nan`, `inf` or `-inf`, so that the header stays strict JSON |
| `{"__scalar__": key}` | A numpy scalar, stored as the 0-d array entry `key`. The dtype and the bits stay, also for a complex, a `datetime64` and a `nan` with a payload |
| `{"__array__": key}` | A `numpy.ndarray`, in the entry `key` |
| JSON list | A `list` |
| `{"__tuple__": [...]}`, `{"__set__": [...]}` | A `tuple`, a `set` |
| `{"__dict__": {...}}` | A `dict` with only `str` keys |
| `{"__items__": [[k, v], ...]}` | A `dict` with other keys |
| `{"__counter__": [[k, v], ...]}` | A `collections.Counter`, in its insertion order |
| `{"__defaultdict__": [[k, v], ...], "factory": f}` | A `collections.defaultdict`. `f` is `null`, the name of a builtin type such as `"int"`, or the name `"Counter"`. `save` refuses another factory |
| `{"__bytes__": text}` | A `bytes` value, base64 in the header. A `bytes` key of a `dict` uses the same node |
| `{"__kdtree__": {...}}` | A `scipy.spatial.cKDTree`. `save` stores its `data`, `leafsize` and `boxsize`, and `load` rebuilds the tree |
| `{"__sparse__": format, ...}` | A `scipy.sparse` matrix or array: the format, the dtype and the values stay |
| `{"__generator__": state}`, `{"__random_state__": state}` | A `numpy.random.Generator` or `RandomState`. The loaded object draws the next numbers of the original |
| `{"__function__": name, "module": m}` | A function that `load` accepts (see below), for example `np.tanh` |
| `{"__ref__": n}` | Entry `n` of `objects` |

An entry of `objects` is `{"__estimator__": name, "params": {...}, "state": {...}}` for an estimator. `name` is the name in `nupyml.registry.all_estimators()`, for example `linear_model.LogisticRegression`. `params` are the entries of `get_params(deep=False)`, and `state` holds the other attributes. An entry for a helper object, such as a tree node, is `{"__object__": "module.Class", "state": {...}}`. The class is defined in a module of `nupyml`.

## What `load` checks

`load` runs no code of the file: it uses no `eval` and no pickle, and it imports no module that the file names. It imports the `nupyml` package, and it looks up each name in a module that is loaded.

- An estimator name must be in the registry.
- An object class must be defined in a module of `nupyml`.
- A function must be in the set of "Functions that a file can name".
- A name is one name of the module: `load` follows no dotted path and no attribute of another object.
- An attribute that is a method of the class is refused.
- An object class must not be an estimator or an `nn.Module`. An estimator is an `__estimator__` entry.
- The factory of a `defaultdict` is `null` or a listed name, so `load` calls no function that the file names.
- An attribute that is a property of the class is refused, because its setter runs code.
- The state of a random generator is a plain `dict` of dicts, numbers, strings and arrays. The data of a sparse matrix and of a tree is arrays.
- Each index and index pointer of a sparse matrix must be in the range of its shape.
- A reference `n` must be an `int` from 0 to the number of `objects` minus 1.
- An attribute name between double underscores, such as `__class__`, is refused.
- An array entry is read with `allow_pickle=False`.
- The `format` must be 1.
- The version of the writer and the constructor parameters of each estimator are compared with the installed nupyml, see [Files from another version](#files-from-another-version).

## Files from another version

A file that an older nupyml wrote loads with no warning when it shows no problem. The version number alone is not a problem: most classes do not change between versions. So a library can ship a model file, and its users see no warning after they upgrade nupyml. Such a library needs, as its minimum, the nupyml version that wrote the file.

`load` gives a `UserWarning` in these cases:

| Case | What to do |
| :--- | :--- |
| A newer nupyml wrote the file. Prereleases count: `4.9.0a2` is newer than `4.9.0a1`, and `4.9.0` is newer than both | Upgrade nupyml |
| The version in the file is absent or cannot be read | Make sure that the file is the one that you expect |
| The file lacks a constructor parameter of the class of an estimator. `get_params` and `clone` of the loaded model then fail | Fit and save the model again |
| The file has a constructor parameter that the class does not take | Fit and save the model again |

A parameter warning names the class and the parameter. It shows one time for each file, also when the file holds many estimators of the class. A class that gives a default for an older file, as a class attribute with the name of the parameter, gives no warning.

A class that was removed, or that moved to another subpackage, raises `ValueError`.

`load` does not compare the fitted attributes, such as `coef_`, because no class declares the list of them. A change in these attributes can show only when you call the loaded model. It can also change a result with no error. After an upgrade, compare the predictions of a shipped model with known values.

## Functions that a file can name

`load` calls no function of the file. `predict`, `transform` and `fit` of the loaded model do call the functions that the file names, with values that can also come from the file. A file from a source that you do not trust stays a risk: load a file only when you trust its source.

A file can name only these functions:

- Each public function of `nupyml.feature_selection`, `nupyml.metrics`, `nupyml.ranking.metrics` and `nupyml.sequence.distance`, submodules included, and of `nupyml.utils`.
- `_protected_div` of `nupyml.evolutionary.cartesian_gp`.
- Each numpy ufunc, such as `np.log1p`, and these numpy functions: the reductions, sorting, shape and linear-algebra functions that `NUMPY_FUNCTIONS` in `nupyml/persistence.py` lists, such as `np.mean`, `np.dot` and `np.reshape`.
- Each public function of `numpy.linalg`, `numpy.fft` and `math`.

A numpy scalar type such as `np.float32` and an estimator class of the registry are also accepted. No accepted function reads or writes a file. `save` refuses a function outside this set, so a `FunctionTransformer` on `np.random.default_rng` or `np.emath.sqrt` cannot be saved. `save` also refuses an object with a `__call__` method, such as an `analyzer` of `TfidfVectorizer`.

## Stop words of an older model

`stop_words` as a string, for example `"english"`, raises `ValueError` in `CountVectorizer` and `TfidfVectorizer`. Older versions of nupyml accepted it, and removed each word that is a part of the string, such as `is` or `en`. A model that was fitted that way loads, and its first `transform` raises. Set the attribute on the loaded vectorizer:

```python
from nupyml.feature_extraction import TfidfVectorizer

vectorizer = TfidfVectorizer().fit(["the light is on"])     # in its place, the vectorizer that you loaded
vectorizer.stop_words = None
```

With `ngram_range=(1, 1)` the result is exactly that of the older version, because a removed word has no column. With longer n-grams, give the parts of the string, which is exact for each range:

```python
text = "english"
vectorizer.stop_words = {text[i:j] for i in range(len(text)) for j in range(i + 1, len(text) + 1)}
```

For a vectorizer in a pipeline, use `pipeline.named_steps`. To remove English words, fit again with a list of them.

## Errors

| Error | Cause |
| :--- | :--- |
| `TypeError: cannot save Pipeline.steps[1][1].tree_.left: ...` | The value at the attribute path is of a kind that the table above does not list. The path names the attribute |
| `TypeError: ... is an nn.Module, use Module.save` | The object, or an attribute, is an `nn.Module` |
| `TypeError: save takes an estimator, not ...` | The object is no `BaseEstimator` and no `NltkVocabulary` |
| `ValueError: unknown file format ...` | `format` is not 1 |
| `ValueError: the file names ...` | A function or class is not one that `load` accepts, or the name does not exist |
| `ValueError: unknown default factory ...` | The factory of a `defaultdict` is absent or is not a listed name |
| `ValueError: the file sets the attribute ...` | The name is a property or a method of the class, or has double underscores |
| `ValueError: the file holds a generator state that is not a plain dict` | A random generator state holds another kind of node |
| `ValueError: the file holds scipy data that is not an array` | A sparse matrix or a tree holds another kind of node |
| `ValueError: indices must be < 1` and like messages | An index or index pointer of a sparse matrix is out of the range of its shape |
| `ValueError: the file names the estimator ..., which is not in nupyml.registry` | The estimator name is not in the registry |
| `ValueError: the file holds an unknown node ...` | A node has no known kind |

A failed `save` leaves no file. `save` writes a temporary file in the folder of `path`, and then renames it. The file gets the mode that `open` gives, `0o666` minus the umask: with the umask `0o022`, the mode is `0o644`.

`load` makes an object with `cls.__new__` and sets each attribute with `setattr`. It runs no constructor and no property setter.

## Limits

- An estimator that holds a lambda, a closure, a bound method, a function that a file cannot name, or an `nn.Module` is refused. Examples are the layers of `MLPClassifier` and a user-provided `prior_sampler` of `ABC`. Each remaining registry case and its issue are listed in `tests/persistence_xfail.json`.
- A subclass of an estimator that you define yourself, or another class or function outside `nupyml`, is refused. There is no way to register one.
- An array of dtype `object` is refused, because it needs pickle.
- An array that is a view of another array comes back as a separate array. The two arrays do not share memory after `load`.
- A Python `float` that is `nan` comes back as the standard `nan`, and its payload bits are lost. A numpy scalar or an array keeps the payload.
- A module is saved with `Module.save`, see [Neural networks](03-neural-networks.md).
- For an ONNX file, see [Export estimators](12-export-estimators.md).

## Why no pickle

A pickle file runs code when it loads: it can call any function of any installed package. Opening a model file from another person then runs that person's code. The `.npz` file with a JSON header holds only data. `load` takes each class and each function from a fixed set, and it calls no function of the file. The loaded model calls them, see "Functions that a file can name".

---
[← Export estimators](12-export-estimators.md) · [Home](index.md) · [Export to torch and loom →](14-export-torch-loom.md)
