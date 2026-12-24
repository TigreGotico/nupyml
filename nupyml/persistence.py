"""Save and load a fitted estimator in one ``.npz`` file, with no pickle.

The file has one entry ``header``, a strict JSON document stored as ``uint8``,
and one entry per array (``a0``, ``a1``, ...). ``load`` reads it with
``allow_pickle=False`` and builds only registry estimators and classes of the
``nupyml`` package. A function of the file is one of the set that
``docs/13-save-load.md`` lists; none of them reads or writes a file.
``load`` imports no module that the file names and calls no function of the
file. ``predict``, ``transform`` and ``fit`` of the loaded model do call them,
so a file from a source that you do not trust stays a risk.

The header is ``{"format": 1, "nupyml": version, "objects": [...], "root": node}``.
Each estimator and each helper object is one entry of ``objects`` and a node
refers to it as ``{"__ref__": n}``. A function is ``{"__function__": name,
"module": module}``. A ``Counter`` and a ``defaultdict`` keep their type, and
the factory of a ``defaultdict`` is ``None`` or a type of ``FACTORIES``. An
object that occurs twice is stored once, a cycle ends, and a chain of 5000
linked nodes needs no recursion: the writer visits objects through a queue, and
the nesting of the JSON stays shallow.
"""
import base64
import inspect
import json
import math
import os
import re
import sys
import types
import warnings
from collections import Counter, defaultdict
from functools import cache

import numpy as np

from .version import VERSION_STR

__all__ = ["save", "load"]

FORMAT = 1
# modules outside nupyml whose functions a file may name
REFERENCE_MODULES = ("numpy", "numpy.fft", "numpy.linalg", "math")
# the top-level numpy functions that a file may name, in addition to each ufunc
NUMPY_FUNCTIONS = frozenset("""
    all amax amin angle any argmax argmin argsort around average clip column_stack
    concatenate convolve corrcoef correlate count_nonzero cov cross cumprod cumsum diag diff
    digitize dot einsum expand_dims flip hstack imag inner interp kron max mean median min
    nan_to_num nanmax nanmean nanmedian nanmin nanstd nansum nanvar ones_like outer pad
    percentile prod ptp quantile ravel real reshape roll round searchsorted sinc sort squeeze
    stack std sum take tensordot trace transpose tril triu unique var vdot vstack where
    zeros_like""".split())
# nupyml modules whose functions a file may name: feature scores, metrics, string
# and series distances and array utilities. A function of another module is
# refused. The packages include their submodules.
FUNCTION_PACKAGES = ("nupyml.feature_selection", "nupyml.metrics", "nupyml.ranking.metrics",
                     "nupyml.sequence.distance")
FUNCTION_MODULES = ("nupyml.utils",)
# private nupyml functions that a fitted estimator holds
PRIVATE_FUNCTIONS = frozenset((("nupyml.evolutionary.cartesian_gp", "_protected_div"),))
FUNCTION_TYPES = (types.FunctionType, types.BuiltinFunctionType, np.ufunc, type(np.dot))
FLOATS = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
BIT_GENERATORS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")
# default factories that a file names by their type name
FACTORIES = {t.__name__: t for t in (bool, int, float, complex, str, bytes, list, tuple, set,
                                     frozenset, dict, Counter)}


@cache
def _registry():
    from .registry import all_estimators
    return dict(all_estimators())


def _estimator_name(cls):
    return f"{cls.__module__.split('.')[1]}.{cls.__name__}"


def _version_key(text):
    """A version such as ``4.9.0a1`` as a tuple that sorts, or None for other text."""
    pattern = r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?"
    match = re.fullmatch(pattern, text) if type(text) is str else None
    if match is None:
        return None
    major, minor, build, stage, number = match.groups()
    # "z" sorts a final release after its "a", "b" and "rc" prereleases
    return int(major), int(minor), int(build), stage or "z", int(number or 0)


def _parameter_misfits(obj, saved):
    """Say which constructor parameters the file and the class of ``obj`` do not share."""
    name = _estimator_name(type(obj))
    known = type(obj)._get_param_names()
    messages = [f"the file has the parameter {p!r} of {name}, which this class does not take"
                for p in saved if p not in known]
    # getattr_static also finds a default that the class holds for an older file
    missing = object()
    messages += [f"the file lacks the parameter {p!r} of {name}, so get_params and clone "
                 "of the loaded model fail"
                 for p in known if inspect.getattr_static(obj, p, missing) is missing]
    return messages


def _named(module_name, name):
    """Return what ``name`` holds in a module that a file may name. Import nothing."""
    if type(module_name) is not str or type(name) is not str:
        raise ValueError("the file names a module or a name that is not a string")
    full = f"{module_name}.{name}"
    if module_name.split(".")[0] != "nupyml" and module_name not in REFERENCE_MODULES:
        raise ValueError(f"the file names {full}, outside nupyml, "
                         + ", ".join(REFERENCE_MODULES))
    module = sys.modules.get(module_name)
    found = None if module is None or name.startswith("__") else vars(module).get(name)
    if found is None:
        raise ValueError(f"the file names {full}, which does not exist")
    return found


def _function(module_name, name):
    """Return the function, numpy scalar type or registry class of a ``__function__`` node."""
    found = _named(module_name, name)
    in_nupyml = module_name.split(".")[0] == "nupyml"
    owner = getattr(found, "__module__", "numpy" if isinstance(found, np.ufunc) else None)
    if isinstance(found, type):
        allowed = issubclass(found, np.generic) if module_name == "numpy" else \
            in_nupyml and _is_registry_class(found)
    else:
        allowed = type(found) in FUNCTION_TYPES and _is_listed(module_name, name, found)
    private = any(part.startswith("_") for part in [*module_name.split("."), name])
    if private and (module_name, name) not in PRIVATE_FUNCTIONS:
        allowed = False
    if not allowed or owner != module_name:
        raise ValueError(f"the file names {module_name}.{name}, "
                         "which is not a function or class that a file can name, "
                         "see docs/13-save-load.md")
    return found


def _is_listed(module_name, name, function):
    """Whether a file may name this function. A function that reads or writes files never is."""
    if module_name == "numpy":
        return isinstance(function, np.ufunc) or name in NUMPY_FUNCTIONS
    if module_name in REFERENCE_MODULES or (module_name, name) in PRIVATE_FUNCTIONS:
        return True
    return module_name in FUNCTION_MODULES or any(
        module_name == p or module_name.startswith(p + ".") for p in FUNCTION_PACKAGES)


def _is_registry_class(cls):
    from .base import BaseEstimator
    return issubclass(cls, BaseEstimator) and cls.__module__.startswith("nupyml.") \
        and _registry().get(_estimator_name(cls)) is cls


def _helper_class(dotted):
    """Return the class of an ``__object__`` entry: a nupyml class that is no estimator."""
    from .base import BaseEstimator
    from .nn import Module
    if type(dotted) is not str:
        raise ValueError("the file names a class that is not a string")
    module_name, _, name = dotted.rpartition(".")
    cls = _named(module_name, name)
    if not (module_name.split(".")[0] == "nupyml" and isinstance(cls, type)
            and cls.__module__ == module_name) or issubclass(cls, (BaseEstimator, Module)):
        raise ValueError(f"the file names {dotted}, which is not a class of nupyml")
    return cls


def _is_plain(value):
    if type(value) is dict:
        return all(map(_is_plain, value.values()))
    return type(value) in (str, int, float, np.ndarray)


def _slot_names(cls):
    names = []
    for klass in cls.__mro__:
        slots = klass.__dict__.get("__slots__", ())
        names += [slots] if isinstance(slots, str) else slots
    return [n for n in names if n not in ("__dict__", "__weakref__")]


class _Writer:
    def __init__(self):
        from .nn import Module
        self.module_type = Module
        self.arrays = {}
        self.array_keys = {}
        self.objects = []
        self.object_ids = {}
        self.queue = []
        self.sources = []
        self.sparse_module = sys.modules.get("scipy.sparse")
        self.spatial_module = sys.modules.get("scipy.spatial")
        self.random_module = sys.modules.get("numpy.random")

    def node(self, value, path):
        kind = type(value)
        if value is None or kind in (bool, int, str):
            return value
        if kind is float:
            if math.isfinite(value):
                return value
            return {"__float__": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
        if kind is bytes:
            return {"__bytes__": base64.b64encode(value).decode("ascii")}
        if kind is list:
            return [self.node(v, f"{path}[{i}]") for i, v in enumerate(value)]
        if kind is tuple:
            return {"__tuple__": [self.node(v, f"{path}[{i}]") for i, v in enumerate(value)]}
        if kind is set:
            try:
                value = sorted(value)
            except TypeError:
                value = list(value)
            return {"__set__": [self.node(v, f"{path}{{}}") for v in value]}
        if kind is dict:
            if all(type(k) is str for k in value):
                return {"__dict__": {k: self.node(v, f"{path}[{k!r}]") for k, v in value.items()}}
            return {"__items__": self.items(value, path)}
        if kind is Counter:
            return {"__counter__": self.items(value, path)}
        if kind is defaultdict:
            return {"__defaultdict__": self.items(value, path),
                    "factory": self.factory(value.default_factory, f"{path}.default_factory")}
        if kind is np.ndarray:
            return self.array(value, path)
        if isinstance(value, np.generic):
            if value.dtype.kind in "OV":
                self.refuse(path, value)
            key = f"a{len(self.arrays)}"
            self.arrays[key] = np.asarray(value)
            return {"__scalar__": key}
        if self.sparse_module is not None and self.sparse_module.issparse(value):
            return self.sparse(value, path)
        if self.random_module is None:
            return self.other(value, path)
        if isinstance(value, np.random.Generator):
            return {"__generator__": self.node(value.bit_generator.state, path)}
        if isinstance(value, np.random.RandomState):
            return {"__random_state__": self.node(value.get_state(legacy=False), path)}
        if self.spatial_module is not None and isinstance(value, self.spatial_module.cKDTree):
            return self.kdtree(value, path)
        return self.other(value, path)

    def items(self, mapping, path):
        return [[self.node(k, f"{path} key"), self.node(v, f"{path}[{k!r}]")]
                for k, v in mapping.items()]

    def factory(self, value, path):
        if value is None:
            return None
        for name, known in FACTORIES.items():
            if value is known:
                return name
        self.refuse(path, value)

    def kdtree(self, value, path):
        return {"__kdtree__": {
            "data": self.node(value.data, f"{path}.data"),
            "leafsize": self.node(value.leafsize, f"{path}.leafsize"),
            "boxsize": self.node(value.boxsize, f"{path}.boxsize"),
        }}

    def other(self, value, path):
        if callable(value):
            node = self.function(value)
            if node is not None:
                return node
            if type(value) in FUNCTION_TYPES:
                name = getattr(value, "__qualname__", value.__name__)
                module = getattr(value, "__module__", None)
                raise TypeError(f"cannot save {path}: {f'{module}.' if module else ''}{name} is not "
                                "a function that a file can name, see docs/13-save-load.md")
        return self.object(value, path)

    def refuse(self, path, value):
        reason = " is a callable that a file cannot name, see docs/13-save-load.md" \
            if callable(value) else ""
        raise TypeError(f"cannot save {path}: {type(value).__name__}{reason}")

    def array(self, value, path):
        if value.dtype.kind in "OV":
            self.refuse(path, value)
        key = self.array_keys.get(id(value))
        if key is None:
            key = f"a{len(self.arrays)}"
            self.arrays[key] = value
            self.array_keys[id(value)] = key
        return {"__array__": key}

    def sparse(self, value, path):
        csr = value.tocsr()
        family = "array" if isinstance(value, self.sparse_module.sparray) else "matrix"
        return {"__sparse__": value.format, "family": family, "shape": list(value.shape),
                "data": self.array(csr.data, path), "indices": self.array(csr.indices, path),
                "indptr": self.array(csr.indptr, path)}

    def function(self, value):
        """The node of a module-level function or class, or None for any other callable."""
        module_name = getattr(value, "__module__", "numpy" if isinstance(value, np.ufunc) else None)
        qualname = getattr(value, "__qualname__", getattr(value, "__name__", None))
        try:
            if _function(module_name, qualname) is value:
                return {"__function__": qualname, "module": module_name}
        except ValueError:
            pass
        return None

    def object(self, value, path):
        from .base import BaseEstimator
        known = self.object_ids.get(id(value))
        if known is not None:
            return {"__ref__": known}
        cls = type(value)
        if isinstance(value, self.module_type):
            raise TypeError(f"cannot save {path}: {cls.__name__} is an nn.Module, "
                            "use Module.save")
        if isinstance(value, BaseEstimator):
            if not cls.__module__.startswith("nupyml.") \
                    or _registry().get(_estimator_name(cls)) is not cls:
                self.refuse(path, value)
        elif not (cls.__module__.startswith("nupyml.") and cls.__qualname__ == cls.__name__):
            self.refuse(path, value)
        self.object_ids[id(value)] = len(self.objects)
        self.objects.append(None)
        self.sources.append(value)
        self.queue.append((len(self.objects) - 1, value, path))
        return {"__ref__": len(self.objects) - 1}

    def fill(self, index, value, path):
        from .base import BaseEstimator
        cls = type(value)
        if isinstance(value, BaseEstimator):
            params = value.get_params(deep=False)
            state = {k: v for k, v in vars(value).items() if k not in params}
            head = {"__estimator__": _estimator_name(cls),
                    "params": self.attributes(params, path)}
        else:
            state = dict(vars(value)) if hasattr(value, "__dict__") else {}
            state.update({n: getattr(value, n) for n in _slot_names(cls) if hasattr(value, n)})
            head = {"__object__": f"{cls.__module__}.{cls.__qualname__}"}
        head["state"] = self.attributes(state, path)
        self.objects[index] = head

    def attributes(self, mapping, path):
        return {k: self.node(v, f"{path}.{k}") for k, v in mapping.items()}

    def run(self, root):
        top = self.node(root, type(root).__name__)
        while self.queue:
            self.fill(*self.queue.pop(0))
        return top


def save(obj, path):
    """Write the fitted estimator ``obj`` to ``path``. ``load`` reads it back.

    ``obj`` can also be the ``NltkVocabulary`` of a converted tagger.
    """
    from .base import BaseEstimator
    from .export.nltk import NltkVocabulary
    from .nn import Module
    if isinstance(obj, Module):
        raise TypeError(f"cannot save {type(obj).__name__}: an nn.Module "
                        "is saved with Module.save")
    if not isinstance(obj, (BaseEstimator, NltkVocabulary)):
        raise TypeError(f"save takes an estimator, not {type(obj).__name__}")
    import tempfile
    writer = _Writer()
    root = writer.run(obj)
    header = {"format": FORMAT, "nupyml": VERSION_STR, "objects": writer.objects, "root": root}
    text = json.dumps(header, allow_nan=False, separators=(",", ":"))
    entries = {"header": np.frombuffer(text.encode("utf-8"), dtype=np.uint8), **writer.arrays}
    path = os.fspath(path)
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                                         prefix=".nupyml-save-")
    umask = os.umask(0)
    os.umask(umask)
    try:
        with os.fdopen(handle, "wb") as file:
            np.savez(file, **entries)
        os.chmod(temporary, 0o666 & ~umask)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


class _Reader:
    def __init__(self, header, archive):
        self.archive = archive
        self.arrays = {}
        self.table = header["objects"]
        self.objects = [None] * len(self.table)

    def build_objects(self):
        registry = _registry()     # imports the package, so no name needs an import
        for i, entry in enumerate(self.table):
            if "__estimator__" in entry:
                name = entry["__estimator__"]
                if name not in registry:
                    raise ValueError(f"the file names the estimator {name}, "
                                     "which is not in nupyml.registry")
                cls = registry[name]
            else:
                cls = _helper_class(entry["__object__"])
            self.objects[i] = cls.__new__(cls)
        for obj, entry in zip(self.objects, self.table):
            for part in ("params", "state"):
                for name, value in entry.get(part, {}).items():
                    # a property setter would run code on a value of the file, and
                    # a method name would replace what a caller of the model runs
                    if (name.startswith("__") and name.endswith("__")) or isinstance(
                            inspect.getattr_static(obj, name, None),
                            (property, types.FunctionType, staticmethod, classmethod)):
                        raise ValueError(f"the file sets the attribute {name}")
                    setattr(obj, name, self.node(value))

    def misfits(self):
        return [message for obj, entry in zip(self.objects, self.table)
                if "__estimator__" in entry
                for message in _parameter_misfits(obj, entry.get("params", {}))]

    def array(self, key):
        if key not in self.arrays:
            if key not in self.archive.files:
                raise ValueError(f"the file has no array {key}")
            self.arrays[key] = self.archive[key]
        return self.arrays[key]

    def state(self, value):
        """The state of a random generator: plain dicts, numbers, strings and arrays."""
        state = self.node(value)
        if type(state) is not dict or type(state.get("bit_generator")) is not str \
                or not _is_plain(state):
            raise ValueError("the file holds a generator state that is not a plain dict")
        return state

    def data(self, value):
        """An array for scipy."""
        array = self.node(value)
        if type(array) is not np.ndarray:
            raise ValueError("the file holds scipy data that is not an array")
        return array

    def node(self, value):
        if isinstance(value, list):
            return [self.node(v) for v in value]
        if not isinstance(value, dict):
            return value
        if "__ref__" in value:
            ref = value["__ref__"]
            if type(ref) is not int or not 0 <= ref < len(self.objects):
                raise ValueError("the file has a reference out of range")
            return self.objects[ref]
        if "__array__" in value:
            return self.array(value["__array__"])
        if "__float__" in value:
            return FLOATS[value["__float__"]]
        if "__bytes__" in value:
            return base64.b64decode(value["__bytes__"], validate=True)
        if "__scalar__" in value:
            scalar = self.array(value["__scalar__"])
            if scalar.ndim:
                raise ValueError("the file holds a scalar entry that is not 0-d")
            return scalar[()]
        if "__tuple__" in value:
            return tuple(self.node(v) for v in value["__tuple__"])
        if "__set__" in value:
            return {self.node(v) for v in value["__set__"]}
        if "__dict__" in value:
            return {k: self.node(v) for k, v in value["__dict__"].items()}
        if "__items__" in value:
            return {self.node(k): self.node(v) for k, v in value["__items__"]}
        if "__counter__" in value:
            return Counter({self.node(k): self.node(v) for k, v in value["__counter__"]})
        if "__defaultdict__" in value:
            factory = value.get("factory", "missing")
            if factory is not None:
                if type(factory) is not str or factory not in FACTORIES:
                    raise ValueError(f"unknown default factory {factory!r}")
                factory = FACTORIES[factory]
            return defaultdict(factory, {self.node(k): self.node(v)
                                         for k, v in value["__defaultdict__"]})
        if "__sparse__" in value:
            import scipy.sparse as sparse
            build = sparse.csr_array if value["family"] == "array" else sparse.csr_matrix
            csr = build((self.data(value["data"]), self.data(value["indices"]),
                         self.data(value["indptr"])), shape=tuple(value["shape"]))
            # scipy writes at these indices in compiled code, with no range check
            csr.check_format(full_check=True)
            return csr.asformat(value["__sparse__"])
        if "__generator__" in value:
            state = self.state(value["__generator__"])
            if state["bit_generator"] not in BIT_GENERATORS:
                raise ValueError(f"unknown bit generator {state['bit_generator']!r}")
            bits = getattr(np.random, state["bit_generator"])()
            bits.state = state
            return np.random.Generator(bits)
        if "__random_state__" in value:
            state = np.random.RandomState()
            state.set_state(self.state(value["__random_state__"]))
            return state
        if "__kdtree__" in value:
            from scipy.spatial import cKDTree
            spec = value["__kdtree__"]
            return cKDTree(self.data(spec["data"]),
                           leafsize=self.node(spec["leafsize"]),
                           boxsize=None if spec["boxsize"] is None
                           else self.data(spec["boxsize"]))
        if "__function__" in value:
            return _function(value.get("module"), value["__function__"])
        raise ValueError(f"the file holds an unknown node: {sorted(value)}")


def load(path):
    """Return the estimator that ``save`` wrote to ``path``.

    A ``UserWarning`` tells that a newer nupyml wrote the file, that its version
    cannot be read, or that the constructor parameters of a saved estimator are
    not those of its class. An older version alone gives no warning.
    """
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["header"].tobytes().decode("utf-8"))
        if header.get("format") != FORMAT:
            raise ValueError(f"unknown file format {header.get('format')!r}, "
                             f"this nupyml reads format {FORMAT}")
        written = header.get("nupyml")
        key = _version_key(written)
        if key is None:
            warnings.warn(f"the file states a nupyml version that cannot be read: {written!r}",
                          UserWarning, stacklevel=2)
        elif key > _version_key(VERSION_STR):
            warnings.warn(f"the file was written by nupyml {written}, which is newer than "
                          f"this nupyml {VERSION_STR}", UserWarning, stacklevel=2)
        reader = _Reader(header, archive)
        reader.build_objects()
        # a forest holds many estimators of one class: each message once for the file
        for message in dict.fromkeys(reader.misfits()):
            warnings.warn(message, UserWarning, stacklevel=2)
        return reader.node(header["root"])
