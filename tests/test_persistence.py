"""``nupyml.save`` and ``nupyml.load``: each node kind, each refusal, fitted values, and the registry."""
import collections
import inspect
import json
import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.spatial import cKDTree

import nupyml
from nupyml import persistence
from nupyml.base import BaseEstimator
from nupyml.datasets import make_blobs, make_regression
from nupyml.decomposition import PCA
from nupyml.ensemble import GradientBoostingRegressor, RandomForestClassifier
from nupyml.ensemble._hist_gb import _HistNode
from nupyml.evolutionary import CartesianGP, GeneExpressionProgramming
from nupyml.feature_selection import f_classif
from nupyml.metrics import accuracy_score
from nupyml.cluster import KMeans
from nupyml.linear_model import LogisticRegression
from nupyml.outlier import OneClassSVM
from nupyml.pipeline import Pipeline
from nupyml.preprocessing import StandardScaler
from nupyml.registry import all_estimators
from nupyml.sequence import (BrillTagger, HashedLinearTagger, HMMTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron)
from nupyml.svm import SVC, SVR
from nupyml.utils.estimator_checks import _make_data

from persistence_cases import round_trip, same

XFAIL = json.loads((Path(__file__).parent / "persistence_xfail.json").read_text())
UNFITTABLE = json.loads((Path(__file__).parent / "conformance_xfail.json").read_text())


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "model.npz")


def roundtrip(obj, path):
    nupyml.save(obj, path)
    return nupyml.load(path)


def holding(path, **attributes):
    """Save a ``StandardScaler`` with the given extra attributes and load it."""
    scaler = StandardScaler()
    for name, value in attributes.items():
        setattr(scaler, name, value)
    return roundtrip(scaler, path)


def write_header(path, header):
    text = json.dumps(header).encode()
    np.savez(path, header=np.frombuffer(text, dtype=np.uint8))


def crafted(objects, root=None, **extra):
    return {"format": 1, "nupyml": nupyml.__version__, "objects": objects,
            "root": root or {"__ref__": 0}, **extra}


# ---- node kinds -----------------------------------------------------------

def test_python_scalars(path):
    values = dict(a_=None, b_=True, c_=3, d_=2.5, e_="text", f_=2 ** 70, g_=-0.0)
    loaded = holding(path, **values)
    for name, value in values.items():
        got = getattr(loaded, name)
        assert type(got) is type(value) and got == value
    assert np.signbit(loaded.g_)


def test_nan_and_inf_keep_the_header_strict_json(path):
    loaded = holding(path, a_=float("nan"), b_=float("inf"), c_=float("-inf"),
                     d_=[float("nan")])
    assert np.isnan(loaded.a_) and loaded.b_ == np.inf and loaded.c_ == -np.inf
    assert np.isnan(loaded.d_[0])

    def refuse(token):
        raise AssertionError(token)

    with np.load(path, allow_pickle=False) as archive:
        json.loads(archive["header"].tobytes().decode(), parse_constant=refuse)


@pytest.mark.parametrize("value", [
    np.float32(1.5), np.float64(-2.25), np.int8(-3), np.uint64(2 ** 63 + 5), np.bool_(True),
    np.str_("abc"), np.float32("nan"), np.int64(7)])
def test_numpy_scalars_keep_their_dtype(path, value):
    got = holding(path, a_=value).a_
    assert type(got) is type(value) and got.dtype == value.dtype
    assert same(np.asarray(got), np.asarray(value))


@pytest.mark.parametrize("array", [
    np.array([1.5, np.nan, -np.inf], dtype=np.float32),
    np.arange(12, dtype=np.int64).reshape(3, 4),
    np.array([True, False, True]),
    np.array(["ab", "cde", ""], dtype="<U5"),
    np.array(3.25),
    np.empty((0, 3)),
    np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    np.array([1 + 2j, 3 - 1j]),
])
def test_arrays_keep_dtype_shape_and_values(path, array):
    got = holding(path, a_=array).a_
    assert type(got) is np.ndarray and same(got, array)


def test_tuple_set_and_both_dict_forms(path):
    loaded = holding(
        path, t_=(1, (2, "x"), [3, (4,)]), s_={3, 1, 2}, d_={"a": 1, "b": [2, 3]},
        k_={1: "one", (2, 3): np.arange(2), "s": None, 2.5: (1,)}, e_={}, n_=())
    assert loaded.t_ == (1, (2, "x"), [3, (4,)]) and type(loaded.t_[1]) is tuple
    assert loaded.s_ == {1, 2, 3} and type(loaded.s_) is set
    assert loaded.d_ == {"a": 1, "b": [2, 3]}
    assert list(loaded.k_) == [1, (2, 3), "s", 2.5]
    assert same(loaded.k_[(2, 3)], np.arange(2)) and loaded.k_[2.5] == (1,)
    assert loaded.e_ == {} and loaded.n_ == ()


def test_bytes_values_and_dict_keys(path):
    loaded = holding(path, b_=b"\x00\xff\x10abc", empty_=b"",
                     d_={b"key": [1, b"value"]})
    assert type(loaded.b_) is bytes and loaded.b_ == b"\x00\xff\x10abc"
    assert type(loaded.empty_) is bytes and loaded.empty_ == b""
    assert list(loaded.d_) == [b"key"]
    assert loaded.d_[b"key"] == [1, b"value"]
    assert type(loaded.d_[b"key"][1]) is bytes


def test_counter_and_defaultdict_keep_their_type_order_and_factory(path):
    counts = collections.Counter({"b": 2, ("a", "c"): 2, "z": 1})
    nested = collections.defaultdict(collections.Counter, {("x",): collections.Counter("yy")})
    values = dict(counts_=counts, nested_=nested,
                  ints_=collections.defaultdict(int, {"k": 3}),
                  sets_=collections.defaultdict(set, {"k": {1, 2}}),
                  plain_=collections.defaultdict(None, {1: 2}))
    loaded = holding(path, **values)
    for name, value in values.items():
        got = getattr(loaded, name)
        assert type(got) is type(value) and got == value
        assert list(got) == list(value)
    for name in ("nested_", "ints_", "sets_", "plain_"):
        assert getattr(loaded, name).default_factory is values[name].default_factory
    assert type(loaded.nested_[("x",)]) is collections.Counter
    assert loaded.counts_.most_common() == [("b", 2), (("a", "c"), 2), ("z", 1)]
    assert loaded.ints_["new"] == 0 and loaded.sets_["new"] == set()


def test_a_default_factory_that_is_a_lambda_is_refused(path):
    with pytest.raises(TypeError, match=r"cannot save StandardScaler\.bad_\.default_factory: function"):
        holding(path, bad_=collections.defaultdict(lambda: 0))


def recorder_for_numpy_test(monkeypatch):
    """Put a recorder in place of ``numpy.test``, and return its list of calls."""
    calls = []

    def recorder(*args, **kwargs):
        calls.append(args)
        return {}

    recorder.__module__, recorder.__qualname__ = "numpy", "test"
    monkeypatch.setattr(np, "test", recorder)
    return calls


NUMPY_TEST = {"__function__": "test", "module": "numpy"}


def scaler_entry(**state):
    return {"__estimator__": "preprocessing.StandardScaler", "params": {}, "state": state}


@pytest.mark.parametrize("kind", ["__generator__", "__random_state__"])
def test_load_calls_no_function_that_a_defaultdict_names(path, monkeypatch, kind):
    calls = recorder_for_numpy_test(monkeypatch)
    node = {"__defaultdict__": [], "factory": NUMPY_TEST}
    write_header(path, crafted([scaler_entry(rng_={kind: node})]))
    with pytest.raises(ValueError):
        nupyml.load(path)
    assert calls == []


def test_load_calls_no_function_through_a_property_of_the_class(path, monkeypatch):
    calls = recorder_for_numpy_test(monkeypatch)
    kernels = "nupyml.gaussian_process"
    write_header(path, crafted([
        {"__object__": f"{kernels}.kernels.ConstantKernel", "state": {"exp": NUMPY_TEST}},
        {"__object__": f"{kernels}.spectral_mixture_kernel.SpectralMixtureKernel",
         "state": {"n_components": 1, "theta": {"__ref__": 0}}},
    ], root={"__ref__": 1}))
    with pytest.raises(ValueError):
        nupyml.load(path)
    assert calls == []


@pytest.mark.parametrize("factory", [
    NUMPY_TEST, {"__ref__": 0}, ["int"], 1, {"__dict__": {}}, {"__set__": []},
    {"__items__": []}, True, "eval"])
def test_load_refuses_a_default_factory_that_is_not_a_listed_name(path, factory):
    node = {"__defaultdict__": [], "factory": factory}
    write_header(path, crafted([scaler_entry(bad_=node)]))
    with pytest.raises(ValueError, match="default factory"):
        nupyml.load(path)


def test_save_refuses_a_function_as_default_factory(path):
    with pytest.raises(TypeError, match=r"cannot save StandardScaler\.bad_\.default_factory"):
        holding(path, bad_=collections.defaultdict(np.zeros))


@pytest.mark.parametrize("state", [
    1, "PCG64", [], {"__ref__": 0}, {"__counter__": []}, {"__defaultdict__": [], "factory": "int"},
    {"__dict__": {}}, {"__dict__": {"bit_generator": {"__ref__": 0}}},
    {"__dict__": {"bit_generator": "PCG64", "state": {"__ref__": 0}}},
    {"__dict__": {"bit_generator": "PCG64",
                  "state": {"__defaultdict__": [], "factory": "int"}}}])
@pytest.mark.parametrize("kind", ["__generator__", "__random_state__"])
def test_load_refuses_a_generator_state_that_is_not_plain(path, kind, state):
    write_header(path, crafted([scaler_entry(rng_={kind: state})]))
    with pytest.raises(ValueError, match="generator state"):
        nupyml.load(path)


@pytest.mark.parametrize("node", [
    {"__sparse__": "csr", "family": "array", "shape": [1, 1],
     "data": {"__ref__": 0}, "indices": [0], "indptr": [0, 1]},
    {"__kdtree__": {"data": {"__ref__": 0}, "leafsize": 16, "boxsize": None}}])
def test_load_gives_scipy_only_arrays(path, node):
    write_header(path, crafted([scaler_entry(bad_=node)]))
    with pytest.raises(ValueError, match="is not an array"):
        nupyml.load(path)


def test_cdtree_round_trip(path):
    X = np.random.RandomState(0).rand(20, 3)
    boxsize = np.array([1.0, 1.0, 1.0])
    tree = cKDTree(X, leafsize=7, boxsize=boxsize)
    loaded = holding(path, tree_=tree).tree_
    query = np.random.RandomState(1).rand(5, 3)
    expected = cKDTree(X, leafsize=7, boxsize=boxsize)
    assert same(loaded.query(query, k=3)[0], expected.query(query, k=3)[0])
    assert same(loaded.query(query, k=3)[1], expected.query(query, k=3)[1])
    for got_ball, want_ball in zip(loaded.query_ball_point(query, 0.5),
                                    expected.query_ball_point(query, 0.5)):
        assert same(got_ball, want_ball)
    assert loaded.leafsize == 7
    assert same(loaded.boxsize, boxsize)


def test_svc_derives_the_kernel_from_stored_params(path):
    X, y = make_blobs(n_samples=60, n_features=4, centers=2, random_state=0)
    model = SVC(kernel="rbf", gamma=0.5).fit(X, y)
    loaded = roundtrip(model, path)
    assert "_kfn" not in vars(loaded)
    sv, coef, b = model._models[(0, 1)]
    sqdist = ((X[:, None, :] - sv[None, :, :]) ** 2).sum(-1)
    expected = np.exp(-0.5 * sqdist) @ coef + b
    assert same(loaded.decision_function(X), expected, rel=1e-12)
    assert same(loaded.predict(X), model.predict(X))


def test_svr_derives_the_kernel_from_stored_params(path):
    X, y = make_regression(n_samples=60, n_features=3, noise=1.0, random_state=1)
    model = SVR(C=10.0, kernel="rbf", gamma=0.5).fit(X, y)
    loaded = roundtrip(model, path)
    assert "_kfn" not in vars(loaded)
    sqdist = ((X[:, None, :] - model._sv_X[None, :, :]) ** 2).sum(-1)
    expected = np.exp(-0.5 * sqdist) @ model._sv_coef + model.intercept_
    assert same(loaded.predict(X), expected, rel=1e-12)


def test_one_class_svm_derives_the_kernel_from_stored_params(path):
    X = np.random.RandomState(0).rand(40, 3)
    model = OneClassSVM(nu=0.1, gamma=0.5).fit(X)
    loaded = roundtrip(model, path)
    assert "_kfn" not in vars(loaded)
    sqdist = ((X[:, None, :] - model._sv_X[None, :, :]) ** 2).sum(-1)
    expected = np.exp(-0.5 * sqdist) @ model._sv_alpha
    assert same(loaded.score_samples(X), expected, rel=1e-12)


def test_cartesian_gp_function_table_round_trip(path):
    X = np.random.RandomState(0).rand(30, 2)
    y = X[:, 0] + X[:, 1]
    model = CartesianGP(n_inputs=2, n_nodes=5, generations=2, random_state=0).fit(X, y)
    loaded = roundtrip(model, path)
    a = np.array([1.0, -6.0, 3.0])
    b = np.array([2.0, 0.0, -0.5])
    assert same(loaded.funcs[3](a, b), a / (np.abs(b) + 1e-6))
    assert all(getattr(f, "__name__", "") != "<lambda>" for f in loaded.funcs)
    assert same(loaded.predict(X), model.predict(X))


def test_gene_expression_programming_function_table_round_trip(path):
    X = np.linspace(-2, 2, 30).reshape(-1, 1)
    y = X.ravel() ** 2 + X.ravel()
    model = GeneExpressionProgramming(n_inputs=1, head_len=8, pop_size=50,
                                      generations=5, random_state=0).fit(X, y)
    loaded = roundtrip(model, path)
    a = np.array([1.0, -6.0, 3.0])
    b = np.array([2.0, 0.0, -0.5])
    assert loaded.funcs["/"][1] == 2
    assert same(loaded.funcs["/"][0](a, b), a / (np.abs(b) + 1e-6))
    assert same(loaded.predict(X), model.predict(X))


@pytest.mark.parametrize("matrix", [
    sparse.csr_matrix(np.array([[0, 1.5, 0], [2, 0, 0]], dtype=np.float32)),
    sparse.csc_matrix(np.array([[0, 1, 0], [2, 0, 5]])),
    sparse.coo_matrix(np.array([[0, 1.5], [2, 0], [0, 0]])),
    sparse.csr_array(np.array([[1, 0], [0, 2]], dtype=np.int16)),
    sparse.lil_matrix(np.eye(3)),
    sparse.bsr_matrix(np.kron(np.eye(2), np.ones((2, 2)))),
    sparse.csr_matrix((3, 4)),
])
def test_sparse_matrices_keep_format_dtype_and_values(path, matrix):
    got = holding(path, a_=matrix).a_
    assert type(got) is type(matrix) and got.format == matrix.format
    assert got.dtype == matrix.dtype and got.shape == matrix.shape
    assert same(got.toarray(), matrix.toarray())


@pytest.mark.parametrize("make", [
    lambda: np.random.default_rng(5),
    lambda: np.random.Generator(np.random.MT19937(7)),
    lambda: np.random.Generator(np.random.Philox(3)),
])
def test_generator_draws_the_same_next_numbers(path, make):
    rng = make()
    rng.normal(size=3)
    got = holding(path, rng_=rng).rng_
    assert type(got.bit_generator) is type(rng.bit_generator)
    assert same(got.normal(size=5), rng.normal(size=5))
    assert same(got.integers(0, 100, size=5), rng.integers(0, 100, size=5))


def test_random_state_draws_the_same_next_numbers(path):
    rng = np.random.RandomState(4)
    rng.normal(size=3)
    got = holding(path, rng_=rng).rng_
    assert same(got.normal(size=5), rng.normal(size=5))
    assert same(got.randint(0, 100, size=5), rng.randint(0, 100, size=5))


def test_functions_of_trusted_packages(path):
    from nupyml.metrics import accuracy_score
    loaded = holding(path, a_=np.tanh, b_=accuracy_score, c_=np.linalg.norm, d_=np.float64,
                     e_=StandardScaler)
    assert loaded.a_ is np.tanh and loaded.b_ is accuracy_score
    assert loaded.c_ is np.linalg.norm and loaded.d_ is np.float64
    assert loaded.e_ is StandardScaler


def test_pipeline_of_nested_estimators(path):
    X, y = make_blobs(n_samples=60, n_features=4, centers=3, random_state=0)
    model = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    loaded = roundtrip(model, path)
    assert [n for n, _ in loaded.steps] == ["scale", "clf"]
    assert type(loaded.steps[1][1]) is LogisticRegression
    assert same(loaded.predict_proba(X), model.predict_proba(X))
    assert repr(loaded) == repr(model)


def test_one_array_is_written_once_and_restored_as_one_object(path):
    shared = np.arange(5.0)
    scaler = StandardScaler()
    scaler.a_, scaler.b_, scaler.c_ = shared, shared, [shared]
    loaded = roundtrip(scaler, path)
    assert loaded.a_ is loaded.b_ is loaded.c_[0]
    with np.load(path) as archive:
        assert sorted(archive.files) == ["a0", "header"]


def test_one_estimator_is_restored_as_one_object_and_a_cycle_ends(path):
    inner = LogisticRegression(C=3.0)
    outer = StandardScaler()
    outer.x_, outer.y_, outer.me_ = inner, [inner], outer
    inner.back_ = outer
    loaded = roundtrip(outer, path)
    assert loaded.x_ is loaded.y_[0] and loaded.x_.C == 3.0
    assert loaded.me_ is loaded and loaded.x_.back_ is loaded


def chain(length):
    head = _HistNode(0.0)
    node = head
    for i in range(1, length):
        node.left = _HistNode(float(i))
        node = node.left
    return head


@pytest.mark.parametrize("length", [200, 5000])
def test_a_deep_chain_of_objects_needs_no_recursion(path, length):
    got = holding(path, tree_=chain(length)).tree_
    count = 0
    while got is not None:
        assert type(got) is _HistNode and got.value == float(count)
        got, count = got.left, count + 1
    assert count == length


def test_a_saved_file_holds_no_pickle(path):
    X, y = make_blobs(n_samples=60, n_features=4, centers=3, random_state=0)
    nupyml.save(RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y), path)
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            assert archive[key].dtype.kind != "O"
    assert Path(path).read_bytes()[:2] == b"PK"


def test_the_path_gets_no_suffix_and_a_failed_save_leaves_nothing(tmp_path):
    target = tmp_path / "model.bin"
    nupyml.save(StandardScaler(), target)
    assert sorted(os.listdir(tmp_path)) == ["model.bin"]
    scaler = StandardScaler()
    scaler.bad_ = lambda x: x
    with pytest.raises(TypeError):
        nupyml.save(scaler, tmp_path / "other.npz")
    assert sorted(os.listdir(tmp_path)) == ["model.bin"]
    before = target.read_bytes()
    with pytest.raises(TypeError):
        nupyml.save(scaler, target)
    assert target.read_bytes() == before


# ---- refusals of save -----------------------------------------------------

def test_save_names_the_attribute_path(path):
    scaler = StandardScaler()
    scaler.bad_ = lambda x: x
    with pytest.raises(TypeError, match=r"cannot save StandardScaler\.bad_: \S+<lambda> is not a function"):
        nupyml.save(scaler, path)
    scaler.bad_ = np.array([object()], dtype=object)
    with pytest.raises(TypeError, match=r"cannot save StandardScaler\.bad_: ndarray"):
        nupyml.save(scaler, path)
    scaler.bad_ = collections.OrderedDict(a=1)
    with pytest.raises(TypeError, match=r"cannot save StandardScaler\.bad_: OrderedDict"):
        nupyml.save(scaler, path)
    scaler.bad_ = {"k": [1, (2, object())]}
    with pytest.raises(TypeError, match=r"StandardScaler\.bad_\['k'\]\[1\]\[1\]: object"):
        nupyml.save(scaler, path)
    scaler.bad_ = [].append
    with pytest.raises(TypeError, match=r"StandardScaler\.bad_"):
        nupyml.save(scaler, path)


def test_save_names_a_path_through_a_pipeline_and_an_object(path):
    pipe = Pipeline([("a", StandardScaler()), ("b", StandardScaler())])
    pipe.steps[1][1].tree_ = chain(3)
    pipe.steps[1][1].tree_.left.left.left = lambda: 0
    with pytest.raises(TypeError, match=r"Pipeline\.steps\[1\]\[1\]\.tree_\.left\.left\.left: \S+<lambda> is not a function"):
        nupyml.save(pipe, path)


def test_a_function_of_another_package_is_refused(path):
    scaler = StandardScaler()
    scaler.bad_ = os.getcwd
    with pytest.raises(TypeError, match=r"StandardScaler\.bad_"):
        nupyml.save(scaler, path)
    scaler.bad_ = json.dumps
    with pytest.raises(TypeError, match=r"StandardScaler\.bad_"):
        nupyml.save(scaler, path)


def test_a_module_is_refused_with_the_name_of_module_save(path):
    from nupyml.nn import Linear
    with pytest.raises(TypeError, match=r"Module\.save"):
        nupyml.save(Linear(2, 3), path)
    scaler = StandardScaler()
    scaler.layer_ = Linear(2, 3)
    with pytest.raises(TypeError, match=r"StandardScaler\.layer_.*Module\.save"):
        nupyml.save(scaler, path)


def test_a_non_estimator_and_a_subclass_are_refused(path):
    with pytest.raises(TypeError, match="takes an estimator"):
        nupyml.save({"a": 1}, path)

    class Mine(StandardScaler):
        pass

    with pytest.raises(TypeError, match=r"cannot save Mine: Mine"):
        nupyml.save(Mine(), path)


# ---- refusals of load -----------------------------------------------------

@pytest.mark.parametrize("module, name", [
    ("os", "system"), ("builtins", "eval"), ("subprocess", "Popen"), ("nupyml.persistence", "os.system"),
    ("nupyml.persistence", "os"), ("nupyml.persistence", "json"), ("numpy", "os"),
    ("nupyml.tree", "np.load"),
])
def test_load_refuses_a_function_outside_the_trusted_set(path, module, name):
    state = {"f_": {"__function__": name, "module": module}}
    write_header(path, crafted([{"__estimator__": "preprocessing.StandardScaler",
                                 "params": {}, "state": state}]))
    with pytest.raises(ValueError, match="the file names"):
        nupyml.load(path)


@pytest.mark.parametrize("module, name", [
    ("numpy.f2py.__main__", "main"), ("numpy.f2py.f2py2e", "main"), ("numpy.os", "system"),
    ("numpy", "os.system"), ("nupyml.persistence", "sys.exit"), ("nupyml.persistence.sys", "exit"),
    ("numpy", "linalg.norm"), ("numpy.testing", "assert_equal"), ("numpy.ma", "masked_all"),
    ("numpy", "ndarray"), ("numpy", "load"), ("numpy", "savetxt"), ("numpy", "fromfile"),
    ("numpy", "apply_along_axis"), ("nupyml.datasets", "_load_bundled"),
    ("nupyml.metrics", "_prf_counts"), ("nupyml.persistence", "save"),
    ("nupyml.persistence", "load"), ("nupyml.export.linear_table", "write_linear_table"),
    ("nupyml.datasets", "load_iris"), ("nupyml.autograd.functional", "max_pool2d"),
    ("nupyml.__main__", "main"), ("nupyml._private", "helper"),
    ("nupyml.tree", "_Node.__init__"), (["numpy"], "add"), ("numpy", 1)])
@pytest.mark.parametrize("node", ["__function__", "__object__"])
def test_load_refuses_a_reference_and_imports_nothing(path, monkeypatch, module, name, node):
    holding(path, a_=1)                 # the package imports its own modules here
    monkeypatch.setattr(sys, "argv", ["f2py"])
    if node == "__object__":
        if not isinstance(module, str) or not isinstance(name, str):
            pytest.skip("an object names one string")
        entry = {"__object__": f"{module}.{name}", "state": {}}
        write_header(path, crafted([entry]))
    else:
        reference = {"__function__": name, "module": module}
        write_header(path, crafted([scaler_entry(f_=reference)]))
    before = set(sys.modules)
    with pytest.raises(ValueError, match="the file"):
        nupyml.load(path)
    assert {m for m in set(sys.modules) - before if not m.startswith("nupyml")} == set()


@pytest.mark.parametrize("value", [
    np.dot, np.mean, np.add, np.tanh, np.linalg.norm, np.fft.fft, math.sqrt, np.float32,
    accuracy_score, f_classif, StandardScaler], ids=lambda v: v.__name__)
def test_load_gives_back_a_reference_that_it_accepts(path, value):
    assert holding(path, f_=value).f_ is value


def test_load_refuses_a_defaultdict_with_no_factory_key(path):
    write_header(path, crafted([scaler_entry(bad_={"__defaultdict__": []})]))
    with pytest.raises(ValueError, match="default factory"):
        nupyml.load(path)


@pytest.mark.parametrize("name", ["transform", "fit", "get_params"])
def test_load_refuses_a_method_name_as_an_attribute(path, name):
    write_header(path, crafted([scaler_entry(**{name: {"__function__": "add",
                                                      "module": "numpy"}})]))
    with pytest.raises(ValueError, match="sets the attribute"):
        nupyml.load(path)


def test_load_refuses_a_class_of_another_package_as_object(path):
    write_header(path, crafted([{"__object__": "collections.OrderedDict", "state": {}}]))
    with pytest.raises(ValueError, match="outside nupyml, numpy, numpy.fft, numpy.linalg, math"):
        nupyml.load(path)
    write_header(path, crafted([{"__object__": "numpy.ndarray", "state": {}}]))
    with pytest.raises(ValueError, match="not a class of nupyml"):
        nupyml.load(path)


def test_load_refuses_a_class_outside_the_registry(path):
    for name in ("os.system", "preprocessing.Nothing", "base.BaseEstimator"):
        write_header(path, crafted([{"__estimator__": name, "params": {}, "state": {}}]))
        with pytest.raises(ValueError, match="not in nupyml.registry"):
            nupyml.load(path)


def test_load_refuses_an_unknown_format_and_unknown_nodes(path):
    write_header(path, {"format": 2, "nupyml": nupyml.__version__, "objects": [], "root": None})
    with pytest.raises(ValueError, match="unknown file format 2"):
        nupyml.load(path)
    write_header(path, crafted([], root={"__eval__": "1+1"}))
    with pytest.raises(ValueError, match="unknown node"):
        nupyml.load(path)


def test_load_refuses_a_dunder_attribute_and_a_missing_array(path):
    entry = {"__estimator__": "preprocessing.StandardScaler", "params": {},
             "state": {"__class__": {"__function__": "StandardScaler", "module": "nupyml.preprocessing"}}}
    write_header(path, crafted([entry]))
    with pytest.raises(ValueError, match="sets the attribute __class__"):
        nupyml.load(path)
    entry["state"] = {"a_": {"__array__": "a9"}}
    write_header(path, crafted([entry]))
    with pytest.raises(ValueError, match="no array a9"):
        nupyml.load(path)


def test_load_refuses_a_pickled_array(path):
    entry = {"__estimator__": "preprocessing.StandardScaler", "params": {},
             "state": {"a_": {"__array__": "a0"}}}
    text = json.dumps(crafted([entry])).encode()
    np.savez(path, header=np.frombuffer(text, dtype=np.uint8),
             a0=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError, match="pickle"):
        nupyml.load(path)


def saved_header(path, obj):
    nupyml.save(obj, path)
    with np.load(path) as archive:
        return json.loads(archive["header"].tobytes().decode()), dict(archive)


def rewrite(path, header, entries):
    entries["header"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
    np.savez(path, **entries)


def warnings_of_load(path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nupyml.load(path)
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("installed, written", [
    ("4.9.0a2", "3.9.0"), ("4.9.0a2", "4.8.5"), ("4.9.0a2", "4.9.0a1"),
    ("4.9.0a2", "4.9.0a2"), ("4.9.0", "4.9.0a3"), ("4.10.0", "4.9.0"),
    ("4.9.0a10", "4.9.0a9"), ("4.9.0rc1", "4.9.0b2")])
def test_a_file_of_this_or_an_older_version_loads_silently(path, monkeypatch, installed, written):
    header, entries = saved_header(path, StandardScaler())
    header["nupyml"] = written
    rewrite(path, header, entries)
    monkeypatch.setattr("nupyml.persistence.VERSION_STR", installed)
    assert warnings_of_load(path) == []


@pytest.mark.parametrize("installed, written", [
    ("4.9.0a2", "5.0.0a1"), ("4.9.0a2", "4.10.0a1"), ("4.9.0a2", "4.9.1a1"),
    ("4.9.0a2", "4.9.0a3"), ("4.9.0a2", "4.9.0a10"), ("4.9.0a2", "4.9.0"),
    ("4.9.0b1", "4.9.0rc1")])
def test_a_file_of_a_newer_version_warns(path, monkeypatch, installed, written):
    header, entries = saved_header(path, StandardScaler())
    header["nupyml"] = written
    rewrite(path, header, entries)
    monkeypatch.setattr("nupyml.persistence.VERSION_STR", installed)
    assert warnings_of_load(path) == [
        f"the file was written by nupyml {written}, which is newer than this nupyml {installed}"]


@pytest.mark.parametrize("written", ["banana", "4.9", "", "4.9.0x1", 4, None])
def test_a_version_that_cannot_be_read_warns_and_loads(path, written):
    header, entries = saved_header(path, StandardScaler())
    header["nupyml"] = written
    rewrite(path, header, entries)
    assert warnings_of_load(path) == [
        f"the file states a nupyml version that cannot be read: {written!r}"]


def test_a_file_with_no_version_warns_and_loads(path):
    header, entries = saved_header(path, StandardScaler())
    del header["nupyml"]
    rewrite(path, header, entries)
    assert warnings_of_load(path) == [
        "the file states a nupyml version that cannot be read: None"]


def test_a_parameter_that_the_file_lacks_warns(path):
    header, entries = saved_header(path, Pipeline([("scale", StandardScaler())]))
    del header["objects"][1]["params"]["with_mean"]
    rewrite(path, header, entries)
    assert warnings_of_load(path) == [
        "the file lacks the parameter 'with_mean' of preprocessing.StandardScaler, "
        "so get_params and clone of the loaded model fail"]


def test_a_parameter_warning_shows_once_for_a_file_and_names_the_line_of_the_caller(path):
    X, y = blobs()
    header, entries = saved_header(path, RandomForestClassifier(n_estimators=5, random_state=0)
                                   .fit(X, y))
    trees = [o for o in header["objects"]
             if o.get("__estimator__") == "tree.DecisionTreeClassifier"]
    assert len(trees) == 5
    for tree in trees:
        del tree["params"]["max_depth"]
    rewrite(path, header, entries)
    with pytest.warns(UserWarning) as caught:
        nupyml.load(path)
    assert [str(w.message) for w in caught] == [
        "the file lacks the parameter 'max_depth' of tree.DecisionTreeClassifier, "
        "so get_params and clone of the loaded model fail"]
    assert caught[0].filename == __file__


def test_a_class_default_covers_a_parameter_that_the_file_lacks(path, monkeypatch):
    header, entries = saved_header(path, StandardScaler())
    del header["objects"][0]["params"]["with_mean"]
    rewrite(path, header, entries)
    monkeypatch.setattr(StandardScaler, "with_mean", True, raising=False)
    assert warnings_of_load(path) == []
    assert nupyml.load(path).get_params()["with_mean"] is True


def test_a_parameter_that_the_class_does_not_take_warns(path):
    header, entries = saved_header(path, StandardScaler())
    header["objects"][0]["params"]["with_median"] = True
    rewrite(path, header, entries)
    assert warnings_of_load(path) == [
        "the file has the parameter 'with_median' of preprocessing.StandardScaler, "
        "which this class does not take"]


# ---- fitted values --------------------------------------------------------

def blobs():
    return make_blobs(n_samples=90, n_features=4, centers=3, random_state=0)


def regression():
    X, y = make_regression(n_samples=80, n_features=4, noise=1.0, random_state=0)
    return X, y / np.abs(y).max()


def ids(n_sentences, n_features, n_labels, seed, holes=True):
    rng = np.random.RandomState(seed)
    X, y = [], []
    for _ in range(n_sentences):
        rows = rng.randint(0, n_features, size=(rng.randint(2, 7), 3))
        if holes:
            rows[rng.uniform(size=rows.shape) < 0.2] = -1
        X.append(rows.astype(np.int64))
        y.append(rng.randint(0, n_labels, size=len(rows)))
    return X, y


MODELS = {
    "LogisticRegression": (lambda: LogisticRegression(), blobs),
    "RandomForestClassifier": (lambda: RandomForestClassifier(n_estimators=5, random_state=0), blobs),
    "GradientBoostingRegressor": (lambda: GradientBoostingRegressor(n_estimators=8, random_state=0),
                                  regression),
    "KMeans": (lambda: KMeans(n_clusters=3, random_state=0), blobs),
    "Pipeline": (lambda: Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=3)),
                                   ("clf", LogisticRegression())]), blobs),
}
TAGGERS = {
    "LinearChainCRF": lambda: LinearChainCRF(max_iter=5),
    "StructuredPerceptron": lambda: StructuredPerceptron(max_iter=3, random_state=0),
    "MEMM": lambda: MEMM(max_iter=5),
    "HashedLinearTagger": lambda: HashedLinearTagger(max_iter=5),
    "HashedLinearTagger_perceptron": lambda: HashedLinearTagger(loss="perceptron", max_iter=2,
                                                               random_state=0),
    "HMMTagger": lambda: HMMTagger(),
    "BrillTagger": lambda: BrillTagger(min_gain=1),
    "BrillTagger_on_a_base": lambda: BrillTagger(base=HMMTagger(), min_gain=1),
}
METHODS = ("predict", "predict_proba", "predict_scores", "transform", "decision_function",
           "score_samples", "emissions")


def check_same_results(a, b, X):
    seen = 0
    for method in METHODS:
        try:
            expected = getattr(a, method)(X)
        except (AttributeError, TypeError):
            continue
        assert same(expected, getattr(b, method)(X)), method
        seen += 1
    assert seen >= 1


def fit(model, X, y):
    return model.fit(X, y) if y is not None else model.fit(X)


@pytest.mark.parametrize("name", MODELS)
def test_fitted_estimator_gives_equal_results(path, name):
    make, data = MODELS[name]
    X, y = data()
    model = fit(make(), X, y)
    loaded = roundtrip(model, path)
    check_same_results(model, loaded, X)
    assert repr(loaded) == repr(model)
    if name != "Pipeline":
        assert same(dict(loaded.get_params()), dict(model.get_params()))
    fit(model, X, y)
    fit(loaded, X, y)
    check_same_results(model, loaded, X)


@pytest.mark.parametrize("name", TAGGERS)
def test_fitted_tagger_gives_equal_results(path, name):
    X, y = ids(30, 8, 3, seed=1, holes=name not in ("HMMTagger", "BrillTagger_on_a_base"))
    model = TAGGERS[name]().fit(X, y)
    loaded = roundtrip(model, path)
    check_same_results(model, loaded, X)
    # a base estimator compares by identity; its parameters are in base__*
    plain = [{k: v for k, v in m.get_params().items() if not isinstance(v, BaseEstimator)}
             for m in (loaded, model)]
    assert same(*plain)
    X2, y2 = ids(20, 8, 3, seed=2, holes=name not in ("HMMTagger", "BrillTagger_on_a_base"))
    model.fit(X2, y2)
    loaded.fit(X2, y2)
    check_same_results(model, loaded, X)
    check_same_results(model, loaded, X2)


def test_a_loaded_forest_has_the_trees_of_the_original(path):
    X, y = blobs()
    model = RandomForestClassifier(n_estimators=4, random_state=0, max_depth=6).fit(X, y)
    loaded = roundtrip(model, path)
    assert same(loaded.feature_importances_, model.feature_importances_)
    assert same(loaded.predict(X[::-1]), model.predict(X[::-1]))


# ---- the registry ---------------------------------------------------------

def _cases():
    cases = []
    for name, cls in all_estimators():
        if name in UNFITTABLE:
            continue
        marks = []
        entry = XFAIL.get(name)
        if entry is None:
            pass
        elif entry["step"] == "timeout":
            marks.append(pytest.mark.skip(reason=f"timeout: {entry['error']}"))
        else:
            reason = f"{entry['step']}: {entry['error']}"
            if "issue" in entry:
                reason += f" (TigreGotico/nupyml#{entry['issue']})"
            marks.append(pytest.mark.xfail(strict=True, reason=reason))
        cases.append(pytest.param(name, cls, id=name, marks=marks))
    return cases


def test_persistence_xfail_names_are_fittable_estimators():
    names = {n for n, _ in all_estimators()}
    assert set(XFAIL) <= names - set(UNFITTABLE)
    assert all("issue" in entry for entry in XFAIL.values())


# a warning of load starts with "the file": a fresh file of each class gives none
@pytest.mark.filterwarnings("error:the file:UserWarning")
@pytest.mark.parametrize("name,cls", _cases())
def test_registry_estimator_round_trip(name, cls):
    assert round_trip(name, cls) is None


# ---- review fixes ---------------------------------------------------------

@pytest.mark.parametrize("umask, mode", [(0o022, 0o644), (0o077, 0o600)])
def test_the_saved_file_has_the_mode_of_a_plain_open(path, umask, mode):
    old = os.umask(umask)
    try:
        nupyml.save(StandardScaler(), path)
    finally:
        os.umask(old)
    assert os.stat(path).st_mode & 0o777 == mode


def test_load_refuses_a_nupyml_name_of_another_package(path):
    state = {"f_": {"__function__": "cdist", "module": "nupyml.cluster.dp_means"}}
    write_header(path, crafted([{"__estimator__": "preprocessing.StandardScaler",
                                 "params": {}, "state": state}]))
    with pytest.raises(ValueError, match="not a function or class that a file can name"):
        nupyml.load(path)


def _payload_nan():
    return np.array([0x7FF8000000000123], dtype=np.uint64).view(np.float64)[0]


@pytest.mark.parametrize("value", [
    np.complex64(1 + 2j), np.complex128(3 - 4j), np.datetime64("2024-03-01T12:00"),
    np.timedelta64(5, "ms"), np.float32(-0.0), _payload_nan()],
    ids=["complex64", "complex128", "datetime64", "timedelta64", "float32-zero", "nan-payload"])
def test_numpy_scalars_keep_dtype_and_bits(path, value):
    got = holding(path, a_=value).a_
    assert type(got) is type(value) and got.dtype == value.dtype
    assert np.asarray(got).tobytes() == np.asarray(value).tobytes()
    if value.dtype == np.float64:
        assert np.asarray(got).view(np.uint64) == 0x7FF8000000000123


@pytest.mark.parametrize("ref", [-1, 1, True, "0"])
def test_load_refuses_a_reference_out_of_range(path, ref):
    write_header(path, crafted([{"__estimator__": "preprocessing.StandardScaler",
                                 "params": {}, "state": {"r_": {"__ref__": ref}}}]))
    with pytest.raises(ValueError, match="reference out of range"):
        nupyml.load(path)


@pytest.mark.parametrize("name", ["nupyml.nn.Linear", "nupyml.preprocessing.StandardScaler"])
def test_load_refuses_a_module_or_estimator_as_object(path, name):
    write_header(path, crafted([{"__object__": name, "state": {}}]))
    with pytest.raises(ValueError, match="not a class of nupyml"):
        nupyml.load(path)


def saving_program(victim, module, name):
    """A file whose ``predict`` calls ``module.name(DummyRegressor(), victim)``."""
    def function(module, name):
        return {"__function__": name, "module": module}

    def primitive(value, arity):
        return {"__tuple__": [value, arity]}

    funcs = {"save": primitive(function(module, name), 2),
             "est": primitive(function("nupyml.dummy", "DummyRegressor"), 0),
             "take": primitive(function("numpy", "take"), 2),
             "name": primitive({"__ref__": 1}, 2),
             "i": primitive(function("numpy", "argmax"), 1)}
    gene = ["save", "est", "take", "name", "i", "x0", "x0", "x0"]
    return crafted([
        {"__estimator__": "evolutionary.GeneExpressionProgramming", "params": {"n_inputs": 1},
         "state": {"funcs": {"__dict__": funcs}, "best_gene_": gene}},
        {"__object__": "nupyml.gaussian_process.kernels.ConstantKernel",
         "state": {"constant_value": victim}}])


@pytest.mark.parametrize("module, name", [
    ("nupyml.persistence", "save"), ("nupyml.export.linear_table", "write_linear_table")])
def test_a_loaded_model_cannot_write_a_file(path, tmp_path, module, name):
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    write_header(path, saving_program(str(victim), module, name))
    with pytest.raises(ValueError, match=f"the file names {module}.{name}"):
        nupyml.load(path).predict(np.ones((3, 1)))
    assert victim.read_text() == "precious"


def accepted_functions():
    """Each ``(module, name, function)`` that ``load`` accepts from a file."""
    all_estimators()                                    # loads the modules of the package
    found = []
    modules = [m for m in list(sys.modules)
               if m.split(".")[0] == "nupyml" or m in persistence.REFERENCE_MODULES]
    for module in sorted(modules):
        for name in sorted(vars(sys.modules[module])):
            try:
                value = persistence._function(module, name)
            except ValueError:
                continue
            if not isinstance(value, type):
                found.append((module, name, value))
    return found


def nupyml_names():
    return [f"{m}.{n}" for m, n, _ in accepted_functions() if m.startswith("nupyml")]


def test_the_nupyml_functions_that_load_accepts_are_the_listed_ones():
    listed = json.loads((Path(__file__).parent / "loadable_functions.json").read_text())
    assert nupyml_names() == listed, (
        "a file can name these functions: check that a new one reads and writes no file, then "
        "run PYTHONPATH=. python tests/test_persistence.py")


def test_no_function_that_load_accepts_reads_or_writes_a_file():
    file_call = re.compile(r"\bopen\(|\.tofile\(|\.write\(|\bsave\w*\(|\bload\w*\(|"
                           r"write_(text|bytes)|read_(text|bytes)|fromfile|\bmemmap\(|mkstemp|"
                           r"os\.(remove|unlink|rename|replace)|as_strided")
    accepted = accepted_functions()
    assert len(accepted) > 300
    bad = []
    for module, name, value in accepted:
        try:
            source = inspect.getsource(inspect.unwrap(value))
        except (TypeError, OSError):                    # compiled code
            continue
        if file_call.search(source):
            bad.append(f"{module}.{name}")
    assert bad == []


CRASH = """
import json, sys
import numpy as np, nupyml
a = lambda key: {"__array__": key}
node = {"__sparse__": sys.argv[2], "family": "array", "shape": [1, 1], "data": a("a0"),
        "indices": a("a1"), "indptr": a("a2")}
head = {"format": 1, "nupyml": nupyml.__version__, "root": {"__ref__": 0}, "objects": [
    {"__estimator__": "preprocessing.StandardScaler", "params": {}, "state": {"v_": node}}]}
np.savez(sys.argv[1], header=np.frombuffer(json.dumps(head).encode(), np.uint8),
         a0=np.ones(1), a1=np.array([int(sys.argv[3])]), a2=np.array(json.loads(sys.argv[4])))
try:
    v = nupyml.load(sys.argv[1]).v_
    v @ np.ones(1)
    v.toarray()
except ValueError:
    print("ValueError")
"""


@pytest.mark.parametrize("kind, index, indptr", [
    ("csr", 10**9, "[0, 1]"), ("csc", 10**9, "[0, 1]"), ("csc", -10**9, "[0, 1]"),
    ("lil", 10**9, "[0, 1]"), ("bsr", 10**9, "[0, 1]"), ("dia", -10**9, "[0, 1]"),
    ("csc", 0, "[0, 1000000000]"), ("csc", 0, "[1000000000, 1]")])
def test_a_sparse_matrix_with_a_bad_index_is_refused(path, kind, index, indptr):
    run = subprocess.run([sys.executable, "-c", CRASH, path, kind, str(index), indptr],
                         capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert (run.returncode, run.stdout.strip()) == (0, "ValueError"), run.stderr[-800:]


def test_load_says_what_to_read_for_a_refused_function(path):
    node = {"__function__": "gradient", "module": "numpy"}
    write_header(path, crafted([scaler_entry(f_=node)]))
    with pytest.raises(ValueError, match=r"numpy\.gradient, which is not a function or class that "
                                         r"a file can name, see docs/13-save-load\.md"):
        nupyml.load(path)


def test_save_names_a_refused_function(path):
    with pytest.raises(TypeError, match=r"cannot save StandardScaler\.f_: numpy\.gradient is not a "
                                        r"function that a file can name, see docs/13-save-load\.md"):
        holding(path, f_=np.gradient)


def test_save_gives_no_module_to_a_ufunc_that_has_none(path):
    def double(x):
        return 2 * x

    ufunc = np.frompyfunc(double, 1, 1)
    assert not hasattr(ufunc, "__module__")
    with pytest.raises(TypeError, match=r"StandardScaler\.f_: double \(vectorized\) is not a "
                                        r"function that a file can name"):
        holding(path, f_=ufunc)


if __name__ == "__main__":                              # writes the list of the test above
    path = Path(__file__).parent / "loadable_functions.json"
    path.write_text(json.dumps(nupyml_names(), indent=1) + "\n")
