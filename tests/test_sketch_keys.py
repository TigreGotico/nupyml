"""A hashed sketch reads a NumPy scalar as the Python value that it holds."""
import collections
import os
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

import nupyml
from nupyml.search import (AMSSketch, BloomFilter, CountMinSketch, CountSketch, CuckooFilter,
                           HyperLogLog, MinHash)
from nupyml.search.sketch import _hash

SAME = [(np.int64(3), 3), (np.uint8(3), 3), (np.float64(0.1), 0.1), (np.float32(0.5), 0.5),
        (np.bool_(True), True), (np.str_("a"), "a"), (np.bytes_(b"a"), b"a"),
        ((np.int64(1), (np.str_("a"), 2)), (1, ("a", 2)))]
# other values or other types stay other items
DIFFERENT = [(np.float32(0.1), 0.1), (True, 1), (np.bool_(True), 1), (1.0, 1),
             ("a", b"a"), ("1", 1)]


@pytest.mark.parametrize("numpy_item,item", SAME)
def test_a_numpy_scalar_is_the_python_value(numpy_item, item):
    assert _hash(numpy_item, 3) == _hash(item, 3)


@pytest.mark.parametrize("first,second", DIFFERENT)
def test_type_and_value_tell_items_apart(first, second):
    assert _hash(first, 3) != _hash(second, 3)


@pytest.mark.parametrize("item,expected", [
    (3, 1068612340), (-7.5, 480378462), ("a", 1720966465), (b"a", 843132825),
    (True, 1184238588), (("a", 1), 1947104123)])
def test_python_items_keep_their_hash(item, expected):
    """blake2b of the repr, computed outside the package: saved sketches rely on it."""
    assert _hash(item, 3) == expected


def test_every_hashed_sketch_finds_a_numpy_scalar():
    bloom, counts, signed = BloomFilter(), CountMinSketch(), CountSketch()
    ams, cuckoo = AMSSketch(), CuckooFilter(random_state=0)
    for sketch in (bloom, counts, signed, ams, cuckoo):
        sketch.add(np.int64(3))
    assert 3 in bloom and 3 in cuckoo
    assert counts.estimate(3) == 1 and signed.estimate(3) == 1
    ams.add(3, -1)
    assert not ams.counters.any()
    distinct = HyperLogLog()
    for item in (3, np.int64(3), np.int32(3)):
        distinct.add(item)
    assert round(distinct.count()) == 1
    assert np.array_equal(MinHash().signature(np.array([1, 2])), MinHash().signature([1, 2]))


Pair = collections.namedtuple("Pair", "a b")
DATA = pathlib.Path(__file__).parent / "data"
ITEMS = [np.int64(i) for i in range(100, 120)]


@pytest.mark.parametrize("numpy_item,item", [
    (Pair(np.int64(1), 2), Pair(1, 2)),
    (frozenset([np.str_("a"), np.str_("b")]), frozenset(["a", "b"])),
    ((frozenset([np.int64(1)]),), (frozenset([1]),))])
def test_a_scalar_in_a_named_tuple_or_frozenset(numpy_item, item):
    assert _hash(numpy_item, 3) == _hash(item, 3)


def test_a_frozenset_hashes_the_same_in_every_process():
    """The order of a set of strings depends on PYTHONHASHSEED."""
    code = ("from nupyml.search.sketch import _hash;"
            "print(_hash((frozenset('abcdefgh'), frozenset()), 3))")
    root = str(pathlib.Path(__file__).parents[1])
    found = {subprocess.run([sys.executable, "-c", code], cwd=root, check=True,
                            env={**os.environ, "PYTHONHASHSEED": str(seed)},
                            capture_output=True, text=True).stdout for seed in range(4)}
    assert len(found) == 1


def saved_by_dev():
    """Sketches that origin/dev filled with ``ITEMS``, restored as pickle restores them."""
    state = np.load(DATA / "sketches_dev.npz")
    found = []
    for name, cls in (("bloom", BloomFilter), ("cms", CountMinSketch), ("hll", HyperLogLog)):
        sketch = cls.__new__(cls)
        sketch.__dict__.update({key.split(".")[1]: state[key][()] for key in state.files
                                if key.startswith(name + ".")})
        found.append(sketch)
    return found


def test_a_sketch_saved_by_dev_answers_as_before():
    bloom, counts, distinct = saved_by_dev()
    assert all(item in bloom for item in ITEMS)
    assert all(counts.estimate(item) >= 1 for item in ITEMS)
    registers = distinct.registers.copy()
    for item in ITEMS:
        distinct.add(item)
    assert np.array_equal(distinct.registers, registers)


@pytest.mark.filterwarnings("error::UserWarning")
def test_a_minhash_index_saved_by_dev_finds_its_sets():
    index = nupyml.load(DATA / "minhash_lsh_dev.npz")
    rng = np.random.RandomState(0)
    for i in range(6):
        assert i in index.query(rng.choice(1000, 12, replace=False))


def test_a_new_sketch_keeps_the_scalar_rule_through_pickle():
    counts = CountMinSketch()
    counts.add(np.int64(3))
    assert pickle.loads(pickle.dumps(counts)).estimate(3) == 1
