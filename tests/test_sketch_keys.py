"""A hashed sketch reads a NumPy scalar as the Python value that it holds."""
import numpy as np
import pytest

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
