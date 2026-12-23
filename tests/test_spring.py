"""SPRING: the worked example of the paper and brute force over every start."""
import tracemalloc

import numpy as np
import pytest

from nupyml import load, save
from nupyml.sequence import SPRING, dtw_distance
from nupyml.utils.estimator_checks import check_estimator

# Example 1 of Sakurai et al. (2007): X[2 : 5] (from 1, both ends in) has
# distance 6 and is reported at time 7.
Y = [11.0, 6, 9, 4]
X = [5.0, 12, 6, 10, 6, 5, 13]


def test_worked_example_of_the_paper():
    spring = SPRING(threshold=15).fit(Y)
    assert [spring.update([x]) for x in X[:6]] == [[]] * 6
    # column t = 6 of Figure 5: distances and starts (from 1) of rows 1 to 4
    assert np.array_equal(spring.distance_, [36, 2, 17, 7])
    assert np.array_equal(spring.start_ + 1, [6, 4, 4, 2])
    assert spring.update([X[6]]) == [(6.0, 1, 5)]
    assert spring.best_ == (6.0, 1, 5)
    # after the report only the paths that start after the match remain
    assert np.array_equal(spring.distance_, [4, np.inf, np.inf, np.inf])
    assert spring.finish() == []


def brute_force(query, stream):
    """The DTW distance of every subsequence, by the library's own table."""
    return {(a, b): dtw_distance(query, stream[a:b])
            for a in range(len(stream)) for b in range(a + 1, len(stream) + 1)}


@pytest.mark.parametrize("seed", range(20))
def test_best_match_equals_brute_force(seed):
    rng = np.random.RandomState(seed)
    query, stream = rng.randint(0, 5, 4).astype(float), rng.randint(0, 5, 12).astype(float)
    spring = SPRING(metric="cityblock").fit(query)
    spring.update(stream)
    every = brute_force(query, stream)
    distance, start, end = spring.best_
    assert distance == min(every.values()) == every[start, end]


@pytest.mark.parametrize("seed", range(40))
def test_disjoint_matches(seed):
    rng = np.random.RandomState(seed)
    query, stream = rng.randint(0, 6, 3).astype(float), rng.randint(0, 6, 25).astype(float)
    every = brute_force(query, stream)
    found = SPRING(threshold=2, metric="cityblock").fit(query).find(stream)
    for distance, start, end in found:
        assert distance == every[start, end] <= 2
    assert all(a[2] <= b[1] for a, b in zip(found, found[1:]))
    # not true in general (a group can chain past the reported match, see the
    # docstring), but true for these seeds: each subsequence within the
    # threshold meets a reported match that is at least as good
    for (start, end), distance in every.items():
        if distance <= 2:
            assert any(d <= distance and start < e and s < end for d, s, e in found)


def test_two_copies_of_a_template_are_found():
    rng = np.random.RandomState(0)
    template = np.sin(np.linspace(0, 6, 20))[:, None] * [1.0, -1.0]
    stream = rng.normal(0, 3, (100, 2))
    stream[10:30] = template
    stream[60:80] = template
    found = SPRING(threshold=1.0).fit(template).find(stream)
    assert [(s, e) for _, s, e in found] == [(10, 30), (60, 80)]


def test_stream_in_pieces_equals_find_and_survives_a_save(tmp_path):
    rng = np.random.RandomState(1)
    query, stream = rng.randn(5), rng.randn(60)
    spring = SPRING(threshold=2.0).fit(query)
    whole = spring.find(stream)
    assert spring.n_frames_ == 0 and whole
    out = spring.update(stream[:17])
    save(spring, tmp_path / "spring")
    spring = load(tmp_path / "spring")
    out += spring.update(stream[17:]) + spring.finish()
    assert out == whole


def test_edges():
    spring = SPRING(threshold=0).fit([1.0, 2.0])
    assert spring.update(np.empty(0)) == [] and spring.finish() == []
    assert spring.find([1.0, 2.0]) == [(0.0, 0, 2)]
    for bad in ([np.nan], np.zeros((2, 3))):
        with pytest.raises(ValueError):
            spring.update(bad)
    with pytest.raises(ValueError):
        SPRING().fit([])
    with pytest.raises(ValueError):
        SPRING(metric="cosine").fit([1.0])
    with pytest.raises(RuntimeError):
        SPRING().update([1.0])


def test_conformance():
    check_estimator(SPRING())


def test_long_update_needs_little_memory():
    x = np.random.RandomState(0).randn(39000 * 2).reshape(-1, 13)
    spring = SPRING(1.0).fit(x[:50])
    tracemalloc.start()
    spring.find(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 5e6


def test_of_two_equal_matches_the_first_is_reported():
    # [0] and [0, 1] are both at distance 1 from [0, 1, 0]
    spring = SPRING(1.0, metric="cityblock").fit([0.0, 1.0, 0.0])
    assert spring.find([0.0, 1.0]) == [(1.0, 0, 1)]
    assert spring.best_ is None and spring.update([0.0, 1.0]) == []
    assert spring.best_ == (1.0, 0, 1)


def test_a_chain_of_overlaps_is_one_group():
    # (1, 2) is within the threshold and meets no reported match
    assert SPRING(5.0).fit([2.0, 2, 2]).find([2.0, 3]) == [(0.0, 0, 1)]
    assert dtw_distance([2.0, 2, 2], [3.0]) == 3
