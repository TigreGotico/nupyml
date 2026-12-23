"""Sketches against exact counts, published error bounds and worked examples."""
import itertools
import pickle

import numpy as np
import pytest

from nupyml.persistence import _Writer
from nupyml.search import (AMSSketch, CountSketch, CuckooFilter, FrequentDirections,
                           GKQuantiles, KLLSketch, MisraGries, MorrisCounter,
                           SpaceSaving, WeightedReservoirSampler)
from nupyml.streaming import OnlineQuantile


def zipf_stream(seed, n=3000, items=200):
    rng = np.random.RandomState(seed)
    p = 1 / np.arange(1, items + 1)
    return rng.choice(items, size=n, p=p / p.sum())


def exact(stream):
    values, counts = np.unique(stream, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


@pytest.mark.parametrize("seed", range(5))
def test_misra_gries_bound(seed):
    stream, k = zipf_stream(seed), 20
    sketch = MisraGries(k)
    for x in stream:
        sketch.add(x)
        assert len(sketch.counters) <= k - 1
    for x, count in exact(stream).items():
        assert count - len(stream) / k <= sketch.estimate(x) <= count


def test_misra_gries_by_hand_and_weighted_add():
    sketch = MisraGries(3)
    for x in "aabcad":
        sketch.add(x)
    # "c" meets two full counters and cancels one "a" and one "b"
    assert sketch.counters == {"a": 2, "d": 1}
    weighted, unit = MisraGries(3), MisraGries(3)
    for x, count in [("a", 4), ("b", 2), ("c", 5), ("a", 1), ("d", 1)]:
        weighted.add(x, count)
        for _ in range(count):
            unit.add(x)
    assert weighted.counters == unit.counters and weighted.n_seen == 13


@pytest.mark.parametrize("seed", range(5))
def test_space_saving_bound(seed):
    stream, k = zipf_stream(seed), 20
    sketch = SpaceSaving(k)
    for x in stream:
        sketch.add(x)
    true = exact(stream)
    assert len(sketch.counters) == k
    assert sum(sketch.counters.values()) == len(stream)
    for x, count in true.items():
        assert count <= sketch.estimate(x) <= count + len(stream) / k
        if x in sketch.counters:
            assert sketch.counters[x] - sketch.errors[x] <= count
    top = sorted(true, key=true.get, reverse=True)[:3]
    assert [x for x, _ in sketch.top(3)] == top


def test_count_sketch_error_and_bias():
    stream = zipf_stream(0)
    true = exact(stream)
    f2 = sum(c * c for c in true.values())
    width = 64
    errors = []
    for seed in range(30):
        sketch = CountSketch(width=width, depth=5, seed=seed)
        for x, count in true.items():
            sketch.add(x, count)
        errors += [sketch.estimate(x) - true[x] for x in list(true)[:40]]
    errors = np.array(errors)
    # one row is above sqrt(8 F2 / w) with probability 1/8; the median of 5 far less
    assert np.mean(np.abs(errors) > np.sqrt(8 * f2 / width)) < 0.02
    # signed counters: no bias (Count-Min has a bias of about n / width = 47)
    assert abs(errors.mean()) < 3


def test_count_sketch_negative_counts_cancel():
    sketch = CountSketch(width=50, depth=3)
    sketch.add("a", 7)
    sketch.add("a", -7)
    assert not sketch.table.any()


def test_ams_second_moment():
    stream = zipf_stream(1)
    true = exact(stream)
    f2 = sum(c * c for c in true.values())
    estimates = []
    for seed in range(40):
        sketch = AMSSketch(width=64, depth=1, seed=seed)
        for x, count in true.items():
            sketch.add(x, count)
        estimates.append(sketch.second_moment())
    estimates = np.array(estimates)
    # unbiased, with variance at most 2 F2^2 / width
    assert abs(estimates.mean() - f2) < 4 * f2 * np.sqrt(2 / 64 / 40)
    assert np.mean((estimates - f2) ** 2) < 2 * 2 * f2 ** 2 / 64


def test_ams_join_size():
    left, right = AMSSketch(width=2000, depth=5), AMSSketch(width=2000, depth=5)
    left.add("a", 30), left.add("b", 10)
    right.add("a", 20), right.add("c", 50)
    assert abs(left.inner_product(right) - 600) < 150
    with pytest.raises(ValueError):
        left.inner_product(AMSSketch(width=2000, depth=5, seed=1))


def check_rank(values, answer, q, eps):
    """The rank interval of ``answer`` comes within ``eps n`` of ``ceil(q n)``."""
    n = len(values)
    rank = max(1, int(np.ceil(q * n)))
    low, high = np.sum(values < answer) + 1, np.sum(values <= answer)
    assert low <= high, "the answer is not a stream value"
    assert low - eps * n <= rank <= high + eps * n, (q, rank, low, high)


@pytest.mark.parametrize("order", ["random", "sorted", "reversed", "ties", "zigzag"])
def test_gk_bound_on_every_order(order):
    rng = np.random.RandomState(0)
    values = rng.normal(size=5000)
    if order == "sorted":
        values = np.sort(values)
    elif order == "reversed":
        values = np.sort(values)[::-1]
    elif order == "ties":
        values = rng.randint(7, size=5000).astype(float)
    elif order == "zigzag":
        values = np.array([(-1) ** i * i for i in range(5000)], float)
    eps = 0.01
    sketch = GKQuantiles(eps)
    for i, x in enumerate(values):
        sketch.add(x)
        if i % 977 == 0 or i == len(values) - 1:
            for q in np.linspace(0, 1, 41):
                check_rank(values[:i + 1], sketch.quantile(q), q, eps)
    assert len(sketch.values) < 800


def test_gk_edges():
    sketch = GKQuantiles()
    assert np.isnan(sketch.quantile(0.5))
    sketch.add(4.0)
    assert sketch.quantile(0) == sketch.quantile(1) == 4.0
    with pytest.raises(ValueError):
        sketch.add(np.nan)


@pytest.mark.parametrize("order", ["random", "sorted"])
def test_kll_rank_error_over_seeds(order):
    values = np.random.RandomState(1).permutation(20000).astype(float)
    if order == "sorted":
        values = np.sort(values)
    worst = []
    for seed in range(8):
        sketch = KLLSketch(k=200, random_state=seed)
        for x in values:
            sketch.add(x)
        weight = sum(len(c) * 2 ** h for h, c in enumerate(sketch.compactors))
        assert weight == sketch.n_seen == len(values)
        assert sum(len(c) for c in sketch.compactors) < 700
        ranks = np.arange(1000, 20000, 1000)
        # values are 0 .. n-1, so the true rank of v is v + 1
        worst.append(max(abs(sketch.rank(v) - (v + 1)) for v in ranks) / len(values))
        assert abs(sketch.quantile(0.5) - 10000) < 500
    assert max(worst) < 0.025


def test_kll_merge_and_exact_when_small():
    small = KLLSketch(k=50, random_state=0)
    for x in [3.0, 1.0, 2.0]:
        small.add(x)
    assert small.quantile(0.5) == 2.0 and small.rank(2.5) == 2 and small.rank(0) == 0
    parts = [KLLSketch(k=200, random_state=i) for i in range(4)]
    values = np.random.RandomState(2).permutation(20000).astype(float)
    for part, chunk in zip(parts, np.split(values, 4)):
        for x in chunk:
            part.add(x)
    for part in parts[1:]:
        parts[0].merge(part)
    assert parts[0].n_seen == 20000
    assert sum(len(c) * 2 ** h for h, c in enumerate(parts[0].compactors)) == 20000
    assert abs(parts[0].rank(5000) - 5001) < 500


def test_weighted_reservoir_inclusion_probabilities():
    weights = [1.0, 2.0, 3.0, 4.0]
    # successive sampling without replacement, by enumeration of all ordered pairs
    expected = np.zeros(4)
    for i, j in itertools.permutations(range(4), 2):
        p = weights[i] / 10 * weights[j] / (10 - weights[i])
        expected[[i, j]] += p
    hits = np.zeros(4)
    trials = 6000
    sampler_seed = np.random.RandomState(0)
    for _ in range(trials):
        sampler = WeightedReservoirSampler(2, random_state=sampler_seed)
        for item, weight in enumerate(weights):
            sampler.add(item, weight)
        hits[sampler.sample()] += 1
    assert np.abs(hits / trials - expected).max() < 0.02


def test_weighted_reservoir_edges():
    sampler = WeightedReservoirSampler(3, random_state=0)
    sampler.add("a"), sampler.add("never", 0.0), sampler.add("b", 1e-300)
    assert sorted(sampler.sample()) == ["a", "b"] and sampler.n_seen == 3
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            sampler.add("c", bad)


def test_cuckoo_filter_membership_and_deletion():
    cuckoo = CuckooFilter(capacity=2000, random_state=0)
    for i in range(2000):
        assert cuckoo.add(f"in{i}")
    assert all(f"in{i}" in cuckoo for i in range(2000))
    false_positives = np.mean([f"out{i}" in cuckoo for i in range(20000)])
    assert false_positives < 2 * 4 / (2 ** 12 - 1) * 1.5
    for i in range(0, 2000, 2):
        assert cuckoo.remove(f"in{i}")
    assert all(f"in{i}" in cuckoo for i in range(1, 2000, 2))
    assert np.mean([f"in{i}" in cuckoo for i in range(0, 2000, 2)]) < 0.01
    assert cuckoo.n_items == 1000


def test_cuckoo_filter_full_changes_nothing():
    cuckoo = CuckooFilter(capacity=8, bucket_size=2, max_kicks=20, random_state=0)
    added = []
    for i in range(200):
        before = cuckoo.table.copy()
        if cuckoo.add(i):
            added.append(i)
        else:
            np.testing.assert_array_equal(cuckoo.table, before)
    assert len(added) == cuckoo.n_items <= cuckoo.table.size < 200
    assert all(i in cuckoo for i in added)
    assert np.int64(added[0]) in cuckoo


@pytest.mark.parametrize("base", [2.0, 1.1])
def test_morris_counter_moments(base):
    n, trials = 300, 4000
    rng = np.random.RandomState(0)
    estimates = []
    for _ in range(trials):
        counter = MorrisCounter(base=base, random_state=rng)
        counter.add(n)
        estimates.append(counter.estimate())
    variance = (base - 1) * n * (n - 1) / 2
    assert abs(np.mean(estimates) - n) < 4 * np.sqrt(variance / trials)
    assert np.var(estimates) == pytest.approx(variance, rel=0.15)


def test_morris_counter_first_event_is_certain():
    counter = MorrisCounter(random_state=0)
    assert counter.estimate() == 0
    counter.add()
    assert counter.exponent == 1 and counter.estimate() == 1


@pytest.mark.parametrize("seed", range(5))
def test_frequent_directions_bound(seed):
    rng = np.random.RandomState(seed)
    A = rng.normal(size=(500, 30)) @ np.diag(0.85 ** np.arange(30))
    ell = 10
    sketch = FrequentDirections(ell, 30)
    for start in range(0, 500, 17):
        sketch.update(A[start:start + 17])
    B = sketch.sketch()
    assert B.shape == (ell, 30) and sketch.n_seen == 500
    gap = np.linalg.eigvalsh(A.T @ A - B.T @ B)
    assert gap.min() > -1e-8
    assert gap.max() <= np.sum(A ** 2) / ell


def test_frequent_directions_exact_at_low_rank():
    A = np.random.RandomState(0).normal(size=(100, 3)) @ np.random.RandomState(1).normal(size=(3, 8))
    B = FrequentDirections(6, 8).update(A).sketch()
    np.testing.assert_allclose(B.T @ B, A.T @ A, rtol=1e-8)
    assert not FrequentDirections(4, 8).sketch().any()
    with pytest.raises(ValueError):
        FrequentDirections(4, 8).update(np.full((1, 8), np.nan))


def test_p2_quantile_worked_example_of_the_paper():
    """Jain and Chlamtac (1985), Table I: the median after 20 observations."""
    observations = [0.02, 0.15, 0.74, 3.39, 0.83, 22.37, 10.15, 15.43, 38.62, 15.92,
                    34.60, 10.28, 1.47, 0.40, 0.05, 11.39, 0.27, 0.42, 0.09, 11.37]
    p2 = OnlineQuantile(0.5).update_batch(observations)
    np.testing.assert_allclose(p2.heights, [0.02, 0.49, 4.44, 17.20, 38.62], atol=0.005)
    assert p2.n == [1, 6, 10, 16, 20]


def sketches():
    fd = FrequentDirections(3, 4).update(np.eye(4))
    filled = [MisraGries(4), SpaceSaving(4), CountSketch(8, 2), AMSSketch(8, 2),
              CuckooFilter(16, random_state=0)]
    for sketch in filled:
        sketch.add("a")
    for sketch in (GKQuantiles(), KLLSketch(random_state=0)):
        sketch.add(1.0)
        filled.append(sketch)
    reservoir, morris = WeightedReservoirSampler(2, random_state=0), MorrisCounter(random_state=0)
    reservoir.add("a"), morris.add(5)
    return filled + [reservoir, morris, fd]


@pytest.mark.parametrize("sketch", sketches(), ids=lambda s: type(s).__name__)
def test_state_is_writable_and_survives_pickle(sketch):
    _Writer().run(sketch)
    copy = pickle.loads(pickle.dumps(sketch))
    assert vars(copy).keys() == vars(sketch).keys()


def test_frequent_directions_keeps_a_late_direction():
    """Plain truncation of the SVD loses a weak direction that keeps arriving."""
    ell, d = 10, 12
    A = np.zeros((ell + 1000, d))
    A[:ell, :ell] = 10 * np.eye(ell)
    A[ell:, ell] = 1.0
    sketch = FrequentDirections(ell, d)
    for row in A:
        sketch.update(row)
    B = sketch.sketch()
    assert np.linalg.eigvalsh(A.T @ A - B.T @ B).max() <= np.sum(A ** 2) / ell + 1e-8


@pytest.mark.parametrize("bucket_size", [1, 2, 3, 4])
def test_cuckoo_filter_takes_capacity_items(bucket_size):
    cuckoo = CuckooFilter(capacity=1900, bucket_size=bucket_size, random_state=0)
    assert all([cuckoo.add(i) for i in range(1900)])


@pytest.mark.parametrize("kwargs", [{"capacity": 0}, {"capacity": -5}, {"bucket_size": 0}])
def test_cuckoo_filter_needs_positive_sizes(kwargs):
    with pytest.raises(ValueError):
        CuckooFilter(**kwargs)


def test_cuckoo_filter_removes_one_copy():
    cuckoo = CuckooFilter(random_state=0)
    cuckoo.add("a")
    cuckoo.add("a")
    assert cuckoo.remove("a") and "a" in cuckoo and cuckoo.n_items == 1


def test_space_saving_absent_item_with_free_counters():
    summary = SpaceSaving(k=4)
    summary.add("a", 5)
    assert summary.estimate("b") == 0


@pytest.mark.parametrize("count", [10**13, 10**16, 10**18])
def test_morris_counter_takes_large_counts(count):
    """The mean of 200 counters has a standard deviation of 0.05 of the count."""
    estimates = []
    for seed in range(200):
        counter = MorrisCounter(random_state=seed)
        counter.add(count)
        estimates.append(counter.estimate() / count)
    assert np.mean(estimates) == pytest.approx(1.0, abs=0.2)
