"""More sketches: heavy hitters, moments, quantiles, samples and counters.

Each object reads a stream once and keeps a summary of bounded size. The hashed
sketches use :func:`~nupyml.search.sketch._hash` or ``hashlib``, never the
salted ``hash`` of Python, so a result does not change between processes for
the items that :func:`~nupyml.search.sketch._hash` lists.
"""
import hashlib
import heapq
from bisect import bisect_right

import numpy as np

from ..utils import check_random_state
from .sketch import _hash, _key


def _positive_count(count):
    if count < 1 or count != int(count):
        raise ValueError(f"count must be a positive integer, got {count}")
    return int(count)


class MisraGries:
    """Find the frequent items of a stream with at most ``k - 1`` counters.

    Use it to list all items that can occur more than ``n / k`` times. An
    estimate is never more than the true count, and is at most ``n / k`` below
    it, where ``n`` is the total count. No item with a true count above
    ``n / k`` is missing from :attr:`counters`.

    Misra, J. and Gries, D. (1982), "Finding repeated elements".
    """

    def __init__(self, k=100):
        if not k >= 2:
            raise ValueError("k must be at least 2")
        self.k = k
        self.counters = {}
        self.n_seen = 0

    def add(self, item, count=1):
        count = _positive_count(count)
        item = _key(item)
        self.n_seen += count
        if item in self.counters:
            self.counters[item] += count
            return
        if len(self.counters) == self.k - 1:
            # One decrement of all counters for each unit of the new item.
            step = min(count, min(self.counters.values()))
            self.counters = {x: c - step for x, c in self.counters.items() if c > step}
            count -= step
        if count:
            self.counters[item] = count

    def estimate(self, item):
        return self.counters.get(_key(item), 0)


class SpaceSaving:
    """Frequent items with exactly ``k`` counters; a new item takes the smallest.

    Use it for the top items of a stream. An estimate of a counted item is never
    less than the true count and is at most ``n / k`` above it. ``errors[item]``
    bounds the excess of each counted item. The search for the smallest counter
    costs ``O(k)``; the paper uses a linked structure to do it in ``O(1)``.

    Metwally, A., Agrawal, D. and El Abbadi, A. (2005), "Efficient computation
    of frequent and top-k elements in data streams".
    """

    def __init__(self, k=100):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.counters = {}
        self.errors = {}
        self.n_seen = 0

    def add(self, item, count=1):
        count = _positive_count(count)
        item = _key(item)
        self.n_seen += count
        if item in self.counters:
            self.counters[item] += count
        elif len(self.counters) < self.k:
            self.counters[item] = count
            self.errors[item] = 0
        else:
            smallest = min(self.counters, key=self.counters.get)
            floor = self.counters.pop(smallest)
            del self.errors[smallest]
            self.counters[item] = floor + count
            self.errors[item] = floor

    def estimate(self, item):
        """An upper bound of the count; for an uncounted item, the smallest counter."""
        item = _key(item)
        if item in self.counters:
            return self.counters[item]
        return min(self.counters.values()) if len(self.counters) == self.k else 0

    def top(self, n=10):
        """The ``n`` largest ``(item, estimate)`` pairs."""
        return heapq.nlargest(n, self.counters.items(), key=lambda pair: pair[1])


class CountSketch:
    """Signed frequency sketch: an estimate with no bias, unlike Count-Min.

    Each row adds ``+count`` or ``-count`` to one cell; the estimate is the
    median over the rows. The error of one row has variance at most
    ``F2 / width``, where ``F2`` is the sum of squared true counts. Use it when
    counts can be negative or when a few items hold most of the stream.

    Charikar, M., Chen, K. and Farach-Colton, M. (2002), "Finding frequent items
    in data streams".
    """

    def __init__(self, width=1000, depth=5, seed=0):
        self.width = width
        self.depth = depth
        self.seed = seed
        self.table = np.zeros((depth, width), dtype=np.int64)

    def _cells(self, item):
        hashes = [_hash(item, self.seed * self.depth + row) for row in range(self.depth)]
        columns = np.array([h % self.width for h in hashes])
        # the sign comes from the top bit, the column from the value modulo width
        signs = np.array([1 if h >> 30 else -1 for h in hashes])
        return np.arange(self.depth), columns, signs

    def add(self, item, count=1):
        rows, columns, signs = self._cells(item)
        self.table[rows, columns] += signs * count

    def estimate(self, item):
        rows, columns, signs = self._cells(item)
        return float(np.median(signs * self.table[rows, columns]))


class AMSSketch:
    """Estimate the second frequency moment ``F2`` (the self-join size).

    Each of ``depth * width`` counters holds the sum of the counts, each with a
    random sign for its item. The estimate is the median over ``depth`` groups of
    the mean of ``width`` squared counters. One group has variance at most
    ``2 * F2**2 / width``. One ``add`` changes every counter; use
    :class:`CountSketch` when the update cost matters. The signs come from
    SHAKE-128, where the paper needs four-wise independent signs.

    Alon, N., Matias, Y. and Szegedy, M. (1996), "The space complexity of
    approximating the frequency moments".
    """

    def __init__(self, width=64, depth=5, seed=0):
        self.width = width
        self.depth = depth
        self.seed = seed
        self.counters = np.zeros((depth, width), dtype=np.int64)

    def _signs(self, item):
        size = self.depth * self.width
        digest = hashlib.shake_128(repr((self.seed, _key(item))).encode()).digest((size + 7) // 8)
        bits = np.unpackbits(np.frombuffer(digest, np.uint8), count=size)
        return (2 * bits.astype(np.int64) - 1).reshape(self.depth, self.width)

    def add(self, item, count=1):
        self.counters += count * self._signs(item)

    def second_moment(self):
        return self.inner_product(self)

    def inner_product(self, other):
        """Estimate ``sum_x f(x) g(x)`` (the join size) of two equal-seed sketches."""
        if (self.seed, self.counters.shape) != (other.seed, other.counters.shape):
            raise ValueError("the sketches need equal width, depth and seed")
        return float(np.median((self.counters.astype(float) * other.counters).mean(axis=1)))


class GKQuantiles:
    """Quantiles of a stream with a guaranteed rank error of ``eps * n``.

    Use it when the error bound must hold for every input order. The summary
    holds tuples ``(value, g, delta)``: ``g`` is the gap in least rank to the
    tuple before, ``delta`` the uncertainty of the rank. A new tuple gets the
    ``g + delta - 1`` of the tuple after it, which is at most the
    ``floor(2 eps n)`` of the paper. It compresses without the bands of the
    paper, so the error bound holds but the worst-case space bound of the paper
    is not proved for it.

    Greenwald, M. and Khanna, S. (2001), "Space-efficient online computation of
    quantile summaries".
    """

    def __init__(self, eps=0.01):
        if not 0 < eps < 0.5:
            raise ValueError("eps must be between 0 and 0.5")
        self.eps = eps
        self.values, self.gaps, self.deltas = [], [], []
        self.n_seen = 0

    def add(self, value):
        value = float(value)
        if value != value:
            raise ValueError("NaN has no rank")
        i = bisect_right(self.values, value)
        inside = 0 < i < len(self.values)
        delta = self.gaps[i] + self.deltas[i] - 1 if inside else 0
        self.values.insert(i, value)
        self.gaps.insert(i, 1)
        self.deltas.insert(i, delta)
        self.n_seen += 1
        if self.n_seen % max(1, int(1 / (2 * self.eps))) == 0:
            self._compress()

    def _compress(self):
        limit = int(2 * self.eps * self.n_seen)
        # the first and last tuple stay: they are the exact minimum and maximum
        for i in range(len(self.values) - 2, 0, -1):
            if self.gaps[i] + self.gaps[i + 1] + self.deltas[i + 1] <= limit:
                self.gaps[i + 1] += self.gaps[i]
                del self.values[i], self.gaps[i], self.deltas[i]

    def quantile(self, q):
        """A stream value whose rank is within ``eps * n`` of ``ceil(q * n)``."""
        if not self.values:
            return np.nan
        if not 0 <= q <= 1:
            raise ValueError("q must be between 0 and 1")
        least = np.cumsum(self.gaps)
        most = least + self.deltas
        rank = max(1, int(np.ceil(q * self.n_seen)))
        worst = np.maximum(rank - least, most - rank)
        return self.values[int(np.argmin(worst))]


class KLLSketch:
    """Mergeable quantile sketch with compactors of geometrically growing size.

    Use it for quantiles of streams that are split over machines. A full
    compactor sorts its items and sends every second one, from a random start,
    one level up, where it counts twice. The rank error is about ``1 / k`` of
    ``n`` with high probability. This is the compactor scheme of the paper with
    capacity ``k * c**depth``, without its final sampler and top sketch.

    Karnin, Z., Lang, K. and Liberty, E. (2016), "Optimal quantile approximation
    in streams".
    """

    def __init__(self, k=200, c=2 / 3, random_state=None):
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k = k
        self.c = c
        self.compactors = [[]]
        self.n_seen = 0
        self._rng = check_random_state(random_state)

    def _capacity(self, level):
        return max(2, int(np.ceil(self.k * self.c ** (len(self.compactors) - 1 - level))))

    def add(self, value):
        value = float(value)
        if value != value:
            raise ValueError("NaN has no rank")
        self.compactors[0].append(value)
        self.n_seen += 1
        self._compact()

    def merge(self, other):
        """Add the content of ``other``, which does not change."""
        while len(self.compactors) < len(other.compactors):
            self.compactors.append([])
        for mine, theirs in zip(self.compactors, other.compactors):
            mine.extend(theirs)
        self.n_seen += other.n_seen
        self._compact()
        return self

    def _compact(self):
        while True:
            sizes = [len(c) for c in self.compactors]
            capacities = [self._capacity(h) for h in range(len(sizes))]
            if sum(sizes) <= sum(capacities):
                return
            level = next(h for h, size in enumerate(sizes) if size > capacities[h])
            if level + 1 == len(self.compactors):
                self.compactors.append([])
            items = sorted(self.compactors[level])
            # an odd item stays, so the total weight stays equal to n
            keep = [items.pop()] if len(items) % 2 else []
            self.compactors[level + 1].extend(items[self._rng.randint(2)::2])
            self.compactors[level] = keep

    def _weighted(self):
        values = np.concatenate([np.asarray(c, float) for c in self.compactors])
        weights = np.concatenate([np.full(len(c), 2 ** h) for h, c in enumerate(self.compactors)])
        order = np.argsort(values, kind="stable")
        return values[order], np.cumsum(weights[order])

    def rank(self, value):
        """Estimated number of stream values ``<= value``."""
        values, cumulative = self._weighted()
        i = np.searchsorted(values, value, side="right")
        return int(cumulative[i - 1]) if i else 0

    def quantile(self, q):
        if not self.n_seen:
            return np.nan
        if not 0 <= q <= 1:
            raise ValueError("q must be between 0 and 1")
        values, cumulative = self._weighted()
        return float(values[np.searchsorted(cumulative, q * self.n_seen)])


class WeightedReservoirSampler:
    """A sample of ``k`` items without replacement, in proportion to weights.

    Each item gets the key ``u**(1 / w)`` with ``u`` uniform on ``(0, 1)``; the
    sample is the ``k`` items with the largest keys. The result has the law of
    ``k`` successive draws, each in proportion to the weights that remain. The
    code stores ``log(u) / w``, which keeps the order and does not underflow.
    An item of weight zero is never drawn.

    Efraimidis, P. and Spirakis, P. (2006), "Weighted random sampling with a
    reservoir" (algorithm A-Res).
    """

    def __init__(self, k, random_state=None):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.heap = []      # (key, arrival, item), the smallest key first
        self.n_seen = 0
        self._rng = check_random_state(random_state)

    def add(self, item, weight=1.0):
        if not 0 <= weight < np.inf:
            raise ValueError(f"weight must be finite and not negative, got {weight}")
        self.n_seen += 1
        if weight == 0:
            return
        entry = (float(np.log(1.0 - self._rng.random_sample()) / weight), self.n_seen, item)
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, entry)
        elif entry > self.heap[0]:
            heapq.heapreplace(self.heap, entry)

    def sample(self):
        """The sampled items, the largest key first."""
        return [item for _, _, item in sorted(self.heap, reverse=True)]


class CuckooFilter:
    """Set membership with deletion, in buckets of short fingerprints.

    Use it in place of a Bloom filter when items must be removed. An added item
    is always found. An absent item is reported present with probability at
    most ``2 * bucket_size / (2**fingerprint_bits - 1)``. :meth:`add` returns
    ``False``, and changes nothing, when it finds no free place in
    ``max_kicks`` moves (the paper calls the filter full then; this class also
    undoes the moves, so no stored item is lost). Remove only an item that was added: the removal of an
    absent item can delete the fingerprint of another.

    Fan, B., Andersen, D., Kaminsky, M. and Mitzenmacher, M. (2014), "Cuckoo
    filter: practically better than Bloom".
    """

    def __init__(self, capacity=1000, fingerprint_bits=12, bucket_size=4,
                 max_kicks=500, random_state=None):
        if not 1 <= fingerprint_bits <= 16:
            raise ValueError("fingerprint_bits must be between 1 and 16")
        self.fingerprint_bits = fingerprint_bits
        self.bucket_size = bucket_size
        self.max_kicks = max_kicks
        if capacity < 1 or bucket_size < 1:
            raise ValueError("capacity and bucket_size must be at least 1")
        # a power of two, so the exclusive or of two indices stays in range; small
        # buckets fill up at a lower load
        load = 0.95 if bucket_size >= 4 else 0.8 if bucket_size > 1 else 0.45
        buckets = int(np.ceil(capacity / bucket_size / load))
        self.table = np.zeros((1 << max(1, buckets - 1).bit_length(), bucket_size), np.uint16)
        self.n_items = 0
        self._rng = check_random_state(random_state)

    def _other(self, index, fingerprint):
        return (index ^ _hash(fingerprint, 1)) % len(self.table)

    def _locate(self, item):
        h = _hash(item, 0)
        fingerprint = _hash(item, 2) % ((1 << self.fingerprint_bits) - 1) + 1
        first = h % len(self.table)
        return fingerprint, first, self._other(first, fingerprint)

    def _put(self, index, fingerprint):
        free = np.flatnonzero(self.table[index] == 0)
        if not len(free):
            return False
        self.table[index, free[0]] = fingerprint
        self.n_items += 1
        return True

    def add(self, item):
        fingerprint, first, second = self._locate(item)
        if self._put(first, fingerprint) or self._put(second, fingerprint):
            return True
        index = first if self._rng.randint(2) else second
        path = []
        for _ in range(self.max_kicks):
            slot = self._rng.randint(self.bucket_size)
            path.append((index, slot))
            fingerprint, self.table[index, slot] = int(self.table[index, slot]), fingerprint
            index = self._other(index, fingerprint)
            if self._put(index, fingerprint):
                return True
        for index, slot in reversed(path):
            fingerprint, self.table[index, slot] = int(self.table[index, slot]), fingerprint
        return False

    def __contains__(self, item):
        fingerprint, first, second = self._locate(item)
        return bool((self.table[[first, second]] == fingerprint).any())

    def remove(self, item):
        """Delete one copy; return whether a matching fingerprint was there."""
        fingerprint, first, second = self._locate(item)
        for index in (first, second):
            found = np.flatnonzero(self.table[index] == fingerprint)
            if len(found):
                self.table[index, found[0]] = 0
                self.n_items -= 1
                return True
        return False


class MorrisCounter:
    """Count to ``n`` with a register of about ``log(log(n))`` bits.

    The exponent ``x`` grows with probability ``base**-x`` at each event, and
    ``(base**x - 1) / (base - 1)`` estimates the count with no bias. The variance
    is ``(base - 1) * n * (n - 1) / 2``, so a base near 1 is more accurate and
    uses a larger exponent.

    Morris, R. (1978), "Counting large numbers of events in small registers".
    """

    def __init__(self, base=2.0, random_state=None):
        if not base > 1:
            raise ValueError("base must be above 1")
        self.base = base
        self.exponent = 0
        self._rng = check_random_state(random_state)

    def add(self, count=1):
        while count > 0:
            # the number of events up to the next growth is geometric
            p = self.base ** -self.exponent
            # below 1e-12 the exponential law is equal and does not overflow
            wait = (self._rng.geometric(p) if p > 1e-12
                    else np.ceil(self._rng.exponential() / p))
            if wait > count:
                return
            count -= wait
            self.exponent += 1

    def estimate(self):
        return (self.base ** self.exponent - 1) / (self.base - 1)


class FrequentDirections:
    """A sketch ``B`` of ``ell`` rows with ``B.T @ B`` close to ``A.T @ A``.

    Use it for the covariance or the top directions of rows that arrive one by
    one. For every unit vector ``x``,
    ``0 <= |Ax|**2 - |Bx|**2 <= |A|_F**2 / ell``. The buffer holds ``2 * ell``
    rows; when full, a singular value decomposition subtracts the square of the
    ``ell``-th singular value from all squared singular values.

    Liberty, E. (2013), "Simple and deterministic matrix sketching"; the buffer
    of ``2 * ell`` rows follows Ghashami, M. et al. (2016), "Frequent
    directions: simple and deterministic matrix sketching".
    """

    def __init__(self, ell, n_features):
        if ell < 1:
            raise ValueError("ell must be at least 1")
        self.ell = ell
        self.buffer = np.zeros((2 * ell, n_features))
        self.n_filled = 0
        self.n_seen = 0

    def _shrink(self, rows):
        _, s, vt = np.linalg.svd(rows, full_matrices=False)
        delta = s[self.ell - 1] ** 2 if len(s) >= self.ell else 0.0
        kept = np.sqrt(np.maximum(s ** 2 - delta, 0))[:, None] * vt
        return kept[:self.ell]

    def update(self, X):
        """Add one row or a matrix of rows."""
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != self.buffer.shape[1] or not np.isfinite(X).all():
            raise ValueError(f"rows need {self.buffer.shape[1]} finite features")
        self.n_seen += len(X)
        while len(X):
            if self.n_filled == len(self.buffer):
                kept = self._shrink(self.buffer)
                self.buffer[:] = 0
                self.buffer[:len(kept)] = kept
                self.n_filled = len(kept)
            take = X[:len(self.buffer) - self.n_filled]
            self.buffer[self.n_filled:self.n_filled + len(take)] = take
            self.n_filled += len(take)
            X = X[len(take):]
        return self

    def sketch(self):
        """The ``(ell, n_features)`` matrix ``B``; the state does not change."""
        rows = self.buffer[:self.n_filled]
        if len(rows) > self.ell:
            rows = self._shrink(rows)
        out = np.zeros((self.ell, self.buffer.shape[1]))
        out[:len(rows)] = rows
        return out


__all__ = ["MisraGries", "SpaceSaving", "CountSketch", "AMSSketch", "GKQuantiles",
           "KLLSketch", "WeightedReservoirSampler", "CuckooFilter", "MorrisCounter",
           "FrequentDirections"]
