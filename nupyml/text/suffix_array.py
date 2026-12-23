"""Suffix array: find and count any n-gram of a corpus."""
from bisect import bisect_left, bisect_right

import numpy as np


def suffix_array(sequence):
    """Start positions of the suffixes of ``sequence``, in sorted order.

    Manber and Myers, "Suffix arrays: a new method for on-line string searches"
    (SODA 1990; SIAM Journal on Computing, 1993). The array finds any substring by binary search and takes one integer
    per position. Use it, with ``find_ngram``, to count n-grams of any length in a
    corpus without a table for each length.

    ``sequence`` is a string, or a list of tokens that can be ordered. A suffix
    comes before the longer ones that start with it. The ranks are doubled as in
    the paper, with one sort of all suffixes per round (O(n log² n), in numpy).
    """
    n = len(sequence)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    code = {symbol: i for i, symbol in enumerate(sorted(set(sequence)))}
    rank = np.fromiter((code[s] for s in sequence), np.int64, count=n)
    width = 1
    while True:
        second = np.full(n, -1)             # nothing there sorts first
        second[:max(n - width, 0)] = rank[width:]
        order = np.lexsort((second, rank))
        first, then = rank[order], second[order]
        new = np.concatenate(([0], np.cumsum((first[1:] != first[:-1])
                                             | (then[1:] != then[:-1]))))
        rank = np.empty(n, dtype=np.int64)
        rank[order] = new
        if new[-1] == n - 1:
            return order
        width *= 2


def find_ngram(sequence, array, ngram):
    """Start positions of ``ngram`` in ``sequence``, ascending.

    ``array`` is ``suffix_array(sequence)``, and ``ngram`` has the type of
    ``sequence`` (a string, or a list of tokens). The count is the length of the
    result. An empty n-gram is at each position.
    """
    def head(i):
        return sequence[i:i + len(ngram)]

    low = bisect_left(array, ngram, key=head)
    high = bisect_right(array, ngram, lo=low, key=head)
    return np.sort(array[low:high])


__all__ = ["suffix_array", "find_ngram"]
