"""Greedy set cover: few sets that together hold every item."""
import heapq

import numpy as np
import scipy.sparse as sp


def greedy_set_cover(sets, *, weights=None, universe=None, lazy=True):
    """Choose sets until each item of the universe is in one of them.

    Each step takes the set with the smallest weight per item that is not yet
    covered. Use it to choose, for example, the sentences to record so that
    each sound occurs at least once. The exact smallest cover is NP-hard; the
    greedy cover weighs at most ``H(d) = 1 + 1/2 + ... + 1/d`` times as much,
    where ``d`` is the size of the largest set (Chvátal, 1979; Johnson, 1974,
    for equal weights). It does not remove a chosen set that later choices
    make redundant.

    The lazy form keeps the old price of each set in a heap. A price can only
    rise as items are covered, so a set whose fresh price is still the
    smallest is taken with no look at the others (Minoux, 1978, for submodular
    functions). Both forms return the same result.

    Differences from the sources: a weight of zero is accepted, and equal
    prices go to the set with the lower index.

    Chvátal, V. (1979), "A greedy heuristic for the set-covering problem".
    Minoux, M. (1978), "Accelerated greedy algorithms for maximizing
    submodular set functions". Johnson, D. S. (1974), "Approximation
    algorithms for combinatorial problems".

    Parameters
    ----------
    sets : iterable of iterables of hashable items
        One collection of items for each set. A repeated item counts once. An
        incidence matrix is not accepted; pass ``np.flatnonzero(row)`` for
        each row. The function refuses boolean rows, a ``scipy.sparse``
        array and a 2-D array of the numbers 0 and 1 with two or more
        columns. It cannot tell other rows of the numbers 0 and 1, such as
        nested lists of integers, from sets, and reads them as sets of the
        items 0 and 1. A NaN is not an item.
    weights : array-like of shape (n_sets,), optional
        Finite cost of each set, zero or more. By default each set costs 1.
    universe : iterable of hashable items, optional
        The items to cover. Other items are ignored. By default all items of
        all sets.
    lazy : bool, default True
        Use the heap of old prices.

    Returns
    -------
    chosen : ndarray of int
        Indices into ``sets``, in the order of the choices. Empty when the
        universe is empty.

    Raises
    ------
    ValueError
        If an item of the universe is in no set, or an input has a wrong form.
    """
    matrix = ValueError("sets must hold items, not an incidence matrix; "
                        "pass np.flatnonzero(row) for each row")
    if sp.issparse(sets):
        raise matrix
    if isinstance(sets, np.ndarray) and sets.dtype.kind in "biuf" and (
            sets.dtype == bool
            or sets.ndim == 2 and sets.shape[1] > 1 and sets.size
            and np.isin(sets, (0, 1)).all()):
        raise matrix
    try:
        members = [set(s) for s in sets]
        uncovered = set().union(*members) if universe is None else set(universe)
    except TypeError as error:
        raise ValueError("sets must be an iterable of iterables of hashable "
                         f"items: {error}") from None
    # a NaN is not equal to itself, so it cannot name an item
    if any(isinstance(x, (float, np.floating)) and x != x
           for x in uncovered.union(*members)):
        raise ValueError("a NaN is not an item")
    # a row of booleans gives a set that holds only booleans
    if any(all(isinstance(x, (bool, np.bool_)) for x in s)
           for s in members if s):
        raise matrix
    if weights is None:
        weights = np.ones(len(members))
    try:
        weights = np.asarray(weights, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"weights must be numbers: {error}") from None
    if weights.shape != (len(members),):
        raise ValueError(f"weights must have shape ({len(members)},), "
                         f"got {weights.shape}")
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("weights must be finite and zero or more")
    missing = uncovered.difference(*members)
    if missing:
        raise ValueError(f"{len(missing)} items of the universe are in no "
                         f"set, for example {next(iter(missing))!r}")
    weights = weights.tolist()
    members = [s & uncovered for s in members]

    chosen = []
    if lazy:
        heap = [(weights[i] / len(s), i) for i, s in enumerate(members) if s]
        heapq.heapify(heap)
        while uncovered:
            _, i = heapq.heappop(heap)
            gain = len(members[i] & uncovered)
            if not gain:
                continue
            fresh = (weights[i] / gain, i)
            # the other entries are lower bounds of their current prices
            if heap and fresh > heap[0]:
                heapq.heappush(heap, fresh)
            else:
                chosen.append(i)
                uncovered -= members[i]
    else:
        while uncovered:
            _, i = min((weights[i] / len(s & uncovered), i)
                       for i, s in enumerate(members) if s & uncovered)
            chosen.append(i)
            uncovered -= members[i]
    return np.array(chosen, dtype=int)
