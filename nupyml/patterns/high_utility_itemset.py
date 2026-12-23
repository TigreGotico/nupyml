"""High-utility itemset mining: find itemsets that are PROFITABLE, not just frequent."""
import sys
from numbers import Rational

import numpy as np


def high_utility_itemsets(transactions, external_utility, min_utility):
    """Mine itemsets by total UTILITY, where frequency misses the point (Liu et al., 2005).

    Frequent-itemset mining counts occurrences, but "bread" sells far more often than
    "caviar" while earning less. High-utility mining scores an itemset by total VALUE --
    quantity times per-item profit, summed over the transactions containing it -- so it
    surfaces the profitable combinations a support threshold would drown out.

    Utility has no downward closure: a set can out-earn each of its subsets, so a set
    with a low utility does not end the search. The TRANSACTION-WEIGHTED UTILITY does
    close downward. It is the total value of the transactions that contain the set (only
    the items with a profit count), which bounds the utility of the set and of all its
    supersets. The search grows each set by one later item and stops a branch when this
    bound is below ``min_utility``.

    ``transactions`` map item -> quantity; ``external_utility`` maps item -> unit profit,
    and an item that is not in it has profit 0. Returns ``(itemset, utility)`` pairs for
    each itemset that at least one transaction holds and whose total utility reaches
    ``min_utility``, the largest utility first.
    A float or Decimal total below ``min_utility`` by a relative 1e-9 or less reaches it,
    because of the rounding of a sum. Integers and fractions are compared exactly.
    A float16 or float32 ``min_utility`` gets no such slack.
    A ``min_utility`` of NaN raises ``ValueError``.
    """
    if min_utility != min_utility:
        raise ValueError("min_utility must not be NaN")
    # abs() of the smallest value of a numpy integer type overflows in that type
    if isinstance(min_utility, np.integer):
        min_utility = min_utility.item()
    rows = [{it: q * external_utility.get(it, 0) for it, q in t.items()}
            for t in transactions]
    row_bound = [sum(max(u, 0) for u in row.values()) for row in rows]
    items = sorted({it for row in rows for it in row})
    results = []
    # 0.7 + 0.7 + 0.7 is 2.0999999999999996: the slack lets it reach 2.1
    exact = all(isinstance(u, Rational) for row in rows for u in row.values())
    # inf - inf is NaN, which prunes nothing, an int above the float range cannot be
    # divided into a float, and a float16 or float32 cannot hold the slack (10 ** 9
    # overflows a float16): these limits stay as they are
    unlowered = (exact or min_utility == float("inf")
                 or isinstance(min_utility, (np.float16, np.float32))
                 or isinstance(min_utility, int) and abs(min_utility) > sys.float_info.max)
    limit = min_utility if unlowered else min_utility - abs(min_utility) / 10 ** 9

    def grow(itemset, start, partial):
        """``partial`` maps each row that holds ``itemset`` to the utility there."""
        for k in range(start, len(items)):
            it = items[k]
            held = {i: u + rows[i][it] for i, u in partial.items() if it in rows[i]}
            # no transaction holds it, so none holds a larger set
            if not held or sum(row_bound[i] for i in held) < limit:
                continue
            larger = itemset + (it,)
            utility = sum(held.values())
            if utility >= limit:
                results.append((larger, utility))
            grow(larger, k + 1, held)

    grow((), 0, dict.fromkeys(range(len(rows)), 0))
    return sorted(results, key=lambda r: (-r[1], len(r[0]), r[0]))


__all__ = ["high_utility_itemsets"]
