"""High-utility itemset mining: find itemsets that are PROFITABLE, not just frequent."""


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
    each itemset whose total utility reaches ``min_utility``, the largest utility first.
    """
    rows = [{it: q * external_utility.get(it, 0) for it, q in t.items()}
            for t in transactions]
    row_bound = [sum(max(u, 0) for u in row.values()) for row in rows]
    items = sorted({it for row in rows for it in row})
    results = []

    def grow(itemset, start, partial):
        """``partial`` maps each row that holds ``itemset`` to the utility there."""
        for k in range(start, len(items)):
            it = items[k]
            held = {i: u + rows[i][it] for i, u in partial.items() if it in rows[i]}
            # the slack keeps a set whose utility equals the bound up to rounding
            if sum(row_bound[i] for i in held) * (1 + 1e-9) < min_utility:
                continue
            larger = itemset + (it,)
            utility = sum(held.values())
            if utility >= min_utility:
                results.append((larger, utility))
            grow(larger, k + 1, held)

    grow((), 0, dict.fromkeys(range(len(rows)), 0))
    return sorted(results, key=lambda r: (-r[1], len(r[0]), r[0]))


__all__ = ["high_utility_itemsets"]
