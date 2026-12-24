"""RuleGrowth: sequential rules that are common to many sequences."""
import math
from collections.abc import Iterable

from ._support import SLACK, min_count


def rulegrowth(sequences, min_support=0.5, min_confidence=0.5,
               max_antecedent=None, max_consequent=None):
    """Mine sequential rules "after all of A comes all of B".

    Fournier-Viger, Nkambou and Tseng (2011), "RuleGrowth: mining sequential
    rules common to several sequences by pattern-growth".

    Use it on many ordered logs (days, sessions, customers) to learn what tends
    to follow what. A rule ``A => B`` holds in a sequence when there is a point
    with every item of A at or before it and every item of B after it. The
    order inside A, and inside B, is free. ``prefixspan`` instead finds ordered
    patterns and gives no confidence.

    Each element of a sequence is one item, or a ``set``, ``frozenset`` or
    ``list`` of items that happen at the same time. Any other hashable value,
    a tuple included, is one item. ``support`` is the fraction of sequences
    where the rule holds. ``confidence`` is the number of those sequences over
    the number of sequences that contain every item of A, at any position.
    Both thresholds are inclusive, and ``min_support`` must be above 0.
    ``max_antecedent`` and ``max_consequent`` limit the number of items on each side.

    A rule grows one item at a time. An expansion of the right side can come
    before one of the left side, never after it, and a side takes only items
    that are later than its own in a fixed item order, so each rule is built
    once. Support can only fall as a rule grows, which prunes the search.
    Confidence can rise with a longer A, so it prunes nothing. The item order
    is that of first appearance (the paper uses the lexical order), and the
    rules of one item on each side come from the same expansion step as the
    larger rules (the paper loops over all pairs of items).

    Returns a list of dicts with ``antecedent`` and ``consequent`` (frozensets),
    ``support`` and ``confidence``, the most confident first.
    """
    if not 0 < min_support <= 1 + SLACK:
        raise ValueError(
            f"min_support is a fraction of the rows, in (0, 1], got {min_support!r}; "
            "for a count of rows, give count / number_of_rows")
    if not 0 <= min_confidence <= 1:
        raise ValueError(
            f"min_confidence must be in [0, 1], got {min_confidence!r}")
    for name, limit in (("max_antecedent", max_antecedent),
                        ("max_consequent", max_consequent)):
        if limit is not None and not limit >= 1:
            raise ValueError(f"{name} must be None or at least 1, got {limit!r}")
    max_antecedent = max_antecedent or math.inf
    max_consequent = max_consequent or math.inf

    labels, spans = _index(sequences)
    n = len(spans)
    sids_of = [set() for _ in labels]
    for sid, span in enumerate(spans):
        for item in span:
            sids_of[item].add(sid)

    min_rows = min_count(min_support, n)

    def frequent(count):
        return count >= min_rows

    rules = []

    def grow(left, right, left_sids, cuts, may_grow_right):
        # cuts[sid] = (done, start) for each sequence where the rule holds:
        # done is where the left side is complete, start is the latest point
        # from which the whole right side still follows, and done < start.
        # A left expansion keeps done as it is: only a right expansion reads
        # it, and none comes after a left one.
        if right:
            confidence = len(cuts) / len(left_sids)
            if confidence >= min_confidence:
                rules.append((left, right, len(cuts), confidence))
            if len(left) < max_antecedent:
                found = {}
                for sid, (done, start) in cuts.items():
                    for item, (first, _) in spans[sid].items():
                        if item > left[-1] and first < start and item not in right:
                            found.setdefault(item, {})[sid] = (done, start)
                for item, new_cuts in found.items():
                    if frequent(len(new_cuts)):
                        grow(left + (item,), right, left_sids & sids_of[item],
                             new_cuts, False)
        if may_grow_right and len(right) < max_consequent:
            last_right = right[-1] if right else -1
            found = {}
            for sid, (done, start) in cuts.items():
                for item, (_, last) in spans[sid].items():
                    if item > last_right and last > done and item not in left:
                        found.setdefault(item, {})[sid] = (done, min(start, last))
            for item, new_cuts in found.items():
                if frequent(len(new_cuts)):
                    grow(left, right + (item,), left_sids, new_cuts, True)

    for item, sids in enumerate(sids_of):
        if frequent(len(sids)):
            seed = {sid: (spans[sid][item][0], math.inf) for sid in sids}
            grow((item,), (), sids, seed, True)

    rules.sort(key=lambda r: (-r[3], -r[2], len(r[0]) + len(r[1]), r[0], r[1]))
    return [{"antecedent": frozenset(labels[i] for i in left),
             "consequent": frozenset(labels[i] for i in right),
             "support": count / n, "confidence": confidence}
            for left, right, count, confidence in rules]


def _index(sequences):
    """Number the items, and give each sequence ``{item: (first, last)}``."""
    ids = {}
    spans = []
    for sequence in sequences:
        unordered = isinstance(sequence, (set, frozenset, dict))
        if unordered or not isinstance(sequence, Iterable):
            raise ValueError(
                f"each sequence must be an ordered collection, got {sequence!r}")
        span = {}
        for position, element in enumerate(sequence):
            # sorted so that the item numbers do not change with the hash seed
            if isinstance(element, (set, frozenset)):
                element = sorted(element, key=repr)
            for item in element if isinstance(element, list) else (element,):
                try:
                    hash(item)
                except TypeError:
                    raise ValueError(f"items must be hashable, got {item!r}") from None
                if item != item:
                    raise ValueError("items must not be NaN")
                number = ids.setdefault(item, len(ids))
                first = span[number][0] if number in span else position
                span[number] = (first, position)
        spans.append(span)
    if not spans:
        raise ValueError("sequences must hold at least one sequence")
    return list(ids), spans


__all__ = ["rulegrowth"]
