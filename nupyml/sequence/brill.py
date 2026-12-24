"""Transformation-based tagger (Brill, 1995).

An initial tagger labels each token. An ordered list of rules then corrects
the labels: "change label a to label b when the conditions hold". The learner
takes the rule that removes the most errors on the training tokens, applies it
and repeats.

Brill, E. (1995). Transformation-based error-driven learning and natural
language processing. Computational Linguistics 21(4).
"""
import numpy as np

from ..base import BaseEstimator, check_is_fitted, clone
from ._base import refuse_empty_sentences, token_weights


def _t(*offsets):
    return ("tag", offsets)


def _w(*offsets):
    return ("word", offsets)


# The 24 templates that NLTK calls ``brill24``, after Brill (1995).
_DEFAULT = (
    (_t(-1),), (_t(1),), (_t(-2),), (_t(2),), (_t(-2, -1),), (_t(1, 2),),
    (_t(-3, -2, -1),), (_t(1, 2, 3),), (_t(-1), _t(1)), (_t(-2), _t(-1)),
    (_t(1), _t(2)), (_w(-1),), (_w(1),), (_w(-2),), (_w(2),), (_w(-2, -1),),
    (_w(1, 2),), (_w(-1, 0),), (_w(0, 1),), (_w(0),), (_w(-1), _t(-1)),
    (_w(1), _t(1)), (_w(0), _w(-1), _t(-1)), (_w(0), _w(1), _t(1)),
)


def default_templates(word_slot=0):
    """The templates that ``templates=None`` gives, in order."""
    return tuple(tuple((word_slot if f == "word" else f, offsets)
                       for f, offsets in template) for template in _DEFAULT)


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_templates(templates):
    checked = []
    for template in templates:
        conditions = []
        for feature, offsets in template:
            offsets = (offsets,) if _is_int(offsets) else tuple(offsets)
            if not (feature == "tag" if isinstance(feature, str)
                    else _is_int(feature) and feature >= 0):
                raise ValueError('a feature is "tag" or a slot number, '
                                 f"got {feature!r}")
            if not offsets or not all(_is_int(o) for o in offsets):
                raise ValueError("offsets are one int or a tuple of ints, "
                                 f"got {offsets!r}")
            conditions.append((feature if isinstance(feature, str) else int(feature),
                               tuple(sorted({int(o) for o in offsets}))))
        if not conditions:
            raise ValueError("a template needs one condition or more")
        checked.append(tuple(conditions))
    if not checked:
        raise ValueError("templates is empty")
    return checked


def _sentences(X, n_slots=None):
    """``(ids (N, n_slots), lengths)`` of a list of int id matrices."""
    for s in X:
        if s.ndim != 2 or not np.issubdtype(s.dtype, np.integer):
            raise TypeError("BrillTagger takes sentences of int id rows only")
        n_slots = s.shape[1] if n_slots is None else n_slots
        if s.shape[1] != n_slots:
            raise ValueError(f"expected {n_slots} slots, got {s.shape[1]}")
    lengths = np.array([len(s) for s in X], dtype=np.intp)
    return np.concatenate(X).astype(np.int64), lengths


def _bounds(lengths):
    """First and one-past-last token of the sentence of each token."""
    end = np.cumsum(lengths)
    return np.repeat(end - lengths, lengths), np.repeat(end, lengths)


def _values(column, positions, offsets, start, end):
    """``(len(positions), len(offsets))`` values around each position, -1 outside."""
    at = positions[:, None] + np.array(offsets)
    inside = (at >= start[positions, None]) & (at < end[positions, None])
    return np.where(inside, column[np.where(inside, at, 0)], -1)


def _ranges(low, high):
    """The integers of all ``[low[i], high[i])``, and the ``i`` of each."""
    size = high - low
    owner = np.repeat(np.arange(len(low)), size)
    return np.arange(size.sum()) + np.repeat(low - np.cumsum(size) + size, size), owner


class _Counts:
    """A sorted int64 key column with integer count columns that grows."""

    def __init__(self, n_columns):
        self.keys = np.empty(0, np.int64)
        self.columns = [np.empty(0, np.int64) for _ in range(n_columns)]

    def find(self, keys):
        """Index of each key, and whether it is present."""
        at = np.searchsorted(self.keys, keys)
        found = at < len(self.keys)
        found[found] = self.keys[at[found]] == keys[found]
        return at, found

    def insert(self, keys, *values):
        """Add new keys (sorted, not yet present) with their column values."""
        at = np.searchsorted(self.keys, keys)
        self.keys = np.insert(self.keys, at, keys)
        self.columns = [np.insert(c, at, v) for c, v in zip(self.columns, values)]


class _Template:
    """The counts of all candidate rules of one template.

    A context is ``(from, value of each condition)``; a rule is a context and
    the new label. ``context`` holds, for each context, the weight of the
    tokens that have the label ``from`` correctly. ``rule`` holds, for each
    rule with a token to fix, the fixed weight and a copy of the broken weight.
    """

    def __init__(self, conditions, codes, n_labels):
        self.conditions = conditions
        self.codes = codes
        self.n_labels = n_labels
        self.base = [n_labels if f == "tag" else max(len(codes[f][0]), 1)
                     for f, _ in conditions]
        size = n_labels ** 2
        for base in self.base:
            size *= base
        if size >= 2 ** 62:
            raise ValueError("a template has too many value combinations for int64 "
                             "keys; use fewer word conditions in one template")
        self.context = _Counts(1)
        self.rule = _Counts(2)
        self.best = None

    def keys(self, positions, tags, start, end):
        """Context keys of all sites at ``positions`` and the row of each."""
        key = tags[positions][:, None]
        valid = np.ones_like(key, dtype=bool)
        for (feature, offsets), base in zip(self.conditions, self.base):
            column = tags if feature == "tag" else self.codes[feature][1]
            values = _values(column, positions, offsets, start, end)
            if len(offsets) > 1:
                values.sort(axis=1)
                values[:, 1:][values[:, 1:] == values[:, :-1]] = -1
            width = key.shape[1] * len(offsets)
            key = (key[:, :, None] * base + values[:, None, :]).reshape(len(positions), width)
            valid = (valid[:, :, None] & (values[:, None, :] >= 0)
                     ).reshape(len(positions), width)
        rows = np.broadcast_to(np.arange(len(positions))[:, None], key.shape)
        return key[valid], rows[valid]

    def count(self, positions, tags, gold, weight, start, end, sign):
        """Add (``sign`` 1) or remove (-1) the sites of ``positions``."""
        self.best = None
        right = tags[positions] == gold[positions]
        K = self.n_labels

        correct = positions[right]
        keys, rows = self.keys(correct, tags, start, end)
        keys, inverse = np.unique(keys, return_inverse=True)
        delta = sign * np.bincount(inverse, weight[correct][rows], len(keys)).astype(np.int64)
        at, found = self.context.find(keys)
        self.context.columns[0][at[found]] += delta[found]
        self.context.insert(keys[~found], delta[~found])
        # The rules of one context are next to each other in the sorted keys.
        at, owner = _ranges(np.searchsorted(self.rule.keys, keys * K),
                            np.searchsorted(self.rule.keys, keys * K + K))
        self.rule.columns[1][at] += delta[owner]

        wrong = positions[~right]
        keys, rows = self.keys(wrong, tags, start, end)
        keys, inverse = np.unique(keys * K + gold[wrong][rows], return_inverse=True)
        delta = sign * np.bincount(inverse, weight[wrong][rows], len(keys)).astype(np.int64)
        at, found = self.rule.find(keys)
        self.rule.columns[0][at[found]] += delta[found]
        new = keys[~found]
        at, known = self.context.find(new // K)
        broken = np.zeros(len(new), np.int64)
        broken[known] = self.context.columns[0][at[known]]
        self.rule.insert(new, delta[~found], broken)

    def find_best(self, min_accuracy):
        """``(gain, key)`` of the best rule; the first key wins a tie."""
        if self.best is None:
            fix, broken = self.rule.columns
            gain = fix - broken
            if min_accuracy is not None:
                gain = np.where(fix / np.maximum(fix + broken, 1) >= min_accuracy, gain, 0)
            self.best = 0, 0
            if len(gain):
                at = int(np.argmax(gain))
                self.best = int(gain[at]), int(self.rule.keys[at])
        return self.best

    def decode(self, key):
        """``(from, to, conditions)`` of a rule key."""
        key, to = divmod(key, self.n_labels)
        conditions = []
        for (feature, offsets), base in zip(self.conditions[::-1], self.base[::-1]):
            key, value = divmod(key, base)
            if feature != "tag":
                value = int(self.codes[feature][0][value])
            conditions.append((feature, offsets, value))
        return key, to, tuple(conditions[::-1])


class _Padded:
    """Tokens with -1 before and after each sentence, so a rule needs no bounds.

    ``at[i]`` is the place of token ``i``. A -1 matches no label and no value,
    and an offset longer than every sentence never matches.
    """

    def __init__(self, rules_or_templates, ids, tags, lengths, slots):
        longest = int(lengths.max(initial=0))
        widest = max((abs(o) for conditions in rules_or_templates
                      for c in conditions for o in c[1]), default=0)
        self.reach = min(widest, longest)
        self.at = (np.arange(len(tags))
                   + self.reach * (1 + np.repeat(np.arange(len(lengths)), lengths)))
        size = len(tags) + self.reach * (len(lengths) + 1)

        def pad(column):
            out = np.full(size, -1, dtype=np.int64)
            out[self.at] = column
            return out

        self.tags = pad(tags)
        self.columns = {slot: pad(ids[:, slot]) for slot in slots}
        # The labels and ids that the tokens have: most rules need one that is absent.
        self.present = {slot: set(ids[:, slot].tolist()) for slot in slots}
        self.present["tag"] = set(tags.tolist())

    def apply(self, source, target, conditions):
        """Apply one rule; returns the places that changed."""
        if (source not in self.present["tag"]
                or any(value not in self.present[f] for f, _, value in conditions)):
            return np.empty(0, np.intp)
        sites = np.flatnonzero(self.tags == source)
        for feature, offsets, value in conditions:
            column = self.tags if feature == "tag" else self.columns[feature]
            hit = np.zeros(len(sites), dtype=bool)
            for offset in offsets:
                if abs(offset) <= self.reach:
                    hit |= column[sites + offset] == value
            sites = sites[hit]
        self.tags[sites] = target
        if len(sites):
            self.present["tag"].add(target)
        return sites


def _slots(rules_or_templates):
    return {c[0] for conditions in rules_or_templates for c in conditions} - {"tag"}


def _learn(ids, gold, weight, lengths, tags, templates, n_labels, max_rules,
           min_gain, min_accuracy):
    """Greedy rule list; ``tags`` (the initial labels) is changed in place."""
    # Integer counts on a power-of-two scale: sums are exact in any order.
    scale = 2.0 ** (52 - int(np.frexp(weight.sum())[1]))
    weight = np.rint(weight * scale)
    start, end = _bounds(lengths)

    slots = _slots(templates)
    padded = _Padded(templates, ids, tags, lengths, slots)
    codes = {}
    for feature in slots:
        column = ids[:, feature]
        values = np.unique(column[column >= 0])
        coded = np.where(column >= 0, np.searchsorted(values, column), -1)
        codes[feature] = values, coded
    states = [_Template(t, codes, n_labels) for t in templates]
    everywhere = np.arange(len(gold))
    for state in states:
        state.count(everywhere, tags, gold, weight, start, end, 1)

    rules = []
    while len(rules) < max_rules:
        best_gain, best_key, best_state = 0, None, None
        for state in states:
            gain, key = state.find_best(min_accuracy)
            if gain > best_gain:
                best_gain, best_key, best_state = gain, key, state
        if best_state is None or best_gain / scale < min_gain * (1 - 1e-8):
            break
        source, to, conditions = best_state.decode(best_key)
        changed = np.searchsorted(padded.at, padded.apply(source, to, conditions))

        affected = []
        for state in states:
            reach = {0}.union(*(offsets for f, offsets in state.conditions if f == "tag"))
            at = changed[:, None] - np.array(sorted(reach))
            inside = (at >= start[changed, None]) & (at < end[changed, None])
            affected.append(np.unique(at[inside]))
        for state, positions in zip(states, affected):
            state.count(positions, tags, gold, weight, start, end, -1)
        tags[changed] = to
        for state, positions in zip(states, affected):
            state.count(positions, tags, gold, weight, start, end, 1)
        rules.append((source, to, conditions, float(best_gain / scale)))
    return rules


def _lexicon(words, labels, weight, n_labels, word_slot):
    """The level and default label of the most frequent label of each word id."""
    known = words >= 0
    values, inverse = np.unique(words[known], return_inverse=True)
    counts = np.bincount(inverse * n_labels + labels[known], weight[known],
                         len(values) * n_labels).reshape(len(values), n_labels)
    seen = counts.sum(axis=1) > 0
    default = int(np.bincount(labels, weight, n_labels).argmax())
    level = {"slot": word_slot, "n_prev": 0, "keys": values[seen][:, None],
             "labels": counts[seen].argmax(axis=1)}
    return [level], default


def _lookup_tags(chain, default, n_labels, ids, lengths):
    """Initial labels of a backoff chain of lookup tables.

    Each level maps ``(id in its slot, the n_prev labels before the token)``
    to a label. The first level that has the key wins; ``default`` is for the
    other tokens. The labels before a token are those of the whole chain, so
    levels with ``n_prev`` above 0 run from left to right.
    """
    base = n_labels + 1
    tables = []
    for level in chain[::-1]:
        keys = level["keys"]
        code = keys[:, 0].copy()
        for column in range(1, keys.shape[1]):
            code = code * base + keys[:, column] + 1
        if len(code):
            order = np.argsort(code)
            tables.append((level["slot"], level["n_prev"], code[order],
                           level["labels"][order]))
    tags = np.full(len(ids), default, dtype=np.int64)

    def apply(table, positions, t):
        slot, n_prev, code, labels = table
        first = ids[positions, slot]
        query = first
        # The key row is (id, t-n_prev, ..., t-1) with -1 before the start.
        for back in range(n_prev, 0, -1):
            query = query * base + (tags[positions - back] + 1 if t >= back else 0)
        at = np.minimum(np.searchsorted(code, query), len(code) - 1)
        hit = (first >= 0) & (code[at] == query)
        tags[positions[hit]] = labels[at[hit]]

    if all(n_prev == 0 for _, n_prev, _, _ in tables):
        for table in tables:
            apply(table, np.arange(len(ids)), 0)
        return tags

    starts = np.cumsum(lengths) - lengths
    longest = np.argsort(-lengths, kind="stable")
    for t in range(int(lengths.max())):
        positions = starts[longest[:np.count_nonzero(lengths > t)]] + t
        for table in tables:
            apply(table, positions, t)
    return tags


class BrillTagger(BaseEstimator):
    """Transformation-based tagger over id rows (the id form of the input only).

    **Initial labels.** ``base=None`` gives each word id (column ``word_slot``)
    its most frequent label, and every other word the most frequent label of
    all tokens. A tie takes the lowest label. ``base`` can also be any sequence
    tagger; ``fit`` trains a clone of it.

    A base that is fitted on the tokens that the rules learn from makes few
    errors there, so the rules cannot see the errors that it makes on new text.
    With ``cv`` of 2 or more, the rules learn from out-of-fold labels: sentence
    ``i`` is in fold ``i % cv``, and a clone fitted on the other folds tags it.
    The final base is fitted on all sentences.

    **Templates.** A template is a tuple of conditions ``(feature, offsets)``.
    ``feature`` is ``"tag"`` or a slot number; ``offsets`` is one offset or a
    tuple of offsets. A condition with several offsets holds when it holds at
    one of them or more. ``templates=None`` gives ``default_templates()``.

    **Rules.** A rule applies to all its sites at once: the conditions are read
    before the rule changes a label. A position outside the sentence and an id
    of -1 never match. These are the semantics of NLTK's ``BrillTagger``.

    **Learning.** Each step takes the rule with the largest gain: the weight of
    the errors that it fixes minus the weight of the errors that it makes. A
    tie takes the first template, then the lowest old label, the lowest
    condition values and the lowest new label. Learning stops after
    ``max_rules`` rules or when no rule has a gain of ``min_gain``. With
    ``min_accuracy``, a rule needs ``fixed / (fixed + broken)`` of that value.
    The learner rounds each weight to a step of at most one part in 1e15 of the
    sum of the weights. A gain within one part in 1e8 of ``min_gain`` counts as
    ``min_gain``.

    ``rules_`` is a list of ``(from, to, conditions, gain)``; a condition is
    ``(feature, offsets, value)``. ``chain_`` and ``default_label_`` hold the
    initial tagger of ``base=None``, and ``base_`` holds a fitted ``base``.
    """

    _estimator_tags = {"input": "sequence"}

    def __init__(self, base=None, templates=None, max_rules=200, min_gain=2,
                 min_accuracy=None, cv=None, word_slot=0, n_labels=None):
        self.base = base
        self.templates = templates
        self.max_rules = max_rules
        self.min_gain = min_gain
        self.min_accuracy = min_accuracy
        self.cv = cv
        self.word_slot = word_slot
        self.n_labels = n_labels

    def fit(self, X, y, sample_weight=None):
        ids, lengths = _sentences(X)
        refuse_empty_sentences(lengths)
        n_slots = ids.shape[1]
        if not (_is_int(self.word_slot) and 0 <= self.word_slot < n_slots):
            raise ValueError("word_slot must be in [0, n_slots)")
        if len(X) != len(y) or any(len(a) != len(b) for a, b in zip(X, y)):
            raise ValueError("X and y must have one label for each token")
        gold = np.concatenate(y).astype(np.int64)
        weight = token_weights(sample_weight, len(gold))
        n_labels = self.n_labels or int(gold.max()) + 1
        if gold.min() < 0 or gold.max() >= n_labels:
            raise ValueError("labels must be in [0, n_labels)")
        templates = _check_templates(default_templates(int(self.word_slot))
                                     if self.templates is None else self.templates)
        if any(f != "tag" and f >= n_slots for t in templates for f, _ in t):
            raise ValueError(f"a template reads a slot that X ({n_slots} slots) does not have")
        if self.cv is not None and not (_is_int(self.cv) and 2 <= self.cv <= len(X)):
            raise ValueError("cv must be an int from 2 to the number of sentences")

        def initial_model(sentences):
            chosen = [X[i] for i in sentences]
            labels = [y[i] for i in sentences]
            weights = None if sample_weight is None else [sample_weight[i] for i in sentences]
            if self.base is not None:
                return clone(self.base).fit(chosen, labels, sample_weight=weights)
            words = np.concatenate(chosen)[:, self.word_slot].astype(np.int64)
            labels = np.concatenate(labels).astype(np.int64)
            return _lexicon(words, labels, token_weights(weights, len(words)),
                            n_labels, int(self.word_slot))

        def tag_with(model, sentences):
            chosen = [X[i] for i in sentences]
            if self.base is not None:
                return np.concatenate(model.predict(chosen)).astype(np.int64)
            return _lookup_tags(*model, n_labels, *_sentences(chosen))

        everything = np.arange(len(X))
        model = initial_model(everything)
        if self.cv is None:
            tags = tag_with(model, everything)
        else:
            tags = np.empty(len(gold), np.int64)
            first = np.cumsum(lengths) - lengths
            for fold in range(self.cv):
                held = everything[fold::self.cv]
                others = everything[everything % self.cv != fold]
                at, _ = _ranges(first[held], first[held] + lengths[held])
                tags[at] = tag_with(initial_model(others), held)

        # A base with its own n_labels can give a label that y never has.
        n_labels = max(n_labels, int(tags.max()) + 1)
        self.rules_ = _learn(ids, gold, weight, lengths, tags, templates, n_labels,
                             self.max_rules, self.min_gain, self.min_accuracy)
        self.n_labels_ = n_labels
        self.n_slots_ = n_slots
        if self.base is None:
            self.base_ = None
            self.chain_, self.default_label_ = model
        else:
            self.base_ = model
            self.chain_, self.default_label_ = [], 0
        return self

    def predict(self, X):
        """Labels of each token: a list of int arrays, one per sentence."""
        check_is_fitted(self, "rules_")
        if not len(X):
            return []
        ids, lengths = _sentences(X, self.n_slots_)
        if self.base_ is None:
            tags = _lookup_tags(self.chain_, self.default_label_, self.n_labels_,
                                ids, lengths)
        else:
            tags = np.concatenate(self.base_.predict(X)).astype(np.int64)
        conditions = [rule[2] for rule in self.rules_]
        padded = _Padded(conditions, ids, tags, lengths, _slots(conditions))
        for source, target, parts, _ in self.rules_:
            padded.apply(source, target, parts)
        return np.split(padded.tags[padded.at], np.cumsum(lengths)[:-1])

    def score(self, X, y):
        """Token accuracy."""
        predicted = np.concatenate(self.predict(X))
        return float(np.mean(predicted == np.concatenate(y)))

    def format_rules(self, labels=None, values=None):
        """The rules as text, one line for each rule, in the order of use.

        ``labels`` gives the name of each label. ``values`` maps a slot number
        to the names of its ids (a list, or a dict from id to name).
        """
        check_is_fitted(self, "rules_")

        def name(names, i):
            return str(i) if names is None else str(names[i])

        lines = []
        for number, (source, to, conditions, gain) in enumerate(self.rules_, 1):
            parts = []
            for feature, offsets, value in conditions:
                where = ",".join(f"{o:+d}" if o else "0" for o in offsets)
                if feature == "tag":
                    parts.append(f"tag[{where}]={name(labels, value)}")
                else:
                    what = "word" if feature == self.word_slot else f"slot{feature}"
                    parts.append(f"{what}[{where}]="
                                 f"{name((values or {}).get(feature), value)}")
            when = " and ".join(parts) or "always"
            gain = "" if gain is None else f"  (gain {gain:g})"
            lines.append(f"{number:3d}. {name(labels, source)} -> "
                         f"{name(labels, to)} if {when}{gain}")
        return "\n".join(lines)


__all__ = ["BrillTagger", "default_templates"]
