"""Move models between NLTK and nupyml, with no import of NLTK.

The exchange form is the JSON that NLTK's ``JSONTaggedEncoder`` writes: each
object is ``{"!<its class>": state}``. nupyml reads and writes that JSON as
plain data. NLTK words and tags are strings and nupyml takes int ids, so a
converted tagger comes with a vocabulary and a list of label names.
"""
import ast
import json
import os
from dataclasses import dataclass

import numpy as np

from ..base import check_is_fitted
from ..sequence import BrillTagger

_BRILL = "!nltk.tag.BrillTagger"
_RULE = "!nltk.tbl.Rule"
_WORD = "!nltk.tag.brill.Word"
_POS = "!nltk.tag.brill.Pos"
_SEQUENTIAL = "!nltk.tag.sequential."
_NGRAMS = ("UnigramTagger", "BigramTagger", "TrigramTagger")
_AFFIX_SLOT = 1


@dataclass
class NltkVocabulary:
    """The ids of the strings of a converted NLTK tagger.

    ``words`` maps a word to its id in slot 0. ``affixes`` maps a suffix (a
    prefix if ``affix_length`` is positive) to its id in slot 1, for a tagger
    with an ``AffixTagger``; it is None without one. A word of less than
    ``min_word_length`` characters has no affix.
    """

    words: dict
    affixes: dict = None
    affix_length: int = -3
    min_word_length: int = 5

    def encode(self, sentences):
        """Lists of words as the id matrices that the tagger takes."""
        out = []
        for sentence in sentences:
            columns = [[self.words.get(word, -1) for word in sentence]]
            if self.affixes is not None:
                n = self.affix_length
                columns.append(
                    [self.affixes.get(w[:n] if n > 0 else w[n:], -1)
                     if len(w) >= self.min_word_length else -1 for w in sentence])
            out.append(np.array(columns, dtype=np.int64).T)
        return out


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_strings(values):
    return all(type(v) is str for v in values)


def _live(obj):
    """The JSON state of one object of a live NLTK tagger."""
    name = type(obj).__name__
    _require(type(obj).__module__.split(".")[0] == "nltk" and hasattr(obj, "json_tag"),
             f"cannot convert {name}: it is not a class that NLTK writes as JSON")
    return {"!" + obj.json_tag: obj.encode_json_obj()}


def _node(value):
    """``(class, state)`` of one tagged object."""
    _require(isinstance(value, dict) and len(value) == 1,
             "expected an object of the form {\"!class\": state}")
    return next(iter(value.items()))


def _read(source):
    """``(class, state)`` of the top object of any accepted ``source``.

    This is the one place that reads input: it parses data and calls only the
    ``encode_json_obj`` of objects whose class is in the ``nltk`` package.
    """
    try:
        if isinstance(source, os.PathLike):
            with open(source, "rb") as handle:
                source = handle.read()
        if not isinstance(source, (str, bytes, dict)):
            source = json.dumps(source, default=_live)
        if isinstance(source, (str, bytes)):
            source = json.loads(source)
    except RecursionError:
        raise ValueError("the JSON is nested too deeply") from None
    return _node(source)


def _state(value, size, name):
    _require(isinstance(value, list) and len(value) == size,
             f"{name}: the state must be a list of {size} items")
    return value


def _ngram_key(text, n, name):
    """``(tags before, word)`` of one key of an n-gram table.

    A ``UnigramTagger`` keys on the word; every other n-gram class, also with
    ``n=1``, keys on the pair.
    """
    try:
        key = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        key = None
    if name != "UnigramTagger":
        ok = (isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], tuple)
              and len(key[0]) < n and _is_strings(key[0]))
        history, key = key if ok else ((), None)
    else:
        history = ()
    _require(type(key) is str, f"{name}: bad table key {text[:80]!r}")
    return history, key


def _chain(value):
    """The levels of a backoff chain and its default tag."""
    levels = []
    while value is not None:
        tag, state = _node(value)
        name = tag.removeprefix(_SEQUENTIAL)
        _require(tag.startswith(_SEQUENTIAL) and
                 name in (*_NGRAMS, "NgramTagger", "AffixTagger", "DefaultTagger"),
                 f"cannot convert the initial tagger {tag.lstrip('!')[:80]}; "
                 "Default, Unigram, Bigram, Trigram, Ngram (n up to 3) and Affix "
                 "taggers convert")
        if name == "DefaultTagger":
            _require(type(state) is str, "DefaultTagger: the tag must be a string")
            return levels, state
        if name == "AffixTagger":
            length, minimum, table, value = _state(state, 4, name)
            _require(type(length) is int and type(minimum) is int,
                     "AffixTagger: the lengths must be ints")
            _require(all(level["n"] for level in levels),
                     "cannot convert a chain with more than one AffixTagger")
        elif name == "NgramTagger":
            n, table, value = _state(state, 3, name)
            _require(type(n) is int and 1 <= n <= 3, "NgramTagger: n must be 1, 2 or 3")
        else:
            table, value = _state(state, 2, name)
            n = _NGRAMS.index(name) + 1
        _require(isinstance(table, dict) and _is_strings(table.values()),
                 f"{name}: the table must map strings to tags")
        if name == "AffixTagger":
            levels.append({"n": 0, "length": length, "minimum": minimum, "table": table})
        else:
            levels.append({"n": n, "table": {_ngram_key(k, n, name): v
                                             for k, v in table.items()}})
    raise ValueError("cannot convert a chain with no DefaultTagger at its end: NLTK "
                     "gives no tag to a token that no tagger knows")


def _rule(value):
    """``(from tag, to tag, [(is word, offsets, value)])`` of one NLTK rule."""
    tag, state = _node(value)
    _require(tag == _RULE, f"cannot convert the rule class {tag.lstrip('!')[:80]}")
    _require(isinstance(state, dict) and type(state.get("original")) is str
             and type(state.get("replacement")) is str
             and isinstance(state.get("conditions"), list),
             "a rule needs the strings original and replacement and a list conditions")
    conditions = []
    for pair in state["conditions"]:
        feature, wanted = _state(pair, 2, "rule condition")
        kind, offsets = _node(feature)
        _require(kind in (_WORD, _POS),
                 f"cannot convert the feature {kind.lstrip('!')[:80]}; "
                 "only Word and Pos convert")
        _require(isinstance(offsets, list) and offsets
                 and all(type(o) is int and abs(o) < 2 ** 31 for o in offsets),
                 "a feature needs a list of one int offset or more")
        _require(type(wanted) is str, "a condition value must be a string")
        conditions.append((kind == _WORD, tuple(sorted(set(offsets))), wanted))
    return state["original"], state["replacement"], conditions


def from_nltk(source):
    """``(tagger, vocabulary, labels)`` of an NLTK ``BrillTagger``.

    ``source`` is a live NLTK tagger, the JSON text that NLTK writes (``str`` or
    ``bytes``), its parsed ``dict``, or a path object of a JSON file. The data
    is only read: nothing in it is imported or called. A part that nupyml
    cannot hold raises ``ValueError``.

    ``vocabulary`` is an ``NltkVocabulary`` and ``labels`` the list of tag
    names, so ``labels[i]`` for the labels ``i`` of
    ``tagger.predict(vocabulary.encode(sentences))`` gives the NLTK tags.
    """
    tag, state = _read(source)
    _require(tag == _BRILL, f"expected an nltk BrillTagger, got {tag.lstrip('!')[:80]}")
    initial, rules, stats = _state(state, 3, "BrillTagger")
    _require(isinstance(rules, list), "BrillTagger: the rules must be a list")
    levels, default = _chain(initial)
    rules = [_rule(r) for r in rules]

    tags, words, affixes = {default}, set(), set()
    affix = None
    for level in levels:
        tags.update(level["table"].values())
        if level["n"]:
            for history, word in level["table"]:
                tags.update(history)
                words.add(word)
        else:
            affix = level
            affixes.update(level["table"])
    for source_tag, target_tag, conditions in rules:
        tags.update((source_tag, target_tag))
        for is_word, _, wanted in conditions:
            (words if is_word else tags).add(wanted)
    labels = sorted(tags)
    label = {t: i for i, t in enumerate(labels)}
    word_id = {w: i for i, w in enumerate(sorted(words))}
    vocabulary = NltkVocabulary(word_id)
    if affix is not None:
        vocabulary = NltkVocabulary(word_id, {a: i for i, a in enumerate(sorted(affixes))},
                                    affix["length"], affix["minimum"])

    chain = []
    for level in levels:
        n, table = level["n"], level["table"]
        if n:
            rows = [[word_id[w], *[-1] * (n - 1 - len(history)),
                     *[label[t] for t in history]] for history, w in table]
        else:
            rows = [[vocabulary.affixes[a]] for a in table]
        chain.append({"slot": 0 if n else _AFFIX_SLOT, "n_prev": max(n - 1, 0),
                      "keys": np.array(rows, dtype=np.int64).reshape(len(rows), max(n, 1)),
                      "labels": np.array([label[t] for t in table.values()],
                                         dtype=np.int64)})

    scores = stats.get("rulescores") if isinstance(stats, dict) else None
    if not (isinstance(scores, list) and len(scores) == len(rules)
            and all(type(s) in (int, float) for s in scores)):
        scores = [None] * len(rules)
    converted, templates = [], {}
    for (source_tag, target_tag, conditions), score in zip(rules, scores):
        parts = tuple((0 if is_word else "tag", offsets,
                       (word_id if is_word else label)[wanted])
                      for is_word, offsets, wanted in conditions)
        templates[tuple((f, o) for f, o, _ in parts)] = None
        converted.append((label[source_tag], label[target_tag], parts,
                          None if score is None else float(score)))
    templates.pop((), None)

    tagger = BrillTagger(templates=tuple(templates) or None)
    tagger.rules_ = converted
    tagger.chain_ = chain
    tagger.default_label_ = label[default]
    tagger.base_ = None
    tagger.n_labels_ = len(labels)
    tagger.n_slots_ = 1 if affix is None else 2
    return tagger, vocabulary, labels


def to_nltk(tagger, vocabulary, labels):
    """The JSON text of the NLTK ``BrillTagger`` that gives the same tags.

    ``vocabulary`` is an ``NltkVocabulary`` or a dict from word to id, and
    ``labels[i]`` is the name of label ``i``. Read the text with
    ``json.loads(text, cls=nltk.jsontags.JSONTaggedDecoder)``.

    A tagger with a ``base``, a rule on a slot other than the word, and a word
    or label with no name raise ``ValueError``.
    """
    if not isinstance(tagger, BrillTagger):
        raise TypeError(f"to_nltk takes a BrillTagger, got {type(tagger).__name__}")
    check_is_fitted(tagger, "rules_")
    _require(tagger.base_ is None,
             f"NLTK cannot hold the initial tagger {type(tagger.base_).__name__}; "
             "only a BrillTagger with base=None converts")
    if not isinstance(vocabulary, NltkVocabulary):
        vocabulary = NltkVocabulary(dict(vocabulary))
    _require(len(set(labels)) == len(labels) >= tagger.n_labels_ and _is_strings(labels),
             f"labels must be {tagger.n_labels_} different strings or more")
    names = {i: w for w, i in vocabulary.words.items()}
    _require(len(names) == len(vocabulary.words) and _is_strings(vocabulary.words),
             "vocabulary must give each word string its own id")

    def word(i):
        _require(int(i) in names, f"the vocabulary has no word for the id {int(i)}")
        return names[int(i)]

    initial = {_SEQUENTIAL + "DefaultTagger": labels[tagger.default_label_]}
    for level in tagger.chain_[::-1]:
        keys, values = level["keys"].tolist(), [labels[v] for v in level["labels"]]
        if not keys:        # NLTK does not read an empty AffixTagger table
            continue
        if level["slot"] == tagger.word_slot:
            n = level["n_prev"] + 1
            table = {repr(word(k[0]) if n == 1 else
                          (tuple(labels[t] for t in k[1:] if t >= 0), word(k[0]))): v
                     for k, v in zip(keys, values)}
            initial = {_SEQUENTIAL + _NGRAMS[n - 1]: [table, initial]}
        else:
            _require(vocabulary.affixes is not None,
                     "the tagger has an affix table: give the NltkVocabulary that "
                     "has the affixes")
            affix = {i: a for a, i in vocabulary.affixes.items()}
            _require(all(k[0] in affix for k in keys),
                     "the vocabulary has no affix for an id of the affix table")
            initial = {_SEQUENTIAL + "AffixTagger": [
                vocabulary.affix_length, vocabulary.min_word_length,
                {affix[k[0]]: v for k, v in zip(keys, values)}, initial]}

    rules, templates = [], {}
    for source, target, conditions, _ in tagger.rules_:
        template = tuple((feature, offsets) for feature, offsets, _ in conditions)
        parts = []
        for feature, offsets, value in conditions:
            _require(feature in ("tag", tagger.word_slot),
                     f"NLTK has no feature for slot {feature}: its rules read only "
                     "words and tags")
            kind, value = ((_POS, labels[value]) if feature == "tag"
                           else (_WORD, word(value)))
            parts.append([{kind: list(offsets)}, value])
        rules.append({_RULE: {
            "templateid": f"{templates.setdefault(template, len(templates)):03d}",
            "original": labels[source], "replacement": labels[target],
            "conditions": parts}})
    gains = [gain for *_, gain in tagger.rules_]
    stats = None if None in gains else {"rulescores": gains}
    return json.dumps({_BRILL: [initial, rules, stats]})


__all__ = ["NltkVocabulary", "from_nltk", "to_nltk"]
