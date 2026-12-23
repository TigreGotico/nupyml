"""Precision, recall and F1 of tagged chunks, as conlleval counts them."""


def _chunks(sentences):
    """The set of (sentence, start, end, type) of all chunks."""
    found = set()
    for number, tags in enumerate(sentences):
        previous, kind, start = "O", "", 0
        for i, tag in enumerate(list(tags) + ["O"]):
            prefix, _, name = tag.partition("-")
            if prefix not in ("B", "I", "E", "S", "O"):
                raise ValueError(f"unknown tag: {tag!r}")
            changed = name != kind
            if previous != "O" and (prefix in "BSO" or previous in "ES" or changed):
                found.add((number, start, i, kind))
            if prefix != "O" and (prefix in "BS" or previous in "OES" or changed):
                start = i
            previous, kind = prefix, name
    return found


def chunk_f1(y_true, y_pred):
    """Precision, recall and F1 over whole chunks (names, phrases).

    Tjong Kim Sang and Buchholz, 2000, "Introduction to the CoNLL-2000 shared
    task: chunking". A predicted chunk is correct only if its start, end and
    type all match. ``y_true`` and ``y_pred`` are one tag list each or a list of
    tag lists (sentences), with tags such as "B-PER", "I-PER", "O".

    The boundaries follow the rules of the script ``conlleval``, with the S tag
    and a split between "E-X B-X" added as in ``seqeval``, so IOB1, IOB2 and
    IOBES tags are read without a setting. On IOB tags the counts equal those
    of the script; on IOB+E tags they can differ from it. An ill-formed
    sequence is repaired, not rejected. Returns ``(precision, recall, f1)``, micro-averaged
    over all types; a value with a zero denominator is 0.
    """
    if len(y_true) and isinstance(y_true[0], str):
        y_true, y_pred = [y_true], [y_pred]
    if len(y_true) != len(y_pred) or any(
            len(a) != len(b) for a, b in zip(y_true, y_pred)):
        raise ValueError("y_true and y_pred need the same shape")
    gold, predicted = _chunks(y_true), _chunks(y_pred)
    hits = len(gold & predicted)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(gold) if gold else 0.0
    f1 = 2 * hits / (len(gold) + len(predicted)) if hits else 0.0
    return precision, recall, f1
