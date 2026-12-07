"""The integer table of a linear tagger, for a runtime that has integers only.

Layout (the proposal of the phonemizer project; this module is its only
definition):

* The byte string is the weight matrix ``W`` alone: little-endian int16, one
  row for each feature id, one value for each label in label order. The value
  of id ``i`` and label ``l`` is at byte ``2 * (i * n_labels + l)``.
* The model has one scale: real weight = integer * ``scale``, and the largest
  weight maps to 32767. The bias is a list of integers at that scale; it is
  not limited to int16. A token scores ``bias + sum of the rows of
  its ids`` in integers, and the label with the highest sum wins; the lowest
  label index wins a tie. The argmax does not need the scale.
* The row (JSON) holds ``kind``, ``n_features``, ``n_labels``, ``scale``,
  ``bias``, ``sha256`` of the byte string, ``dtype`` and ``byte_order``. A
  model with a chain adds ``transitions`` (row = previous label), ``start`` and
  ``end`` as integers at the same scale. No runtime decodes the chain yet; they
  keep the model whole. ``predict_linear_table`` decodes it with Viterbi.
  ``local`` is true for a locally normalised chain (``MEMM``), which needs a
  log normaliser and so has no integer decoder.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from ..base import check_is_fitted
from ..sequence import HMMTagger
from ..sequence._base import ChainTagger

INT16_MAX = 32767
EXACT_MAX = 2 ** 53  # a float64 and a JSON number hold each integer up to here


def _integers(values, scale):
    scaled = np.rint(np.asarray(values) / scale)
    if np.abs(scaled).max() > INT16_MAX:
        raise ValueError("a value does not fit in int16 at the scale")
    return scaled.astype(np.int64)


def _row_integers(values, scale):
    """Bias or chain values as integers at the scale of the table."""
    scaled = np.rint(np.asarray(values) / scale)
    if np.abs(scaled).max() > EXACT_MAX:
        raise ValueError("a bias or chain value is above 2^53 at the scale of the table")
    return scaled.astype(np.int64).tolist()


def check_finite(tagger):
    if not (np.isfinite(tagger.weights_).all() and np.isfinite(tagger.bias_).all()):
        raise ValueError("the weights of the tagger are not finite")


def _scale(tagger):
    """``max|W| / 32767``; for a zero table the largest bias or chain value instead, or 1.0."""
    peak = np.abs(tagger.weights_).max()
    if peak == 0:
        parts = [tagger.bias_]
        if isinstance(tagger, ChainTagger):
            parts += [tagger.transitions_, tagger.start_, tagger.end_]
        peak = max(np.abs(part).max() for part in parts)
    return float(peak / INT16_MAX) if peak > 0 else 1.0


def to_linear_table(tagger):
    """Return ``(blob, row)`` of a fitted linear tagger.

    ``HMMTagger`` raises ``TypeError``: its emission is a table of
    probabilities per word, not a sum of rows.
    """
    if isinstance(tagger, HMMTagger):
        raise TypeError("an HMMTagger has no weight matrix: its emission is not a sum of rows")
    check_is_fitted(tagger, "n_labels_")
    check_finite(tagger)
    weights, bias = tagger.weights_, tagger.bias_
    scale = _scale(tagger)
    blob = _integers(weights, scale).astype("<i2").tobytes()
    row = {"kind": "linear", "n_features": int(weights.shape[0]),
           "n_labels": int(weights.shape[1]), "scale": scale,
           "bias": _row_integers(bias, scale),
           "sha256": hashlib.sha256(blob).hexdigest(),
           "dtype": "int16", "byte_order": "little"}
    if isinstance(tagger, ChainTagger):
        if not all(np.isfinite(part).all()
                   for part in (tagger.transitions_, tagger.start_, tagger.end_)):
            raise ValueError("the chain values of the tagger are not finite, "
                             "and an integer cannot hold them")
        row["transitions"] = _row_integers(tagger.transitions_, scale)
        row["start"] = _row_integers(tagger.start_, scale)
        row["end"] = _row_integers(tagger.end_, scale)
        row["local"] = bool(tagger.local)
    return blob, row


def write_linear_table(tagger, path):
    """Write the byte string to ``path`` and the row to ``path`` + ``.json``."""
    blob, row = to_linear_table(tagger)
    path = Path(path)
    path.write_bytes(blob)
    Path(f"{path}.json").write_text(json.dumps(row))
    return row


def read_linear_table(path):
    """Return ``(W, row)``: ``W`` is an int16 array ``(n_features, n_labels)``."""
    path = Path(path)
    blob = path.read_bytes()
    row = json.loads(Path(f"{path}.json").read_text())
    if hashlib.sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError(f"{path} does not match the sha256 of its row")
    weights = np.frombuffer(blob, dtype="<i2").reshape(row["n_features"], row["n_labels"])
    return weights, row


def _scores(weights, bias, ids):
    """Integer scores ``(T, n_labels)``; ``-1`` and ids past the table add nothing."""
    valid = (ids >= 0) & (ids < len(weights))
    padded = np.vstack([weights.astype(np.int64), np.zeros((1, weights.shape[1]), np.int64)])
    rows = padded[np.where(valid, ids, len(weights))]
    return rows.sum(axis=1) + bias


def _viterbi(scores, transitions, start, end):
    """Best path in integers; the lowest label index wins every tie."""
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64)
    best = start + scores[0]
    best -= best.max()  # keeps the sums within int64 for a sentence of any length
    back = []
    for emit in scores[1:]:
        candidates = best[:, None] + transitions
        back.append(candidates.argmax(axis=0))
        best = candidates.max(axis=0) + emit
        best -= best.max()
    label = int((best + end).argmax())
    path = [label]
    for step in reversed(back):
        label = int(step[label])
        path.append(label)
    return np.array(path[::-1])


def predict_linear_table(weights, row, X):
    """Labels of each sentence of id rows, with integer sums only.

    This is the reference that a driver in another language must equal.
    """
    bias = np.array(row["bias"], dtype=np.int64)
    if "transitions" in row:
        if row["local"]:
            raise NotImplementedError("a locally normalised chain needs a log normaliser")
        transitions, start, end = (np.array(row[k], dtype=np.int64)
                                   for k in ("transitions", "start", "end"))
    labels = []
    for ids in X:
        scores = _scores(weights, bias, np.asarray(ids))
        labels.append(_viterbi(scores, transitions, start, end) if "transitions" in row
                      else scores.argmax(axis=1))
    return labels
