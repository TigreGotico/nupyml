"""The graph of a fitted sequence tagger.

Contract with the consumer:

* input ``features``: int64 ``[n_tokens, n_slots]``, both axes dynamic; ``-1``
  marks an empty slot, and an id outside the table adds nothing, as in
  ``emissions``;
* output ``logits``: float32 ``[n_tokens, n_labels]``, equal to
  ``emissions``: the bias plus the sum of the table rows of the ids of a token.
  For a ``MEMM`` they are the emissions before the local normalisation: a
  decoder adds ``transitions_[previous]`` and normalises;
* a model with a chain also gives ``transitions``, ``start`` and ``end``
  (initializers ``transitions_``, ``start_``, ``end_``, read through
  ``Identity``), and with ``decode=True`` also ``labels``: int64 ``[n_tokens]``,
  the Viterbi path of the whole input taken as one sentence.

``HMMTagger`` has its own graph: the word slot reads a per-word table, and the
other slots count only for a word that training did not see.
"""
import numpy as np

from ..base import check_is_fitted
from ..sequence import HMMTagger
from ..sequence._base import ChainTagger
from .graph import Graph
from .linear_table import check_finite

FLOAT = np.dtype(np.float32)
TO_FLOAT = 1  # TensorProto.FLOAT
INT64_MAX = np.iinfo(np.int64).max
INT16_MAX = 32767


class _Builder:
    """Collects nodes and constants of one graph."""

    def __init__(self, prefix=""):
        self.prefix = prefix
        self.nodes, self.initializers = [], {}

    def add(self, op, *inputs, outputs=1, **attrs):
        names = [f"{self.prefix}{op.lower()}_{len(self.nodes)}_{i}" for i in range(outputs)]
        self.nodes.append((op, list(inputs), names, attrs))
        return names[0] if outputs == 1 else names

    def const(self, value, dtype=np.int64):
        name = f"{self.prefix}const_{len(self.initializers)}"
        self.initializers[name] = np.asarray(value, dtype=dtype)
        return name

    def graph(self, inputs, outputs):
        return Graph(inputs, outputs, self.nodes, self.initializers)


def _features_input():
    return ("features", np.dtype(np.int64), ("n_tokens", "n_slots"))


def _table_index(b, features, n_rows):
    """Row of each id; ``-1`` and ids past the table map to the extra last row."""
    outside = b.add("Or", b.add("Less", features, b.const(0)),
                    b.add("GreaterOrEqual", features, b.const(n_rows)))
    return b.add("Where", outside, b.const(n_rows), features)


def _viterbi(b, logits, local):
    """Scan nodes that give the best path of ``logits`` as one sentence.

    The forward scan visits every token, the first one included, because
    onnxruntime cannot scan an empty sequence (a sentence of one token). Each
    step subtracts the best score, so float32 keeps its precision on a long input.
    """
    n_labels = len(b.initializers["start_"])
    n_tokens = b.add("Gather", b.add("Shape", logits), b.const(0))
    is_first = b.add("Equal", b.add("Range", b.const(0), n_tokens, b.const(1)), b.const(0))

    def normalised(body, scores, axis):
        if not local:
            return scores
        return body.add("Sub", scores, body.add("ReduceLogSumExp", scores, axes=[axis],
                                                keepdims=1))

    body = _Builder("fwd_")
    opening = normalised(body, body.add("Add", "start_", "emit"), 0)
    step = normalised(body, body.add("Add", "transitions_", "emit"), 1)
    candidates = body.add("Add", body.add("Unsqueeze", "score", body.const([1])), step)
    body.nodes.append(("ReduceMax", [candidates], ["best"], {"axes": [0], "keepdims": 0}))
    body.nodes.append(("Where", ["first", opening, "best"], ["chosen"], {}))
    body.nodes.append(("ReduceMax", ["chosen"], ["peak"], {"keepdims": 0}))
    body.nodes.append(("Sub", ["chosen", "peak"], ["next_score"], {}))
    body.nodes.append(("ArgMax", [candidates], ["back"], {"axis": 0, "keepdims": 0}))
    forward = body.graph(
        [("score", FLOAT, (n_labels,)), ("emit", FLOAT, (n_labels,)),
         ("first", np.dtype(bool), ())],
        [("next_score", FLOAT, (n_labels,)), ("back", np.dtype(np.int64), (n_labels,))])
    final_score, back = b.add("Scan", b.const(np.zeros(n_labels), np.float32), logits,
                              is_first, outputs=2, body=forward, num_scan_inputs=2)

    last = b.add("ArgMax", b.add("Add", final_score, "end_"), axis=0, keepdims=0)
    trace_back = _Builder("back_")
    trace_back.nodes.append(("Gather", ["back_t", "label"], ["previous"], {"axis": 0}))
    trace_back.nodes.append(("Identity", ["label"], ["emitted"], {}))
    reverse = trace_back.graph(
        [("label", np.dtype(np.int64), ()), ("back_t", np.dtype(np.int64), (n_labels,))],
        [("previous", np.dtype(np.int64), ()), ("emitted", np.dtype(np.int64), ())])
    _, path = b.add("Scan", last, back, outputs=2, body=reverse, num_scan_inputs=1,
                    scan_input_directions=[1], scan_output_directions=[1])
    return path


def _add_chain(b, tagger, outputs, decode, logits):
    b.initializers.update(transitions_=tagger.transitions_, start_=tagger.start_,
                          end_=tagger.end_)
    shapes = {"transitions": ("n_labels", "n_labels"), "start": ("n_labels",),
              "end": ("n_labels",)}
    for name, shape in shapes.items():
        b.nodes.append(("Identity", [f"{name}_"], [name], {}))
        outputs.append((name, FLOAT, shape))
    if decode:
        b.nodes.append(("Identity", [_viterbi(b, logits, tagger.local)], ["labels"], {}))
        outputs.append(("labels", np.dtype(np.int64), ("n_tokens",)))


def _linear_graph(tagger, weights, decode):
    check_finite(tagger)
    n_features, n_labels = tagger.weights_.shape
    b = _Builder()
    index = _table_index(b, "features", n_features)
    zero_row = np.zeros((1, n_labels))
    if weights == "float32":
        b.initializers["table"] = np.vstack([tagger.weights_, zero_row])
        rows = b.add("Gather", "table", index, axis=0)
        total = b.add("ReduceSum", rows, b.const([1]), keepdims=0)
        b.initializers["bias"] = tagger.bias_
        logits_node = ("Add", [total, "bias"], ["logits"], {})
        scale = None
    else:
        peak = np.abs(tagger.weights_).max()
        scale = float(peak / INT16_MAX) if peak > 0 else 1.0
        b.initializers["table"] = np.vstack([np.rint(tagger.weights_ / scale), zero_row]
                                            ).astype(np.int16)
        b.initializers["bias"] = tagger.bias_
        b.initializers["scale"] = np.float32(scale)
        rows = b.add("Cast", b.add("Gather", "table", index, axis=0), to=TO_FLOAT)
        total = b.add("ReduceSum", rows, b.const([1]), keepdims=0)
        logits_node = ("Add", [b.add("Mul", total, "scale"), "bias"], ["logits"], {})
    b.nodes.append(logits_node)
    outputs = [("logits", FLOAT, ("n_tokens", n_labels))]
    if isinstance(tagger, ChainTagger):
        _add_chain(b, tagger, outputs, decode, "logits")
    elif decode:
        raise ValueError("decode=True needs a model with a chain")
    return b.graph([_features_input()], outputs), scale


def _hmm_graph(tagger, decode):
    n_features, n_labels = tagger.word_log_prob_.shape
    b = _Builder()
    word_slot = tagger.word_slot
    words = b.add("Slice", "features", b.const([word_slot]), b.const([word_slot + 1]),
                  b.const([1]))
    word_row = _table_index(b, words, n_features)
    seen = np.zeros((n_features + 1, 1), dtype=bool)
    seen[tagger.seen_] = True
    word_table = np.vstack([np.where(seen[:n_features], tagger.word_log_prob_,
                                     tagger.prior_log_prob_),
                            tagger.prior_log_prob_])
    b.initializers.update(word_table=word_table, seen_table=seen,
                          slot_table=np.vstack([tagger.slot_log_prob_,
                                                np.zeros((1, n_labels))]))
    known_part = b.add("Squeeze", b.add("Gather", "word_table", word_row, axis=0),
                       b.const([1]))
    is_seen = b.add("Squeeze", b.add("Gather", "seen_table", word_row, axis=0), b.const([1]))
    before = b.add("Slice", "features", b.const([0]), b.const([word_slot]), b.const([1]))
    after = b.add("Slice", "features", b.const([word_slot + 1]), b.const([INT64_MAX]),
                  b.const([1]))
    slots = b.add("Concat", before, after, axis=1)
    # slot ids: -1 reads the zero row, an id past the table reads the unseen-id row
    empty = b.add("Less", slots, b.const(0))
    clipped = b.add("Where", b.add("GreaterOrEqual", slots, b.const(n_features)),
                    b.const(n_features), slots)
    slot_row = b.add("Where", empty, b.const(n_features + 1), clipped)
    slot_sum = b.add("ReduceSum", b.add("Gather", "slot_table", slot_row, axis=0),
                     b.const([1]), keepdims=0)
    b.nodes.append(("Where", [is_seen, known_part, b.add("Add", known_part, slot_sum)],
                    ["logits"], {}))
    outputs = [("logits", FLOAT, ("n_tokens", n_labels))]
    _add_chain(b, tagger, outputs, decode, "logits")
    return b.graph([_features_input()], outputs)


def sequence_graph(tagger, *, weights="float32", decode=False):
    """The ``Graph`` and the metadata of a fitted sequence tagger.

    ``weights="int16"`` stores the table as int16 at one scale and multiplies
    the sum by it; the bias stays float32 and is added after the product.
    ``decode=True`` adds the output ``labels``. The graph decodes in float32
    and ``predict`` in float64, so on a long input two paths of equal float32
    score can differ. ``decode=True`` needs an input of one token or more.
    """
    check_is_fitted(tagger, "n_labels_")
    if weights not in ("float32", "int16"):
        raise ValueError(f"weights must be 'float32' or 'int16', not {weights!r}")
    if isinstance(tagger, HMMTagger):
        if weights != "float32":
            raise ValueError("an HMMTagger exports float32 weights only")
        graph, scale = _hmm_graph(tagger, decode), None
    else:
        graph, scale = _linear_graph(tagger, weights, decode)
    metadata = {"n_features": tagger.n_features_, "n_labels": tagger.n_labels_,
                "nupyml_class": type(tagger).__name__}
    if scale is not None:
        metadata["scale"] = repr(scale)
    return graph, metadata
