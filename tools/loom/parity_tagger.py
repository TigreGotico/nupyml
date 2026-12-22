"""Compare the labels of a loom file with the integer decoder of nupyml.

usage: parity_tagger.py TAGGER OUT.gguf VECTORS.npz

VECTORS.npz holds one id array ``(T, n_slots)`` for each sentence. The labels
of the loom file, decoded as a host decodes them, must equal
``predict_linear_table`` on each token. The exit status is 1 when they do not.

Needs the ``loom`` package (``loom-py-rt``), ``gguf`` and nupyml.
"""
import os
import sys

import numpy as np
from gguf import GGUFReader

from nupyml.export import predict_linear_table, to_linear_table
from nupyml.persistence import load
from nupyml.sequence._chain import viterbi


def host_chain(path, n_labels):
    """The chain values that the file gives to the host, or None."""
    fields = GGUFReader(path).fields
    if "loom.crf.transitions" not in fields:
        return None
    values = [np.array(fields[f"loom.crf.{name}"].contents(), dtype=np.float64)
              for name in ("transitions", "start", "end")]
    return values[0].reshape(n_labels, n_labels), values[1], values[2]


def main(tagger_path, gguf_path, vectors_path):
    os.environ.setdefault("LOOM_VERIFY", "warn")  # the file has no signature
    import loom

    blob, row = to_linear_table(load(tagger_path))
    table = np.frombuffer(blob, "<i2").reshape(row["n_features"], row["n_labels"])
    with np.load(vectors_path) as data:
        sentences = [data[name] for name in data.files]
    expected = predict_linear_table(table, row, sentences)

    model = loom.Model.from_file(gguf_path, device="cpu")
    chain = host_chain(gguf_path, row["n_labels"])
    tokens = different = 0
    for ids, labels in zip(sentences, expected):
        if not len(ids):
            continue  # the driver refuses a sentence with no token
        flat = model.infer(features=ids.ravel().tolist())
        scores = np.asarray(flat, np.float64).reshape(len(ids), row["n_labels"])
        got = (scores.argmax(axis=1) if chain is None
               else viterbi(scores, np.array([len(ids)]), *chain)[0])
        tokens += len(ids)
        different += int((got != labels).sum())
    print(f"sentences={len(sentences)} tokens={tokens} different_labels={different}")
    return int(different > 0)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: parity_tagger.py TAGGER OUT.gguf VECTORS.npz")
    sys.exit(main(*sys.argv[1:]))
