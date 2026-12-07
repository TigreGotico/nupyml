# Export taggers
<!-- agent-hint
covers: the ONNX graph of a fitted sequence tagger (inputs, outputs, int16 weights, Viterbi in the graph) and the int16 weight table with its JSON row
source: nupyml/export/sequence.py, nupyml/export/linear_table.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 09-sequence-labelling.md
-->

A fitted tagger of `nupyml.sequence` exports in two forms. The ONNX file runs in any ONNX runtime. The integer table is a byte string of int16 weights for a runtime that has integers only, such as a small interpreter on a device.

## Example

```python
import os
import tempfile
import zlib

import numpy as np
import onnxruntime
from nupyml.export import (predict_linear_table, read_linear_table, to_onnx,
                           write_linear_table)
from nupyml.sequence import LinearChainCRF

N_FEATURES = 2 ** 10
LABELS = ["DET", "NOUN", "VERB", "ADJ"]


def feature_ids(words):
    rows = []
    for i, word in enumerate(words):
        names = [f"word={word}", f"end={word[-2:]}", f"before={words[i - 1] if i else '<s>'}"]
        rows.append([zlib.crc32(name.encode()) % N_FEATURES for name in names])
    return np.array(rows, dtype=np.int64)


corpus = [("the dog barks", "DET NOUN VERB"), ("a small dog sleeps", "DET ADJ NOUN VERB"),
          ("the old cat runs", "DET ADJ NOUN VERB"), ("a cat sleeps", "DET NOUN VERB"),
          ("the small bird sings", "DET ADJ NOUN VERB"), ("a bird runs", "DET NOUN VERB")]
X = [feature_ids(text.split()) for text, _ in corpus]
y = [np.array([LABELS.index(tag) for tag in tags.split()]) for _, tags in corpus]
crf = LinearChainCRF(l2=0.1, n_features=N_FEATURES, n_labels=len(LABELS)).fit(X, y)

folder = tempfile.mkdtemp()
path = os.path.join(folder, "tagger.onnx")
proto = to_onnx(crf, path=path, decode=True)
print([output.name for output in proto.graph.output])

sentence = feature_ids("the old bird barks".split())
session = onnxruntime.InferenceSession(path)
logits, labels = session.run(["logits", "labels"], {"features": sentence})
print([LABELS[i] for i in labels])
print(bool(np.abs(logits - crf.emissions([sentence])[0]).max() < 1e-5))
# ['logits', 'transitions', 'start', 'end', 'labels']
# ['DET', 'ADJ', 'NOUN', 'VERB']
# True
```

A tagger needs no example input, because its graph does not depend on the data. Give the file as `path=`. A second positional argument raises `TypeError`.

## The ONNX graph

| Name | Kind | Type and shape | Content |
| :--- | :--- | :--- | :--- |
| `features` | Input | int64 `[n_tokens, n_slots]` | The feature ids of one sentence. `-1` is an empty slot and adds nothing. An id at or above `n_features` adds nothing for a linear tagger. For a slot of `HMMTagger`, it counts as an id that training did not see |
| `logits` | Output | float32 `[n_tokens, n_labels]` | The emission scores: the bias plus the sum of the table rows of the ids of a token |
| `transitions` | Output | float32 `[n_labels, n_labels]` | Taggers with a chain. Row = the label before |
| `start`, `end` | Output | float32 `[n_labels]` | Taggers with a chain |
| `labels` | Output | int64 `[n_tokens]` | With `decode=True`: the Viterbi path of the input, read as one sentence |

The two axes of `features` are free, so one file reads sentences of each length and each slot count. The metadata of the file holds `n_features`, `n_labels` and `nupyml_class`.

```python
print({entry.key: entry.value for entry in proto.metadata_props})
# {'n_features': '1024', 'n_labels': '4', 'nupyml_class': 'LinearChainCRF'}
```

With `weights="int16"` the metadata also holds `scale`.

Options of `to_onnx` for a tagger:

| Option | Effect |
| :--- | :--- |
| `decode=True` | Adds the output `labels`. The graph runs Viterbi with two `Scan` nodes, and the input needs one token or more. Without it, a tagger with a chain needs a decoder in your code. A tagger with no chain (`HashedLinearTagger`) raises `ValueError` |
| `weights="int16"` | Stores the table as int16 with one scale. The graph multiplies the sum of the rows by the scale and then adds the bias, which stays float32. The file is about half the size. `HMMTagger` does not have this option |

```python
small = os.path.join(folder, "small.onnx")
to_onnx(crf, path=small, weights="int16")
print(os.path.getsize(small) < 0.6 * os.path.getsize(path))
# True
```

The logits of a `MEMM` are the scores before its local normalisation. A decoder adds the row of `transitions` for the label before and then normalises. `HMMTagger` has its own graph: the column `word_slot` reads a table for each word, and the other slots count only for a word that training did not see.

## The integer table

```python
table = os.path.join(folder, "tagger.bin")
row = write_linear_table(crf, table)
print(sorted(row))
print(os.path.getsize(table) == N_FEATURES * len(LABELS) * 2)

W, row = read_linear_table(table)
print(W.dtype, W.shape)
print([LABELS[i] for i in predict_linear_table(W, row, [sentence])[0]])
# ['bias', 'byte_order', 'dtype', 'end', 'kind', 'local', 'n_features', 'n_labels', 'scale', 'sha256', 'start', 'transitions']
# True
# int16 (1024, 4)
# ['DET', 'ADJ', 'NOUN', 'VERB']
```

`write_linear_table` writes two files: the byte string at `path`, and its JSON row at `path` + `.json`.

### Layout of the byte string

The byte string is the weight matrix alone, as little-endian int16. It has one row for each feature id and one value for each label, in label order.

```mermaid
flowchart LR
    I["Feature id i, label l"] --> O["Byte offset 2 × (i × n_labels + l)"]
    O --> V["int16 value, little-endian"]
    V --> S["Real weight = value × scale"]
```

- The model has one scale. The largest weight maps to 32767. For a table of zeros, the largest bias or chain value maps to 32767.
- The bias is a list of integers at the same scale in the JSON row. Its values can be larger than int16.
- A token scores the bias plus the sum of the rows of its ids, in integers. The label with the highest sum wins, and the lowest label index wins a tie. The best label does not depend on the scale.
- An id of `-1`, and an id at or above `n_features`, adds nothing. A reader in another language must apply the same rule.
- A tagger with a chain decodes in integers. After each step, the reader subtracts the largest score from all scores of that step. The best path stays the same, and the sums fit int64 for a sentence of any length. A driver in another language must do the same, or use wider integers.

### Keys of the JSON row

| Key | Content |
| :--- | :--- |
| `kind` | `"linear"` |
| `n_features`, `n_labels` | The shape of the table |
| `scale` | Real weight = integer × `scale` |
| `bias` | One integer for each label |
| `sha256` | The hash of the byte string. `read_linear_table` raises `ValueError` when it does not agree |
| `dtype`, `byte_order` | `"int16"`, `"little"` |
| `transitions`, `start`, `end` | Taggers with a chain: integers at the same scale |
| `local` | Taggers with a chain: `true` for a `MEMM` |

`predict_linear_table(W, row, X)` gives the labels of each sentence with integer sums only. It is the reference for a reader in another language: the reader is correct when it gives the same labels for the same ids.

## Limits

- `to_linear_table` raises `TypeError` for an `HMMTagger`. Its emission is a table of probabilities for each word, not a sum of rows.
- `predict_linear_table` raises `NotImplementedError` for a `MEMM`. Its chain needs a log normaliser, which integer sums do not give.
- The graph decodes in float32, and `predict` decodes in float64. On a long input, two paths whose float32 scores are equal can differ.
- With `decode=True`, an input with no token fails in the runtime. Without `decode`, its logits have the shape `(0, n_labels)`. `predict_linear_table` gives an empty array for a sentence with no token.
- Both exports raise `ValueError` for a tagger whose weights are not finite.
- The scale of the integer table comes from the weights alone. `to_linear_table` raises `ValueError` when a bias or a chain value, divided by that scale, is above 2^53. This occurs when the weights are very small against that value.
- The int16 values round each weight to 1 part in 32767 of the largest weight. A label can change when two scores are closer than that.

---
[← Export to ONNX](10-export-onnx.md) · [Home](index.md) · [Export estimators →](12-export-estimators.md)
