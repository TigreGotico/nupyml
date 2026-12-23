# Export to torch and loom
<!-- agent-hint
covers: to_torch for linear taggers, the neural tagger and feed-forward stacks, the exact integer form, and the loom export of a linear tagger
source: nupyml/export/torch_twin.py, nupyml/export/_torch_layers.py, tools/loom/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_export_torch.py tests/test_export_torch_absent.py tests/test_export_loom_script.py tests/test_docs.py -q
see: 11-export-taggers.md
-->

`nupyml.export.to_torch` makes a `torch.nn.Module` with a float32 copy of the weights of a nupyml model. You use the twin where a tool takes only PyTorch. The [loom](https://github.com/loom-ai-org/loom.cpp) exporter is such a tool.

## Install

```bash
uv pip install "nupyml[loom]"
```

The extra installs `torch`, `coremltools` and `gguf`. `to_torch` itself needs only `torch`, and nupyml imports it only inside that call.

## Example

```python
import numpy as np
import torch
from nupyml import nn
from nupyml.autograd import Tensor
from nupyml.export import to_torch

model = nn.Sequential(nn.Linear(4, 8, rng=0), nn.ReLU(), nn.Linear(8, 3, rng=1))
twin = to_torch(model)

x = np.random.RandomState(0).normal(size=(2, 4))
out = twin(torch.from_numpy(x).float())
print(tuple(out.shape), bool(np.abs(out.detach().numpy() - model(Tensor(x)).data).max() < 1e-5))
# (2, 3) True
```

The twin is in eval mode. Call `.train()` to train it in torch. The twin of a batch normalization layer is not a `torch.nn.BatchNorm` layer. It keeps the running statistics with the biased variance, as nupyml does, so the two stay equal after training.

## What has a twin

| nupyml object | `forward` of the twin | Output |
| :--- | :--- | :--- |
| A fitted `HashedLinearTagger`, `StructuredPerceptron`, `LinearChainCRF` or `MEMM` | `(ids)`: feature ids `(..., n_slots)` | label scores `(..., n_labels)` |
| `nn.SequenceTagger` | `(words, chars=None, lengths=None)` | emissions `(N, T, num_labels)` |
| `nn.Sequential`, or one layer of it | `(x)` | the output of the stack |

A twin is for these exact classes, and a subclass raises a `TypeError`. The `axis` of a `Softmax` must be one integer. The layers of a stack can be `Linear`, `Embedding`, `Conv2d`, `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `MaxPool2d`, `AvgPool2d`, `Dropout`, `Flatten`, `Sequential`, `ReLU`, `LeakyReLU`, `GELU`, `Tanh`, `Sigmoid`, `Softmax`, `SiLU`, `Mish`, `ELU`, `SELU` and `Softplus`. A layer that occurs twice stays one layer. Each other object raises a `TypeError` that names it. An `HMMTagger` has no twin: its emissions are not a sum of rows.

A tagger with a chain has `transitions` (row = previous label), `start` and `end`. The twin does not decode: the host does. A `MEMM` has `local` set to true, and its host normalizes each step over the next label.

The torch twin of a linear tagger is an embedding table with one more row of zeros. An id of `-1` or outside the table goes to that row, so it adds nothing. The twin sums the rows over the slot axis and adds the bias.

## The exact integer form

`to_torch(tagger, exact=True)` puts the integers of [the int16 table](11-export-taggers.md) and of its bias in the float32 weights, with no scale. The argmax of a tagger with no chain then equals `predict_linear_table`. For a chain, decode with the `transitions`, `start` and `end` of the twin.

```python
from nupyml.export import predict_linear_table, to_linear_table
from nupyml.sequence import HashedLinearTagger

rng = np.random.RandomState(0)
X = [rng.randint(0, 50, size=(8, 3)) for _ in range(20)]
y = [ids[:, 0] % 4 for ids in X]
tagger = HashedLinearTagger(n_features=50).fit(X, y)

blob, row = to_linear_table(tagger)
table = np.frombuffer(blob, "<i2").reshape(row["n_features"], row["n_labels"])
ids = np.array([[1, 2, -1], [49, 50, 7]])
exact = to_torch(tagger, exact=True)
print(bool((exact(torch.from_numpy(ids)).argmax(dim=1).numpy()
            == predict_linear_table(table, row, [ids])[0]).all()))
# True
```

A float32 sum of integers is exact while it stays below 2^24. A bias or chain value of 2^24 or more raises `ValueError`. `to_torch` does not know the number of slots, so the sum is your condition. One int16 value is at most 32767, so up to 256 slots are safe when the bias is below 2^23. A locally normalised chain (`MEMM`) has no integer decoder and raises.

## Export a linear tagger to loom

`tools/loom/` holds two scripts. They are in the repository, not in the package.

```bash
# TAGGER is a file of nupyml.persistence.save. 20 is the number of ids of a token.
PYTHONPATH=/path/to/loom-exporter python tools/loom/export_tagger.py tagger.bin labels.json 20 tagger.gguf
# vectors.npz holds one (T, n_slots) id array for each sentence.
python tools/loom/parity_tagger.py tagger.bin tagger.gguf vectors.npz
```

The export needs a checkout of [loom-exporter](https://github.com/loom-ai-org/loom-exporter), which is not on PyPI, and the packages that it imports. loom-exporter traces with `torch.jit.trace`, which torch 2.16 removed. The export script stops with a message on such a torch. Install an older one:

```bash
uv pip install "torch<2.16"
```

The script also refuses a tagger whose sum can reach 2^24: the largest bias plus 32767 for each slot.

The parity script needs `loom-py-rt`. No extra of nupyml installs these.

The file has the keys `loom.task = "token-classification"`, `loom.output.kind = "class"` and `loom.labels`. Its driver takes `features`: the ids of one sentence, flat, row by row. The driver maps `-1` and each id outside the table to the zero row. It returns the scores, flat, one row of `n_labels` for each token. The graph gathers with a flat index, because `loom-py-rt` 1.0.0 stops on a 3-D index. The host takes the first largest score of each token. The host must skip a sentence with no token: the driver stops with a message. A file of a chain tagger also holds `loom.crf.transitions` (flat, row = previous label), `loom.crf.start` and `loom.crf.end`, and the host runs Viterbi with them. loom.cpp does not define these three keys.

The files have no signature, so a loom.cpp host needs `LOOM_VERIFY=warn`.

The parity script prints the number of tokens whose label differs from `predict_linear_table`, and its exit status is 1 when that number is not 0.

`nn.SequenceTagger` and `Sequential` have a torch twin and no loom script.

## Tests

`tests/test_export_torch.py` and `tests/test_export_loom_script.py` skip when `torch` is not installed, and the examples of this page skip with them. One CI job installs the CPU wheel and runs them. To run them:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
python -m pytest tests/test_export_torch.py tests/test_export_torch_absent.py tests/test_export_loom_script.py tests/test_docs.py -q
```

---
[← Save and load](13-save-load.md) · [Home](index.md) · [Signal processing →](15-signal.md)
