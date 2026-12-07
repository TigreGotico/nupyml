# Sequence labelling
<!-- agent-hint
covers: the five taggers of nupyml.sequence, their input forms, sample weights, fitted attributes and limits
source: nupyml/sequence/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 11-export-taggers.md
-->

A tagger gives one label to each token of a sentence. `nupyml.sequence` has five taggers with one API. Each tagger reads a sentence as rows of feature ids, so a model is a table with one row for each feature and one column for each label.

## Example

```python
import zlib
import numpy as np
from nupyml.sequence import LinearChainCRF

N_FEATURES = 2 ** 10
LABELS = ["DET", "NOUN", "VERB", "ADJ"]


def feature_ids(words):
    """One row of ids for each word: the word, its last two letters, the word before."""
    rows = []
    for i, word in enumerate(words):
        names = [f"word={word}", f"end={word[-2:]}", f"before={words[i - 1] if i else '<s>'}"]
        rows.append([zlib.crc32(name.encode()) % N_FEATURES for name in names])
    return np.array(rows, dtype=np.int64)


corpus = [("the dog barks", "DET NOUN VERB"),
          ("a small dog sleeps", "DET ADJ NOUN VERB"),
          ("the old cat runs", "DET ADJ NOUN VERB"),
          ("a cat sleeps", "DET NOUN VERB"),
          ("the small bird sings", "DET ADJ NOUN VERB"),
          ("a bird runs", "DET NOUN VERB")]
X = [feature_ids(text.split()) for text, _ in corpus]
y = [np.array([LABELS.index(tag) for tag in tags.split()]) for _, tags in corpus]

crf = LinearChainCRF(l2=0.1, n_features=N_FEATURES, n_labels=len(LABELS)).fit(X, y)
sentence = feature_ids("the old bird barks".split())
print([LABELS[i] for i in crf.predict([sentence])[0]])
print(crf.weights_.shape, crf.transitions_.shape)
# ['DET', 'ADJ', 'NOUN', 'VERB']
# (1024, 4) (4, 4)
```

The sentence "the old bird barks" is not in the corpus. The tagger reads its labels from the word endings, the words before and the transitions between labels.

## How a tagger scores a token

```mermaid
flowchart LR
    W[Words of a sentence] --> F[Feature names for each word]
    F --> H[Hash each name to an id]
    H --> T[Sum the table rows of the ids, add the bias]
    T --> E[Emission scores, one for each label]
    E --> D[Decode: best label, or best path with transitions]
```

1. Your code makes the feature names of each token and hashes each name to an id below `n_features`. nupyml does not make features.
2. The tagger sums the rows of `weights_` for the ids of a token and adds `bias_`. The result is the emission score of each label.
3. A tagger without a chain takes the best label of each token. A tagger with a chain adds `start_`, `transitions_` and `end_`, and finds the best path of the whole sentence with Viterbi.

Use a hash that gives the same id in each process, such as `zlib.crc32`. The built-in `hash()` of Python changes between processes.

## The five taggers

| Class | Model | Training | Chain |
| :--- | :--- | :--- | :--- |
| `HashedLinearTagger` | Sum of table rows | Logistic loss with L-BFGS, or an averaged online perceptron or passive-aggressive update (`loss`) | No |
| `LinearChainCRF` | Sum of table rows and label transitions, normalised over the whole sentence | L-BFGS on the full corpus, or AdaGrad in batches of sentences (`solver`) | Yes |
| `StructuredPerceptron` | The same scores as the CRF | Viterbi decoding and an averaged perceptron update | Yes |
| `MEMM` | Sum of table rows and one transition row, normalised at each token | L-BFGS | Yes |
| `HMMTagger` | Counts of labels, label pairs and words, with add-`alpha` smoothing | One pass of counting | Yes |

`HashedLinearTagger` is the baseline: it decides each token alone. `LinearChainCRF` scores a whole sentence, so the label of a token can depend on the labels next to it. `HMMTagger` trains in one pass and needs no iteration.

## Input forms

`X` is a list of sentences. `y` is a list of integer arrays, one label for each token. A sentence has one of three forms.

| Form | Shape | Notes |
| :--- | :--- | :--- |
| Integer ids | `(n_tokens, n_slots)` | `-1` is an empty slot. An id at or above `n_features` adds nothing; in a slot of `HMMTagger` it counts as an id that training did not see. An id that occurs twice in a row counts twice |
| `scipy.sparse` matrix | `(n_tokens, n_features)` | Each value multiplies its table row |
| Float array | `(n_tokens, n_features)` | The same as the sparse form |

An integer array is always read as ids. Give one-hot rows or count rows as floats. `HMMTagger` takes the id form only. The parameter `word_slot` (default 0) is the column that holds the word id. The other columns are the slots of the model of unknown words.

The three forms give the same model:

```python
from scipy import sparse

dense = [np.zeros((len(ids), N_FEATURES)) for ids in X]
for rows, ids in zip(dense, X):
    for token, row in enumerate(ids):
        np.add.at(rows[token], row, 1.0)
same = LinearChainCRF(l2=0.1, n_features=N_FEATURES, n_labels=len(LABELS)).fit(
    [sparse.csr_matrix(rows) for rows in dense], y)
print(bool(np.abs(same.weights_ - crf.weights_).max() < 1e-8))
# True
```

## Methods

| Method | Result |
| :--- | :--- |
| `fit(X, y, sample_weight=None)` | The fitted tagger. An empty sentence raises `ValueError` |
| `predict(X)` | A list of integer arrays, the labels of each sentence |
| `predict_scores(X)` | A list of arrays `(n_tokens, n_labels)`: the log probability of each label at each token |
| `emissions(X)` | A list of arrays `(n_tokens, n_labels)`: the scores before any transition |
| `score(X, y)` | Token accuracy |

`predict` accepts an empty sentence and gives an empty array for it.

```python
probabilities = np.exp(crf.predict_scores([sentence])[0])
print(probabilities.shape, bool(np.allclose(probabilities.sum(axis=1), 1.0)))
print(crf.score(X, y))
# (4, 4) True
# 1.0
```

## Sample weights

`sample_weight` is a list of arrays, one weight for each token.

| Tagger | How it reads the weights |
| :--- | :--- |
| `HashedLinearTagger`, `MEMM`, `HMMTagger` | Each token has its own weight |
| `LinearChainCRF`, `StructuredPerceptron` | The mean weight of the tokens of a sentence is the weight of the sentence |

For the L-BFGS trainers and `HMMTagger`, a weight of 2 has the same effect as a second copy of the token or the sentence. The perceptron and passive-aggressive trainers multiply the update by the weight. Use weights to mix a small trusted corpus with a large one of lower quality.

`fit` raises `ValueError` for a weight that is below 0 or not finite, and for weights that sum to 0.

## Fitted attributes

| Attribute | Shape | Taggers |
| :--- | :--- | :--- |
| `weights_` | `(n_features, n_labels)` | All except `HMMTagger` |
| `bias_` | `(n_labels,)` | All except `HMMTagger` |
| `transitions_` | `(n_labels, n_labels)`, row = the label before | Taggers with a chain |
| `start_`, `end_` | `(n_labels,)` | Taggers with a chain |
| `word_log_prob_`, `slot_log_prob_`, `prior_log_prob_`, `seen_` | Tables of log probabilities, and the word ids seen in training | `HMMTagger` |

`n_features` and `n_labels` are taken from the data when you do not give them. Give both when the corpus does not contain the largest id or the last label.

## Limits

- `HMMTagger` scores a word that it did not see in training from the label prior and the other slots. A frequent closed class, such as determiners, can attract such words. Give suffix and shape features in the other slots to reduce this.
- `start_` and `end_` of `LinearChainCRF` have no penalty. A label that never starts a sentence gets a large negative value that depends on `tol` and `max_iter`.
- `l2` of `LinearChainCRF` is a penalty on the sum of the loss over the sentences, not on its mean. The same `l2` is a weaker penalty on a larger corpus.
- `HashedLinearTagger(loss="passive_aggressive")` needs `l2` above zero, because the largest step is `1 / l2`.
- `MEMM` normalises at each token, so its scores have the label bias of that model family. `LinearChainCRF` does not.

## Reference

| Topic | Where to read |
| :--- | :--- |
| Export a fitted tagger | [Export taggers](11-export-taggers.md) |
| The dynamic programs (Viterbi, forward-backward) | `nupyml/sequence/_chain.py` |
| Every class and its signature | [nupyml.sequence](api/sequence.md) |

---
[← Statistics and inference](08-statistics.md) · [Home](index.md) · [Export to ONNX →](10-export-onnx.md)
