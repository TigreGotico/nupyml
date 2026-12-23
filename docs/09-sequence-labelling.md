# Sequence labelling
<!-- agent-hint
covers: the five taggers of nupyml.sequence, the joint intent and slot model TriangularChainCRF, their input forms, sample weights, fitted attributes and limits, and the neural tagger nn.SequenceTagger with nn.CRF
source: nupyml/sequence/, nupyml/nn/sequence_tagger.py, nupyml/nn/crf.py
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
| `scipy.sparse` array or matrix | `(n_tokens, n_features)` | Each value multiplies its table row |
| Float array | `(n_tokens, n_features)` | The same as the sparse form |

An integer array is always read as ids. Give one-hot rows or count rows as floats. A sparse sentence has two dimensions: for a sentence of one token, use `S[[i]]`, not `S[i]`. `HMMTagger` takes the id form only. The parameter `word_slot` (default 0) is the column that holds the word id. The other columns are the slots of the model of unknown words.

The three forms give the same model:

```python
from scipy import sparse

dense = [np.zeros((len(ids), N_FEATURES)) for ids in X]
for rows, ids in zip(dense, X):
    for token, row in enumerate(ids):
        np.add.at(rows[token], row, 1.0)
same = LinearChainCRF(l2=0.1, n_features=N_FEATURES, n_labels=len(LABELS)).fit(
    [sparse.csr_array(rows) for rows in dense], y)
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

## Intent and slots together

`TriangularChainCRF` gives each sentence one intent and each token one slot label, and finds both in one search (Jeong and Lee, 2008). Use it for spoken language understanding, where the intent and the slots depend on each other. It is a linear-chain CRF with one more variable, the intent, which has a score with each slot label. The token features are the same for the two tasks: the intent reads their sum over the sentence.

`X` has the same forms as for the taggers. `y` holds one `(intent, labels)` pair for each sentence.

```python
from nupyml.sequence import TriangularChainCRF

PLACE, ARTIST = 1, 2
# Ids 0 and 1 are "fly" and "play". Id 2 is "boston": a city or a band.
flight = np.array([[0], [2]])
music = np.array([[1], [2]])
frames = [("flight", np.array([0, PLACE])), ("music", np.array([0, ARTIST]))]

joint = TriangularChainCRF(l2=0.1).fit([flight, music] * 4, frames * 4)
for intent, labels in joint.predict([flight, music]):
    print(intent, labels)
print(joint.intents_, joint.allowed_labels_.astype(int).tolist())
# flight [0 1]
# music [0 2]
# ['flight' 'music'] [[1, 1, 0], [1, 0, 1]]
```

| Call | Result |
| :--- | :--- |
| `predict(X)` | A list of `(intent, labels)` pairs, the most probable pair of each sentence |
| `predict_intent_proba(X)` | `(n_sentences, n_intents)`, in the order of `intents_`, summed over all slot paths |
| `predict_scores(X)` | A list of arrays `(n_tokens, n_labels)`: the log probability of each slot label, summed over the intents |
| `score(X, y)` | The fraction of sentences with the right intent and all labels right |

- With `restrict_labels=True`, the default, an intent can use only the labels that its training sentences have. A slot that does not fit the intent cannot be in the answer. Set it to False when the training corpus is too small to show each label that an intent can have.
- The intent of the best pair can differ from the most probable intent of `predict_intent_proba`, which adds all the paths.
- All intents share the emission weights of the labels and the transitions. The model of Jeong and Lee also has weights for each intent.
- Training and prediction make one chain pass for each intent.
- An empty sentence raises `ValueError`, also in `predict`.

## The neural tagger

`nn.SequenceTagger` learns its features from word ids and character ids, so your code makes no feature names. It is an `nn.Module`, not an estimator: you write the training loop.

```mermaid
flowchart LR
    W[Word ids] --> E[Word embedding]
    C[Character ids] --> N[Character CNN, optional]
    E --> R[Bidirectional LSTM or GRU layers]
    N --> R
    R --> L[Linear layer: emissions]
    L --> D[CRF, optional: best path]
```

```python
from nupyml import nn

vocabulary = {word: i for i, word in enumerate(sorted({w for text, _ in corpus for w in text.split()}), 1)}


def batch_of(texts):
    """Word ids, character ids and lengths. Word id 0 is an unknown word."""
    split = [text.split() for text in texts]
    lengths = np.array([len(words) for words in split])
    words = np.zeros((len(split), lengths.max()), dtype=np.int64)
    chars = np.zeros((*words.shape, 8), dtype=np.int64)
    for i, sentence in enumerate(split):
        for t, word in enumerate(sentence):
            words[i, t] = vocabulary.get(word, 0)
            chars[i, t, :len(word)] = [ord(letter) - 96 for letter in word]
    return words, chars, lengths


words, chars, lengths = batch_of([text for text, _ in corpus])
labels = np.zeros_like(words)
for i, sentence in enumerate(y):
    labels[i, :len(sentence)] = sentence

tagger = nn.SequenceTagger(num_words=len(vocabulary) + 1, num_labels=len(LABELS), embed_dim=16,
                           hidden_size=16, num_chars=27, rng=0)
opt = nn.Adam(tagger.parameters(), lr=0.02)
for step in range(60):
    opt.zero_grad()
    tagger.loss(words, labels, chars, lengths).backward()
    opt.step()
tagger.eval()
found = tagger.predict(*batch_of(["the old bird barks", "a dog runs"]))
print([[LABELS[i] for i in path] for path in found])
# [['DET', 'ADJ', 'NOUN', 'VERB'], ['DET', 'NOUN', 'VERB']]
```

| Call | Result |
| :--- | :--- |
| `tagger(words, chars=None, lengths=None)` | The emissions, `(n_sentences, n_tokens, num_labels)` |
| `tagger.loss(words, labels, chars=None, lengths=None)` | With the CRF: the negative log-likelihood, a mean over the sentences. With `crf=False`: the cross-entropy, a mean over the tokens |
| `tagger.predict(words, chars=None, lengths=None)` | A list of integer arrays, one for each sentence |

- Pad `words` and `labels` on the right and give `lengths`. A padded word id must be a valid id, for example 0, because the model looks it up. Its value does not change the result. The padded labels are not read.
- A word id that is not from 0 to `num_words - 1` raises `ValueError`.
- `chars` has the shape `(n_sentences, n_tokens, n_chars)`. Id 0 marks the places after the last character of a word, so give each character an id from 1. The amount of padding does not change the result.
- `cell="gru"` uses GRU layers, `num_layers` sets the depth and `dropout` applies to the embeddings and to the output of each layer. Call `eval()` before `predict` when you use dropout.
- Without `num_chars` the model has no character CNN and reads the word ids only.

`nn.CRF` is the last layer on its own. Use it on the emissions of any network: `crf(emissions, labels, lengths)` is the loss, and `crf.decode(emissions, lengths)` gives the best paths. Its parameters `transitions` (row = the label before), `start` and `end` have the same meaning as the fitted attributes of `LinearChainCRF`.

`to_onnx` writes the emissions of the tagger for a fixed number of tokens and characters. The file does not hold the CRF: read `crf.transitions`, `crf.start` and `crf.end` from `state_dict()` and decode in the host. `lengths` cannot be an input of the file, so export and run one sentence length at a time.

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
| Recurrent layers and `lengths` | [Neural networks](03-neural-networks.md#sequences-of-different-lengths) |
| Every class and its signature | [nupyml.sequence](api/sequence.md), [nupyml.nn](api/nn.md) |

---
[← Statistics and inference](08-statistics.md) · [Home](index.md) · [Export to ONNX →](10-export-onnx.md)
