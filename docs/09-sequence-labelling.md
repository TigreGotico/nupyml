# Sequence labelling
<!-- agent-hint
covers: the five taggers of nupyml.sequence, the joint intent and slot model TriangularChainCRF, their input forms, sample weights, fitted attributes and limits, the neural tagger nn.SequenceTagger with nn.CRF, BrillTagger and the NLTK converter of nupyml.export
source: nupyml/sequence/, nupyml/nn/sequence_tagger.py, nupyml/nn/crf.py, nupyml/export/nltk.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 11-export-taggers.md
-->

A tagger gives one label to each token of a sentence. `nupyml.sequence` has five taggers with one API, and [`BrillTagger`](#brilltagger-ordered-correction-rules), a tagger of correction rules. Each of the five reads a sentence as rows of feature ids, so a model is a table with one row for each feature and one column for each label.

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

## BrillTagger: ordered correction rules

`BrillTagger` learns a list of rules that correct the labels of an initial tagger (Brill, 1995). A rule says "change label a to label b when the conditions hold". The learner takes the rule that removes the most errors, applies it and repeats.

```python
import numpy as np
from nupyml.sequence import BrillTagger

corpus = [("the can rusts", "DET NOUN VERB"), ("the can leaks", "DET NOUN VERB"),
          ("we can swim", "PRON AUX VERB"), ("you can go", "PRON AUX VERB"),
          ("they can sing", "PRON AUX VERB"), ("a dog can run", "DET NOUN AUX VERB")]
words = sorted({w for text, _ in corpus for w in text.split()})
names = sorted({t for _, tags in corpus for t in tags.split()})
ids = {w: i for i, w in enumerate(words)}
X = [np.array([[ids[w]] for w in text.split()]) for text, _ in corpus]
y = [np.array([names.index(t) for t in tags.split()]) for _, tags in corpus]

brill = BrillTagger(templates=((("tag", -1),), ((0, -1),)), min_gain=1).fit(X, y)
print(brill.format_rules(names, {0: words}))
sentence = np.array([[ids.get(w, -1)] for w in "the can swim".split()])
print([names[i] for i in brill.predict([sentence])[0]])
#   1. AUX -> NOUN if tag[-1]=DET  (gain 2)
# ['DET', 'NOUN', 'VERB']
```

The word "can" is most often an AUX, so the initial tagger labels it AUX. The one rule corrects it after a determiner.

### When to choose it

| Choose `BrillTagger` when | Choose a different tagger when |
| :--- | :--- |
| A person must read, check or edit the model | You need the best accuracy: use `LinearChainCRF` with good features |
| You want to correct the errors of a tagger that you have | You need probabilities: `BrillTagger` has no `predict_scores` or `emissions` |
| You move a model to or from NLTK | You have hashed feature ids: a rule on a hashed id is not readable |

The table gives test accuracy on the UD English EWT treebank: 204,578 training tokens, 17 labels, 300 rules.

| Tagger | All words | Unknown words |
| :--- | ---: | ---: |
| Most frequent label of each word | 86.2% | 30.8% |
| `BrillTagger`, default templates | 89.1% | 32.8% |
| NLTK `BrillTagger`, `brill24` | 89.1% | 32.7% |
| `BrillTagger`, default templates, `cv=5` | 89.9% | 42.9% |
| `BrillTagger` with suffix and shape templates, `cv=5` | 92.1% | 59.8% |
| `HMMTagger` with suffix and shape slots | 91.7% | 64.5% |
| `BrillTagger` on that `HMMTagger`, `cv=5` | 93.0% | 67.0% |
| `LinearChainCRF` | 93.5% | 75.2% |

The taggers do not read the same features. The default templates read only words and labels. In the benchmark, `HMMTagger` also has two suffix slots and a shape slot for unknown words. `LinearChainCRF` also reads the words before and after each token.

The two learners start from different labels for a word whose most frequent labels tie: nupyml takes the lowest label and NLTK the first that it counted, so some gains differ; from equal initial labels, the first 10 rules and their gains are equal.

`benchmarks/brill_tagger.py` makes these figures, and `benchmarks/results/brill_tagger.json` holds them with the times. The NLTK row needs NLTK; the script fits and tags it with `nltk.BrillTaggerTrainer` and `tag_sents`.

### Prediction speed

NLTK is faster than nupyml when a call has one sentence. `benchmarks/brill_speed.py` applies one set of 300 rules with both libraries to the 2,077 test sentences of EWT, on one CPU thread. It alternates the runs and takes the median CPU time of five.

| Call | Tokens a second |
| :--- | ---: |
| NLTK `tag`, one sentence | 51,000 |
| nupyml `predict`, one sentence | 14,000 |
| nupyml `predict`, all sentences in one call | 840,000 |

The nupyml figures start from word ids. To encode the words takes less than 1% of the time of a call with one sentence. Give `predict` many sentences at once when you can.

### Initial tagger

`base=None` gives each word id its most frequent label, and an unknown word the most frequent label of all. `base` can be any sequence tagger. `fit` trains a clone of it, so the object that you pass stays unfitted.

The rules learn from the errors of the initial tagger on the training tokens. A base that is fitted on the same tokens makes few errors there, so the rules see little of the errors that it makes on new text. Set `cv` to 2 or more: the rules then learn from out-of-fold labels, and the final base is fitted on all sentences. Sentence `i` is in fold `i % cv`.

### Templates

A template is the shape of a rule: a tuple of conditions `(feature, offsets)`. The feature is `"tag"` or a slot number. The offsets are one offset or a tuple of offsets.

| Template | Rules that it allows |
| :--- | :--- |
| `(("tag", -1),)` | The label before is A |
| `(("tag", -1), ("tag", 1))` | The label before is A and the label after is B |
| `((0, -1),)` | The word before (slot 0) is W |
| `((0, (-2, -1)),)` | One of the two words before is W |
| `((1, 0), ("tag", -1))` | Slot 1 of the token is S and the label before is A |

`templates=None` gives `default_templates(word_slot)`: 24 templates over words and labels, the set that NLTK calls `brill24`. To correct unknown words, add templates on the slots that hold suffix or shape ids.

### Rules

A rule applies to all its sites at once: the conditions are read before the rule changes a label. A position outside the sentence and an id of -1 never match. `rules_` is a list of `(from, to, conditions, gain)`, in the order of use. A condition is `(feature, offsets, value)`. The gain is the weight of the errors that the rule fixes on the training set, minus the weight of the errors that it makes. A tie takes the first template, then the lowest old label, the lowest condition values and the lowest new label.

`max_rules`, `min_gain` and `min_accuracy` stop the learner. `min_accuracy` is the smallest `fixed / (fixed + broken)` of a rule.

### Limits

- The word alone cannot correct the `base=None` labels: each word id already has its most frequent label.
- A rule reads ids, so it cannot test a string. Put each property of a word that a rule must test in its own slot.
- The learner keeps one count for each combination of values that the corpus has. More templates and wider windows need more memory.
- `to_onnx` does not export a `BrillTagger`.
- A tagger from `to_nltk` keeps only the gains of the rules as training statistics, so `print_template_statistics` of NLTK raises `KeyError`. The tags are correct.

## Move a model from or to NLTK

`nupyml.export.from_nltk` reads an NLTK `BrillTagger`, and `nupyml.export.to_nltk` writes one. Neither imports NLTK. The exchange form is the JSON of `nltk.jsontags`.

```python
from nupyml.export import from_nltk, to_nltk

text = to_nltk(brill, ids, names)
tagger, vocabulary, labels = from_nltk(text)
out = tagger.predict(vocabulary.encode([["the", "can", "swim"]]))[0]
print([labels[i] for i in out])
# ['DET', 'NOUN', 'VERB']
```

| Direction | Call |
| :--- | :--- |
| Live NLTK object to nupyml | `from_nltk(nltk_tagger)` |
| NLTK JSON (text, parsed dict or file path) to nupyml | `from_nltk(Path("model.json"))` |
| nupyml to NLTK | `json.loads(to_nltk(tagger, vocabulary, labels), cls=nltk.jsontags.JSONTaggedDecoder)` |

A pickled NLTK model runs code when it loads, so nupyml never reads a pickle. For a pickle that you trust, run `python tools/brill_pickle_to_json.py model.pkl model.json` with NLTK installed, then read the JSON file.

`vocabulary` is an `NltkVocabulary`: the ids of the words, and the ids of the suffixes for a tagger with an `AffixTagger`. `vocabulary.encode(sentences)` makes `X` from lists of words. Save it with `nupyml.save`, in a file next to the tagger.

These parts convert: `DefaultTagger`, `UnigramTagger`, `BigramTagger`, `TrigramTagger`, `NgramTagger` with `n` up to 3, one `AffixTagger`, and rules on `Word` and `Pos`. The converted tagger holds them in `chain_` and `default_label_`.

These parts do not convert, and raise `ValueError`:

- From NLTK: `RegexpTagger`, classifier taggers, other features, a second `AffixTagger`, and a chain with no `DefaultTagger` at its end.
- To NLTK: a tagger with a `base`, a rule on a slot other than the word, and a word or a label with no name.

`fit` on a converted tagger starts again with the `base=None` initial tagger. It does not train the NLTK chain.

## Reference

| Topic | Where to read |
| :--- | :--- |
| Export a fitted tagger | [Export taggers](11-export-taggers.md) |
| The dynamic programs (Viterbi, forward-backward) | `nupyml/sequence/_chain.py` |
| Recurrent layers and `lengths` | [Neural networks](03-neural-networks.md#sequences-of-different-lengths) |
| Every class and its signature | [nupyml.sequence](api/sequence.md), [nupyml.nn](api/nn.md) |

---
[← Statistics and inference](08-statistics.md) · [Home](index.md) · [Export to ONNX →](10-export-onnx.md)
