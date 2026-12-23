# Text, topics and language models
<!-- agent-hint
covers: the topic and text packages: topic models, ranking, language models, taggers and generation metrics
source: nupyml/topic/, nupyml/text/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: multilabel-and-active.md
-->

`topic` holds topic models, ranking and document embeddings. `text` holds language models, taggers and metrics for generated text.

## Example

```python
from nupyml.topic import BM25

docs = [["red", "apple", "pie"], ["green", "apple"], ["blue", "sky"]]
bm25 = BM25().fit(docs)
print(bm25.score(["apple"]).round(3))
# [0.416 0.502 0.   ]
```

## Topic models and ranking

| Name | Notes |
| :--- | :--- |
| `LatentDirichletAllocation` | Collapsed Gibbs sampling |
| `LatentSemanticAnalysis` | Truncated SVD of tf-idf |
| `BM25` | Ranking with term-frequency saturation and length normalisation |
| `Doc2Vec` | PV-DBOW document vectors |
| `SIFEmbedding` | Sentence embeddings |
| `topic_coherence` | UMass coherence for scoring topics |
| `NGramLanguageModel`, `textrank_keywords`, `textrank_summary` | Language model of any order with add-k or interpolated Kneser-Ney smoothing, and extraction |

## Language

| Name | Notes |
| :--- | :--- |
| `KneserNeyLM` | Bigram model of plain sentences with the same Kneser-Ney smoothing |
| `UnigramTokenizer` | A SentencePiece-style subword tokeniser |
| `TextRank`, `LexRank` | Extractive summarisation. PageRank over a sentence graph |
| `text_tiling` | Topic segmentation |
| `rake_keywords`, `pmi_collocations`, `yake_keywords` | Keyphrase extraction |
| `beam_search` | Beam-search decoding |
| `SpellCorrector` | The Norvig corrector. Its alphabet is that of the training text |
| `word_movers_distance` | Optimal transport over word embeddings |
| `bleu`, `rouge_n`, `rouge_l`, `chrf`, `meteor` | Generation metrics. `meteor` matches exact words and takes the alignment with the fewest chunks |
| `PLSA`, `AhoCorasick`, `soundex`, `metaphone`, `LanguageDetector`, `good_turing_smoothing` | Topics by EM, multi-pattern matching, phonetic codes, language identification and smoothing |
| `FastTextClassifier` | A label for a short text, from the average of word, word n-gram and letter n-gram vectors |

The functions of `text` that take a string split it into words in the same way. A word is a run of letters of any script, in lower case, with its accents and its apostrophes. The two Unicode spellings of an accented letter give the same word. `yake_keywords` also keeps hyphens. Text without spaces between words, such as Chinese or Thai, gives one word for each run of letters, so split it first.

`soundex` and `metaphone` are defined on the English alphabet only. They read an accented letter as its base letter and skip a letter that has none.

## Classify short texts

`FastTextClassifier` is the text classifier of fastText (Joulin et al., 2016). Use it for intent, language or topic labels when training must be fast. It averages the vectors of the features of a text and applies a softmax layer to the average. The letter n-grams (`min_n`, `max_n`) give a vector to a part of a word that training never saw. The word n-grams (`word_ngrams`) keep some of the word order.

```python
from nupyml.text import FastTextClassifier

texts = ["turn on the light", "switch off the lamp", "play some music", "put on a song"]
intents = ["light", "light", "music", "music"]
clf = FastTextClassifier(dim=10, epochs=50, lr=0.5, min_n=3, max_n=5, random_state=0)
clf.fit(texts, intents)
print(clf.predict(["play a song", "lights on"]))
# ['music' 'light']
```

It splits a string at white space and keeps case and punctuation, so prepare the text in the same way for `fit` and `predict`.

The taggers are in `sequence`. See [Sequence labelling](../09-sequence-labelling.md).

---
[← Anomaly detection and drift](anomaly-and-drift.md) · [Home](../index.md) · [Multi-label and active learning →](multilabel-and-active.md)
