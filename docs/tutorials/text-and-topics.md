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
| `ModifiedKneserNeyLM` | Model of any order with [modified Kneser-Ney smoothing](#modified-kneser-ney-language-model) |
| `UnigramTokenizer` | A SentencePiece-style subword tokeniser |
| `TextRank`, `LexRank` | Extractive summarisation. PageRank over a sentence graph |
| `text_tiling` | Topic segmentation |
| `rake_keywords`, `pmi_collocations`, `yake_keywords` | Keyphrase extraction |
| `beam_search` | Beam-search decoding |
| `SpellCorrector` | A noisy channel. The most frequent word wins, or the errors come from `(typo, word)` pairs |
| `word_movers_distance` | Optimal transport over word embeddings |
| `bleu`, `rouge_n`, `rouge_l`, `chrf`, `meteor` | Generation metrics. `meteor` matches exact words and takes the alignment with the fewest chunks |
| `PLSA`, `AhoCorasick`, `soundex`, `metaphone`, `LanguageDetector`, `good_turing_smoothing` | Topics by EM, multi-pattern matching, phonetic codes, language identification and smoothing |

The functions of `text` that take a string split it into words in the same way. A word is a run of letters of any script, in lower case, with its accents. An apostrophe belongs to a word only between letters, so `don't` and `d'água` stay whole. The typographic apostrophe counts as `'`. A mark at the start or the end of a word is read as a quotation mark: `'deposit'` gives `deposit`, and `dogs'` gives `dogs`. The two Unicode spellings of an accented letter give the same word. `yake_keywords` also keeps hyphens. Text without spaces between words, such as Chinese or Thai, gives one word for each run of letters, so split it first.

`soundex` and `metaphone` are defined on the English alphabet only. They read an accented letter as its base letter and skip a letter that has none.

## Scores for one sentence

`bleu` is defined over a corpus. For one sentence, one n-gram order with no match gives 0. `smoothing` selects a method of Chen and Cherry (2014), from 1 to 7. `chrf` compares character n-grams, so it gives credit for a shared stem.

```python
from nupyml.text import bleu, chrf

reference, candidate = "o gato sentou no tapete", "o gato está no tapete"
print(round(bleu(reference, candidate), 3), round(bleu(reference, candidate, smoothing=2), 3))
print(round(chrf("кот сидит на коврике", "кот сидел на ковре"), 3))
# 0.0 0.447
# 0.484
```

## Smoothed counts and phonetic keys

`good_turing_smoothing` gives a part of the probability to the items that did not occur. `metaphone` gives an English sound key.

```python
from nupyml.text import good_turing_smoothing, metaphone

p0, p = good_turing_smoothing({"gato": 3, "pato": 2, "sapo": 1, "rato": 1})
print(round(p0, 3), round(p0 + sum(p.values()), 3))
print(metaphone("knight"), metaphone("night"))
# 0.286 1.0
# NT NT
```

`beam_search` returns the most probable sequence that it finds, which favours short output. `length_penalty` sets the `alpha` of the length normalisation of Wu et al. (2016). They use 0.2 in their experiments.

## Modified Kneser-Ney language model

`ModifiedKneserNeyLM` gives the probability of a word after the words before it. It has a different discount for a count of 1, of 2 and of 3 or more, at each order. Use it to choose between candidate texts: the text with the higher probability is the more usual one. For letters in place of words, give each word as a list of letters.

```python
from nupyml.text import ModifiedKneserNeyLM

sentences = ["turn the light on", "turn the radio on", "turn the light off"]
lm = ModifiedKneserNeyLM(n=3).fit([s.split() for s in sentences])
heard = ["turn the light on", "turn the night on"]
print(max(heard, key=lambda s: lm.log_prob(s.split())))  # turn the light on
```

A small text does not give all the discounts. `fallback_orders_` names the orders that use `fallback_discounts`.

The taggers are in `sequence`. See [Sequence labelling](../09-sequence-labelling.md).

`rake_keywords` and `yake_keywords` have a short English list of stopwords, so give `stopwords` for each other language.

`LanguageDetector` compares the probability of character n-grams. With `method="rank"` it compares lists of the most frequent n-grams, as in the paper of Cavnar and Trenkle.

---
[← Anomaly detection and drift](anomaly-and-drift.md) · [Home](../index.md) · [Multi-label and active learning →](multilabel-and-active.md)
