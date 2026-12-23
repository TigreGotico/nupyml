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
| `SpellCorrector` | A noisy channel. The most frequent word wins, or the errors come from `(typo, word)` pairs |
| `LevenshteinDictionary`, `LevenshteinAutomaton` | Exact search for the words within k edits of a query |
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

## Fuzzy search in a word list

`LevenshteinDictionary` lists each entry of a word list within k edits of a query. Use it to match a misheard name, song or place to a known one. The answer is exact. The search walks a trie of the entries with a Levenshtein automaton and leaves a branch when no entry in it can match.

```python
from nupyml.text import LevenshteinDictionary

places = LevenshteinDictionary(["lisbon", "lisburn", "london", "leiden"])
print(places.search("lisbn", max_edits=2))
# [('lisbon', 1), ('lisburn', 2)]
```

An edit is one insertion, deletion or substitution of a character, so two swapped characters are two edits. The search compares characters as they are. Fold the case and normalise Unicode in the entries and in the query when that is necessary. `LevenshteinAutomaton` is the automaton of one query, for a search over your own structure.

The taggers are in `sequence`. See [Sequence labelling](../09-sequence-labelling.md).

`rake_keywords` and `yake_keywords` have a short English list of stopwords, so give `stopwords` for each other language.

`LanguageDetector` compares the probability of character n-grams. With `method="rank"` it compares lists of the most frequent n-grams, as in the paper of Cavnar and Trenkle.

---
[← Anomaly detection and drift](anomaly-and-drift.md) · [Home](../index.md) · [Multi-label and active learning →](multilabel-and-active.md)
