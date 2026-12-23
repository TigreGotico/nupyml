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
| `YarowskyDecisionList` | Picks the form or sense of an ambiguous word from the words near it |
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

## Ambiguous words and lost accents

`YarowskyDecisionList` picks one form of a word, such as `esta` or `está`, for text with no accents. Train it on correct text: it removes the accents from the clues itself. Each clue is a word or a word pair near the target. The strongest clue in the text decides alone, so `rules_` shows the reason for each answer. Give `target` for the word to decide. A text that holds it more than one time needs the pair `(text, k)`. Set `window` to 3 or 4 for a choice that depends on grammar, and to 20 or more for a choice that depends on the topic.

```python
from nupyml.text import YarowskyDecisionList

texts = ["en esta casa", "en esta calle", "él está aquí", "ella está aquí"]
forms = ["esta", "esta", "está", "está"]
model = YarowskyDecisionList(target="esta").fit(texts, forms)
print(*model.predict(["esta casa", "nadie esta aqui"]))
print(model.rules_[0][:3])
# esta está
# ('-1', ('en',), 'esta')
```

`beam_search` returns the most probable sequence that it finds, which favours short output. `length_penalty` sets the `alpha` of the length normalisation of Wu et al. (2016). They use 0.2 in their experiments.

The taggers are in `sequence`. See [Sequence labelling](../09-sequence-labelling.md).

---
[← Anomaly detection and drift](anomaly-and-drift.md) · [Home](../index.md) · [Multi-label and active learning →](multilabel-and-active.md)
