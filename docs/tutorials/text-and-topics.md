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
| `NGramLanguageModel`, `textrank_keywords`, `textrank_summary` | Language model and extraction |

## Language

| Name | Notes |
| :--- | :--- |
| `KneserNeyLM` | Kneser-Ney smoothing with continuation probabilities |
| `UnigramTokenizer` | A SentencePiece-style subword tokeniser |
| `TextRank`, `LexRank` | Extractive summarisation. PageRank over a sentence graph |
| `text_tiling` | Topic segmentation |
| `rake_keywords`, `pmi_collocations`, `yake_keywords` | Keyphrase extraction |
| `beam_search` | Beam-search decoding |
| `SpellCorrector` | The Norvig corrector. Its alphabet is that of the training text |
| `word_movers_distance` | Optimal transport over word embeddings |
| `bleu`, `rouge_n`, `rouge_l`, `chrf`, `meteor` | Generation metrics |
| `PLSA`, `AhoCorasick`, `soundex`, `metaphone`, `LanguageDetector`, `good_turing_smoothing` | Topics by EM, multi-pattern matching, phonetic codes, language identification and smoothing |
| `snowball_stem` | The Snowball stemmers of English, French, German, Italian, Portuguese and Spanish |
| `HeLI` | Language of a text and of each span, so that an English title is found in a Portuguese command |
| `number_to_words`, `words_to_number` | Cardinal numbers in English, Spanish and European and Brazilian Portuguese |

The functions of `text` that take a string split it into words in the same way. A word is a run of letters of any script, in lower case, with its accents and its apostrophes. The two Unicode spellings of an accented letter give the same word. `yake_keywords` also keeps hyphens. Text without spaces between words, such as Chinese or Thai, gives one word for each run of letters, so split it first.

`soundex` and `metaphone` are defined on the English alphabet only. They read an accented letter as its base letter and skip a letter that has none.

```python
from nupyml.text import HeLI, number_to_words, snowball_stem, words_to_number

print(number_to_words(1100, "pt-PT"), "|", words_to_number("vinte e três", "pt-PT"))
print(snowball_stem("cantavam", "portuguese"))
model = HeLI().fit(["toca uma música na sala", "play the dark side of the moon"],
                   ["pt", "en"])
print(model.spans("toca the dark side of the moon na sala"))
# mil e cem | 23
# cant
# [('toca', 'pt'), ('the dark side of the moon', 'en'), ('na sala', 'pt')]
```

To decode the output of a CTC speech network, use `nn.CTCBeamSearch`. It takes a language model and a list of names to favour.

The taggers are in `sequence`. See [Sequence labelling](../09-sequence-labelling.md).

---
[← Anomaly detection and drift](anomaly-and-drift.md) · [Home](../index.md) · [Multi-label and active learning →](multilabel-and-active.md)
