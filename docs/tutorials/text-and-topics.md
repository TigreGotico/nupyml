# Text, topics and language models
<!-- agent-hint
covers: the topic and text packages: topic models, ranking, stems, sound keys, term statistics, language identification, language models and generation metrics
source: nupyml/topic/, nupyml/text/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: multilabel-and-active.md
-->

`topic` holds topic models, ranking and document embeddings. `text` holds language models, word tools for search, summaries and metrics for generated text.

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
| `BM25Plus`, `BM25F` | `BM25` with a floor for long documents, and for documents with fields |
| `QueryLikelihood`, `rm3` | Ranking by a language model of each document, and query expansion from the best documents |
| `reciprocal_rank_fusion`, `maximal_marginal_relevance` | Join rankings, and reorder one so that its head does not repeat itself |
| `rocchio` | Move a query vector towards the relevant documents |
| `Doc2Vec` | PV-DBOW document vectors |
| `SIFEmbedding` | Sentence embeddings |
| `topic_coherence` | UMass coherence for scoring topics |
| `NGramLanguageModel`, `textrank_keywords`, `textrank_summary` | Language model of any order with add-k or interpolated Kneser-Ney smoothing, and extraction |

`rm3` expands a query with the words of the documents that answer it best. `reciprocal_rank_fusion` joins rankings by rank alone, so the scores of the rankers can have different scales.

```python
from nupyml.topic import (BM25, QueryLikelihood, reciprocal_rank_fusion, rm3)

docs = [d.split() for d in ("car engine repair", "automobile engine service",
                            "car car wash", "apple pie")]
model = QueryLikelihood(mu=10).fit(docs)
expanded = rm3(model, ["car"], n_docs=2, n_terms=3)
print(sorted(expanded, key=expanded.get, reverse=True))
fused = reciprocal_rank_fusion([BM25().fit(docs).rank(["car", "engine"]),
                                model.rank(expanded)])
print([int(i) for i, score in fused])
# ['car', 'wash', 'engine']
# [0, 2, 1, 3]
```

## Words: stems and sound keys

| Name | Notes |
| :--- | :--- |
| `rslp_stem` | Portuguese stems (RSLP, made for Brazilian Portuguese; it misses some European forms). The word needs its accents |
| `porter_stem` | English stems (Porter, as in the paper) |
| `snowball_stem` | The Snowball stemmers of English, French, German, Italian, Portuguese and Spanish |
| `cologne_phonetics` | Sound key for German |
| `nysiis`, `double_metaphone` | Sound keys for surnames; `double_metaphone` gives two |
| `phone_distance`, `phonetic_distance`, `nearest_names` | Distances between sounds, words and names in IPA |

A stemmer lets the forms of a word count as one. A sound key finds a name that was written by ear.

```python
from nupyml.text import (cologne_phonetics, double_metaphone, porter_stem,
                         rslp_stem, snowball_stem)

print([rslp_stem(w) for w in "os meninos cantavam canções bonitas".split()])
print(porter_stem("connections"), snowball_stem("cantavam", "portuguese"))
print([cologne_phonetics(n) for n in ("Müller", "Mueller", "Miller")])
print(double_metaphone("Schmidt"), double_metaphone("Smith"))
# ['os', 'menin', 'cant', 'cancao', 'bonit']
# connect cant
# ['657', '657', '657']
# ('XMT', 'SMT') ('SM0', 'XMT')
```

The RSLP rules come from Apache Lucene, and the Double Metaphone rules from Apache Commons Codec. The `NOTICE` file of the repository names both.

## Term statistics

| Name | Notes |
| :--- | :--- |
| `log_likelihood_ratio`, `log_odds_dirichlet` | The words that separate one corpus from another |
| `c_value` | Scores for terms of several words |
| `suffix_array`, `find_ngram` | Find and count any n-gram of a corpus |

```python
from nupyml.text import c_value, find_ngram, log_odds_dirichlet, suffix_array

ours = "o gato dorme e o gato come".split()
theirs = "o cão corre e o cão ladra".split()
ranked = log_odds_dirichlet(ours, theirs)
print(ranked[0][0], ranked[-1][0])
print(find_ngram(ours, suffix_array(ours), ["o", "gato"]))
terms = c_value({"basal cell carcinoma": 20, "cell carcinoma": 22})
print({term: round(score, 2) for term, score in terms.items()})
# gato cão
# [0 4]
# {'basal cell carcinoma': 31.7, 'cell carcinoma': 2.0}
```

## Word sense, summaries and segments

| Name | Notes |
| :--- | :--- |
| `simplified_lesk` | The sense whose definition shares the most words with the sentence |
| `luhn_scores`, `luhn_summary` | Extractive summary from clusters of frequent words |
| `c99` | The sentences at which a new topic starts |

These functions have no word lists of their own. Give the stop words of the language, and a stemmer such as `rslp_stem` where the function takes one.

```python
from nupyml.text import c99, luhn_summary, rslp_stem, simplified_lesk

senses = {"assento": "móvel comprido onde se sentam pessoas no jardim",
          "instituição": "empresa que guarda dinheiro e faz empréstimos"}
stop = "o a os no do de e que se onde".split()
print(simplified_lesk("Pedi dinheiro ao banco", senses, stop_words=stop))
text = ["O gato dorme.", "Hoje chove muito.", "Os gatos caçam ratos.",
        "O rato foge do gato."]
print(luhn_summary(text, k=2, stop_words=stop, stemmer=rslp_stem))
news = ["gato rato leite", "gato leite", "rato gato", "vela mar porto",
        "mar vela", "porto mar"]
print(c99(news, n_segments=2))
# instituição
# ['O gato dorme.', 'Os gatos caçam ratos.']
# [3]
```

## Language identification

`LangID` follows `langid.py`: naive Bayes on byte n-grams, kept when they tell the language and say little about the kind of text. No model ships with it. Fit it on your own texts, and give `domains` when the texts are of several kinds. `LanguageDetector` is the simpler model on character n-grams. `HeLI` scores each word, so it also gives the language of each part of a text and finds an English title in a Portuguese command.

```python
from nupyml.text import HeLI, LangID

texts = ["o gato não está em casa", "amanhã vou à praia",
         "el gato no está en casa", "mañana voy a la playa"]
model = LangID(n_features=100).fit(texts, ["pt", "pt", "es", "es"])
print(model.predict(["não vou", "no voy"]))
model = HeLI().fit(["toca uma música na sala", "play the dark side of the moon"],
                   ["pt", "en"])
print(model.spans("toca the dark side of the moon na sala"))
# ['pt' 'es']
# [('toca', 'pt'), ('the dark side of the moon', 'en'), ('na sala', 'pt')]
```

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
| `LevenshteinDictionary`, `LevenshteinAutomaton` | Exact search for the words within k edits of a query |
| `YarowskyDecisionList` | Picks the form or sense of an ambiguous word from the words near it |
| `word_movers_distance` | Optimal transport over word embeddings |
| `bleu`, `rouge_n`, `rouge_l`, `chrf`, `meteor`, `translation_edit_rate` | Generation metrics. `meteor` matches exact words and takes the alignment with the fewest chunks. For `translation_edit_rate`, lower is better |
| `GzipClassifier`, `normalized_compression_distance` | Classify and compare texts with a compressor, with no features |
| `PLSA`, `AhoCorasick`, `soundex`, `metaphone`, `LanguageDetector`, `good_turing_smoothing` | Topics by EM, multi-pattern matching, phonetic codes, language identification and smoothing |
| `number_to_words`, `words_to_number` | Cardinal numbers in English, Spanish and European and Brazilian Portuguese |
| `FastTextClassifier` | A label for a short text, from the average of word, word n-gram and letter n-gram vectors |

The functions of `text` that take a string split it into words in the same way. A word is a run of letters of any script, in lower case, with its accents. An apostrophe belongs to a word only between letters, so `don't` and `d'água` stay whole. The typographic apostrophe counts as `'`. A mark at the start or the end of a word is read as a quotation mark: `'deposit'` gives `deposit`, and `dogs'` gives `dogs`. The two Unicode spellings of an accented letter give the same word. `yake_keywords` also keeps hyphens. Text without spaces between words, such as Chinese or Thai, gives one word for each run of letters, so split it first.

`soundex` and `metaphone` are defined on the English alphabet only. They read an accented letter as its base letter and skip a letter that has none.

```python
from nupyml.text import number_to_words, words_to_number

print(number_to_words(1100, "pt-PT"), "|", words_to_number("vinte e três", "pt-PT"))
# mil e cem | 23
```

To decode the output of a CTC speech network, use `nn.CTCBeamSearch`. It takes a language model and a list of names to favour.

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

## Classify short texts

`FastTextClassifier` is the text classifier of fastText (Joulin et al., 2016). Use it for intent, language or topic labels. It averages the vectors of the features of a text and applies a softmax layer to the average. The letter n-grams (`min_n`, `max_n`) give a vector to a part of a word that training never saw. The word n-grams (`word_ngrams`) keep some of the word order.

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

## Fuzzy search in a word list

`LevenshteinDictionary` lists each entry of a word list within k edits of a query. Use it to match a misheard name, song or place to a known one. The answer is exact. The search walks a trie of the entries with a Levenshtein automaton and leaves a branch when no entry in it can match.

```python
from nupyml.text import LevenshteinDictionary

places = LevenshteinDictionary(["lisbon", "lisburn", "london", "leiden"])
print(places.search("lisbn", max_edits=2))
# [('lisbon', 1), ('lisburn', 2)]
```

An edit is one insertion, deletion or substitution of a character, so two swapped characters are two edits. The search compares characters as they are. Fold the case and normalise Unicode in the entries and in the query when that is necessary. `LevenshteinAutomaton` is the automaton of one query, for a search over your own structure.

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
