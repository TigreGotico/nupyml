# nupyml.text
<!-- agent-hint
covers: public classes and functions of nupyml.text, with signatures
source: nupyml/text/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AhoCorasick` | class | `(patterns=None)` | Match MANY patterns in one pass with an automaton (Aho & Corasick, 1975). |
| `FastTextClassifier` | class | `(dim=100, epochs=5, lr=0.1, word_ngrams=1, min_n=0, max_n=0, bucket=100000, min_count=1, shuffle=True, random_state=None)` | The fastText linear text classifier (Joulin et al., 2016). |
| `GzipClassifier` | class | `(n_neighbors=3)` | Nearest neighbours under the gzip compression distance (Jiang et al., 2023). |
| `HeLI` | class | `(n_max=6, cut_off=120000, penalty=6.6, switch_penalty=1.0)` | Identify the language of a text, and of each word in it (Jauhiainen, |
| `KneserNeyLM` | class | `(discount=0.75)` | The n-gram smoothing that counts CONTEXTS, not occurrences (Kneser & Ney). |
| `LangID` | class | `(max_order=4, n_features=300, max_candidates=15000, alpha=1.0)` | Identify a language from chosen byte n-grams (Lui and Baldwin, 2012). |
| `LanguageDetector` | class | `(n=3, method='bayes')` | Identify a language from CHARACTER n-grams (Dunning, 1994; Cavnar & Trenkle, 1994). |
| `LevenshteinAutomaton` | class | `(pattern, max_edits=1)` | Accept every word within ``max_edits`` edits of ``pattern`` (Schulz & Mihov, 2002). |
| `LevenshteinDictionary` | class | `(words)` | Find each word of a list within ``k`` edits of a query (Schulz & Mihov, 2002). |
| `LexRank` | class | `(threshold=0.1)` | TextRank with TF-IDF cosine and a threshold graph (Erkan & Radev, 2004). |
| `ModifiedKneserNeyLM` | class | `(n=3, fallback_discounts=(0.5, 1.0, 1.5))` | An n-gram language model with modified Kneser-Ney smoothing. |
| `PLSA` | class | `(n_topics=10, max_iter=50, tol=0.0001, random_state=None)` | Topics as a PROBABILISTIC factorisation of the term matrix (Hofmann, 1999). |
| `SpellCorrector` | class | `()` | Fix typos with a noisy-channel edit model (Kernighan, Church & Gale, 1990). |
| `TextRank` | class | `()` | Summarise by PageRank over a sentence-similarity graph (Mihalcea, 2004). |
| `UnigramTokenizer` | class | `(vocab_size=100, max_piece_len=6, n_iter=8, seed_size=400)` | Learn a subword vocabulary by EM over a lattice (Kudo, 2018). |
| `YarowskyDecisionList` | class | `(target=None, window=20, alpha=0.1, strip_accents=True)` | Decision list for an ambiguous word (Yarowsky, 1994). |
| `beam_search` | function | `(score_fn, start, vocab, max_len, beam_width=3, eos=None, length_penalty=0.0)` | Decode a high-probability sequence without a full search (classic). |
| `bleu` | function | `(reference, candidate, max_n=4, smoothing=None)` | Modified n-gram PRECISION with a brevity penalty (Papineni, 2002). |
| `c99` | function | `(sentences, n_segments=None, window=11, c=1.2, stop_words=(), stemmer=None)` | The sentences at which a new topic starts (Choi, 2000). |
| `c_value` | function | `(frequencies)` | Score multi-word term candidates by C-value (Frantzi et al., 2000). |
| `chrf` | function | `(reference, candidate, max_n=6, beta=2.0)` | Character n-gram F-score, which tolerates inflected forms (Popović, 2015). |
| `cologne_phonetics` | function | `(word)` | The Cologne phonetics key of a German name (Postel, 1969). |
| `double_metaphone` | function | `(word, max_length=4)` | Two sound keys of a name, ``(primary, alternate)`` (Philips, 2000). |
| `find_ngram` | function | `(sequence, array, ngram)` | Start positions of ``ngram`` in ``sequence``, ascending. |
| `good_turing_smoothing` | function | `(counts)` | Simple Good-Turing estimate of the unseen mass and of each seen item. |
| `ipa_segments` | function | `(text)` | Cut an IPA transcription into sounds, each with its diacritics. |
| `log_likelihood_ratio` | function | `(corpus_a, corpus_b)` | Words whose frequency differs between two corpora (Dunning, 1993). |
| `log_odds_dirichlet` | function | `(corpus_a, corpus_b, prior=0.01)` | Log-odds of each word between two corpora, with a prior (Monroe et al., 2008). |
| `luhn_scores` | function | `(sentences, stop_words=(), min_count=2, max_gap=4, stemmer=None)` | A score for each sentence from its clusters of significant words. |
| `luhn_summary` | function | `(sentences, k=3, stop_words=(), min_count=2, max_gap=4, stemmer=None)` | The ``k`` best sentences by ``luhn_scores``, in the order of the document. |
| `metaphone` | function | `(word)` | Phonetic code that handles English spelling rules (Philips, 1990). |
| `meteor` | function | `(reference, candidate, alpha=0.9, gamma=0.5, beta=3.0)` | Score with a RECALL bias and a fragmentation penalty (Banerjee & Lavie, 2005). |
| `nearest_names` | function | `(query, names, n=1, indel=0.5, normalize=True)` | The ``n`` names that sound nearest to ``query``, as ``(name, distance)``. |
| `normalized_compression_distance` | function | `(x, y)` | Normalised compression distance of two texts, with gzip. |
| `number_to_words` | function | `(n, language, gender='m')` | The cardinal number ``n`` in words. |
| `nysiis` | function | `(word, max_length=6)` | The NYSIIS key of a name (Taft, 1970). |
| `phone_distance` | function | `(a, b)` | Distance in [0, 1] between two sounds, each one IPA segment. |
| `phonetic_distance` | function | `(a, b, indel=0.5, normalize=False)` | Weighted edit distance between two words in IPA. |
| `pmi_collocations` | function | `(corpus, min_count=2, top_k=10)` | Find word pairs that go together MORE than chance (Church & Hanks, 1990). |
| `porter_stem` | function | `(word)` | The Porter stem of an English word (Porter, 1980). |
| `rake_keywords` | function | `(text, top_k=5, stopwords=None)` | Extract keyphrases from word co-occurrence, no training (Rose et al., 2010). |
| `rouge_l` | function | `(reference, candidate, beta=1.2)` | LCS-based F-measure -- rewards in-order overlap (Lin, 2004). |
| `rouge_n` | function | `(reference, candidate, n=1)` | Recall-oriented n-gram overlap for summarisation (Lin, 2004). |
| `rslp_stem` | function | `(word)` | The RSLP stem of a Portuguese word (Orengo and Huyck, 2001). |
| `simplified_lesk` | function | `(context, senses, stop_words=())` | The sense whose definition shares the most words with the context. |
| `snowball_stem` | function | `(word, language)` | The Snowball stem of a word (Porter, 2001, "Snowball: a language for |
| `soundex` | function | `(word)` | Encode a name by how it SOUNDS, so spellings collide (Russell, 1918). |
| `suffix_array` | function | `(sequence)` | Start positions of the suffixes of ``sequence``, in sorted order. |
| `text_tiling` | function | `(text, block_size=10, gap_step=5, smoothing=1)` | Split a document at TOPIC shifts by lexical cohesion (Hearst, 1997). |
| `translation_edit_rate` | function | `(reference, hypothesis, max_shift_words=10, max_words=100)` | Translation edit rate (TER): lower is better, 0 is an exact match. |
| `word_movers_distance` | function | `(doc1, doc2, embeddings, reg=0.0)` | Document distance as optimal transport over word embeddings (Kusner, 2015). |
| `words_to_number` | function | `(text, language)` | The integer that ``text`` says, or ``ValueError`` if it says none. |
| `yake_keywords` | function | `(text, top_k=10, ngram=3, window=1, stopwords=None, dedup=0.9, min_length=3)` | Rank keyphrases from STATISTICAL features, unsupervised (Campos et al., 2020). |

---
[← nupyml.tensor](tensor.md) · [Home](../index.md) · [nupyml.timeseries →](timeseries.md)
