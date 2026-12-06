# nupyml.text
<!-- agent-hint
covers: public classes and functions of nupyml.text, with signatures
source: nupyml/text/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

11 classes and 14 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AhoCorasick` | class | `(patterns=None)` | Match MANY patterns in one pass with an automaton (Aho & Corasick, 1975). |
| `AveragedPerceptronTagger` | class | `(epochs=10, random_state=None)` | A fast discriminative sequence tagger with weight averaging (Collins, 2002). |
| `HMMTagger` | class | `()` | The generative counterpart of the MEMM: an HMM part-of-speech tagger. |
| `KneserNeyLM` | class | `(discount=0.75)` | The n-gram smoothing that counts CONTEXTS, not occurrences (Kneser & Ney). |
| `LanguageDetector` | class | `(n=3)` | Identify a language from CHARACTER n-grams (Cavnar & Trenkle, 1994). |
| `LexRank` | class | `(threshold=0.1)` | TextRank with TF-IDF cosine and a threshold graph (Erkan & Radev, 2004). |
| `MEMM` | class | `(lr=0.5, epochs=200, l2=0.001, random_state=None)` | A discriminative sequence tagger: maximum-entropy + Markov (McCallum, 2000). |
| `PLSA` | class | `(n_topics=10, max_iter=50, tol=0.0001, random_state=None)` | Topics as a PROBABILISTIC factorisation of the term matrix (Hofmann, 1999). |
| `SpellCorrector` | class | `()` | Fix typos with a noisy-channel edit model (Norvig, 2007). |
| `TextRank` | class | `()` | Summarise by PageRank over a sentence-similarity graph (Mihalcea, 2004). |
| `UnigramTokenizer` | class | `(vocab_size=100, max_piece_len=6, n_iter=8, seed_size=400)` | Learn a subword vocabulary by EM over a lattice (Kudo, 2018). |
| `beam_search` | function | `(score_fn, start, vocab, max_len, beam_width=3, eos=None)` | Decode a high-probability sequence without a full search (classic). |
| `bleu` | function | `(reference, candidate, max_n=4)` | Modified n-gram PRECISION with a brevity penalty (Papineni, 2002). |
| `chrf` | function | `(reference, candidate, max_n=6, beta=2.0)` | Character n-gram F-score -- robust to morphology (Popović, 2015). |
| `good_turing_smoothing` | function | `(counts)` | Estimate probability of the UNSEEN from the count of singletons (Good, 1953). |
| `metaphone` | function | `(word)` | Phonetic code that handles English spelling rules (Philips, 1990). |
| `meteor` | function | `(reference, candidate, alpha=0.9, gamma=0.5, beta=3.0)` | Score with a RECALL bias and a fragmentation penalty (Banerjee & Lavie, 2005). |
| `pmi_collocations` | function | `(corpus, min_count=2, top_k=10)` | Find word pairs that go together MORE than chance (Church & Hanks, 1990). |
| `rake_keywords` | function | `(text, top_k=5, stopwords=None)` | Extract keyphrases from word co-occurrence, no training (Rose et al., 2010). |
| `rouge_l` | function | `(reference, candidate, beta=1.2)` | LCS-based F-measure -- rewards in-order overlap (Lin, 2004). |
| `rouge_n` | function | `(reference, candidate, n=1)` | Recall-oriented n-gram overlap for summarisation (Lin, 2004). |
| `soundex` | function | `(word)` | Encode a name by how it SOUNDS, so spellings collide (Russell, 1918). |
| `text_tiling` | function | `(text, block_size=10, gap_step=5, smoothing=1)` | Split a document at TOPIC shifts by lexical cohesion (Hearst, 1997). |
| `word_movers_distance` | function | `(doc1, doc2, embeddings, reg=0.0)` | Document distance as optimal transport over word embeddings (Kusner, 2015). |
| `yake_keywords` | function | `(text, top_k=10, ngram=3, window=2)` | Rank keyphrases from STATISTICAL features, unsupervised (Campos et al., 2018). |
