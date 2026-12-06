# Text, Topic Models & NLP

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.text` — tested in `test/test_text.py`

- `KneserNeyLM` — The n-gram smoothing that counts CONTEXTS, not occurrences (Kneser & Ney).
- `TextRank` — Summarise by PageRank over a sentence-similarity graph (Mihalcea, 2004).
- `LexRank` — TextRank with TF-IDF cosine and a threshold graph (Erkan & Radev, 2004).
- `rake_keywords` — Extract keyphrases from word co-occurrence, no training (Rose et al., 2010).
- `MEMM` — A discriminative sequence tagger: maximum-entropy + Markov (McCallum, 2000).
- `UnigramTokenizer` — Learn a subword vocabulary by EM over a lattice (Kudo, 2018).
- `beam_search` — Decode a high-probability sequence without a full search (classic).
- `word_movers_distance` — Document distance as optimal transport over word embeddings (Kusner, 2015).
- `AveragedPerceptronTagger` — A fast discriminative sequence tagger with weight averaging (Collins, 2002).
- `bleu` — Modified n-gram PRECISION with a brevity penalty (Papineni, 2002).
- `rouge_n` — Recall-oriented n-gram overlap for summarisation (Lin, 2004).
- `rouge_l` — LCS-based F-measure -- rewards in-order overlap (Lin, 2004).
- `text_tiling` — Split a document at TOPIC shifts by lexical cohesion (Hearst, 1997).
- `pmi_collocations` — Find word pairs that go together MORE than chance (Church & Hanks, 1990).
- `SpellCorrector` — Fix typos with a noisy-channel edit model (Norvig, 2007).
- `chrf` — Character n-gram F-score -- robust to morphology (Popović, 2015).
- `meteor` — Score with a RECALL bias and a fragmentation penalty (Banerjee & Lavie, 2005).
- `HMMTagger` — The generative counterpart of the MEMM: an HMM part-of-speech tagger.
- `PLSA` — Topics as a PROBABILISTIC factorisation of the term matrix (Hofmann, 1999).
- `AhoCorasick` — Match MANY patterns in one pass with an automaton (Aho & Corasick, 1975).
- `soundex` — Encode a name by how it SOUNDS, so spellings collide (Russell, 1918).
- `metaphone` — Phonetic code that handles English spelling rules (Philips, 1990).
- `yake_keywords` — Rank keyphrases from STATISTICAL features, unsupervised (Campos et al., 2018).
- `LanguageDetector` — Identify a language from CHARACTER n-grams (Cavnar & Trenkle, 1994).
- `good_turing_smoothing` — Estimate probability of the UNSEEN from the count of singletons (Good, 1953).

## `nupyml.topic` — tested in `test/test_topic.py`

- `LatentDirichletAllocation` — Discover topics in a corpus of tokenised documents.
- `topic_coherence` — UMass coherence: do a topic's top words actually CO-OCCUR in the corpus?
- `LatentSemanticAnalysis` — Topic extraction by truncated SVD of a tf-idf matrix.
- `BM25` — Rank documents by relevance to a query.
- `Doc2Vec` — Learn a vector per document by predicting the words it contains.
- `NGramLanguageModel` — An n-gram language model with add-k or Kneser-Ney smoothing.
- `textrank_keywords` — Extract keywords by running PageRank on a word CO-OCCURRENCE graph.
- `textrank_summary` — Extractive summarisation: PageRank over a sentence-SIMILARITY graph.
- `SIFEmbedding` — Smooth Inverse Frequency sentence embeddings (Arora et al., 2017).

## `nupyml.embed` — tested in `test/test_embeddings2.py`

- `Word2Vec` — Skip-gram with negative sampling: predict a word's neighbours.
- `GloVe` — Global Vectors: factor the log co-occurrence matrix.
- `BPETokenizer` — Byte-Pair Encoding: merge the most frequent adjacent pair, repeatedly.
- `WordPieceTokenizer` — WordPiece: like BPE, but merge by LIKELIHOOD gain, not raw frequency.
- `CategoricalVectorizer` — One-hot encode a list of categorical feature DICTS.
- `LabelGuidedEmbeddings` — Embed categorical dicts via a label-trained MLP's hidden layer.
- `EntityEmbeddingEncoder` — Learned dense vectors for high-cardinality categorical COLUMNS.
- `ppmi_svd` — Count-based word vectors: PPMI matrix truncated by SVD.
- `Item2Vec` — word2vec's skip-gram applied to ITEM sets (Barkan & Koenigstein, 2016).
- `FastText` — Word vectors from character n-grams -- OOV-robust (Bojanowski et al., 2017).
- `PoincareEmbedding` — Embed a HIERARCHY in HYPERBOLIC space (Nickel & Kiela, 2017).
- `StarSpace` — Embed EVERYTHING into one space and compare by similarity (Wu et al., 2018).
- `LSHIndex` — Find near neighbours WITHOUT comparing to everything (Indyk & Motwani, 1998).
- `feature_hashing` — Vectorise arbitrary features into a fixed size by HASHING (Weinberger, 2009).
- `struc2vec` — Embed nodes by their structural ROLE, not their location (Ribeiro, 2017).
- `metapath2vec` — Embed a HETEROGENEOUS graph by walking typed paths (Dong et al., 2017).
- `GraphWave` — Embed a node's structural ROLE from heat diffusion (Donnat et al., 2018).
- `NetMF` — DeepWalk/node2vec are secretly MATRIX FACTORISATION (Qiu et al., 2018).
- `HashEmbedding` — Embed an UNBOUNDED vocabulary into a fixed pool (Tito Svenstrup, 2017).
- `HNSW` — A navigable graph index for fast approximate nearest neighbours
- `GraRep` — Preserve k-STEP proximity, one order at a time (Cao et al., 2015).
- `HOPE` — High-Order Proximity preserved Embedding, asymmetry and all (Ou et al., 2016).
- `PersonalizedPageRankEmbedding` — Embed a node by WHERE a walk from it lands (Tsitsulin et al., 2018).
- `IVFPQIndex` — Coarse partitioning + product quantisation for billion-scale ANN (Jégou, 2011).
- `LorentzEmbedding` — Embed a HIERARCHY in hyperbolic space, the STABLE way (Nickel & Kiela, 2018).
- `SDNE` — Embed a graph with a DEEP autoencoder on its adjacency (Wang et al., 2016).
- `Sent2Vec` — A sentence embedding is the AVERAGE of learned word vectors (Pagliardini, 2018).
- `SphericalTextEmbedding` — Train word vectors on the SPHERE, where cosine is the native metric (Meng et al., 2019).

_Total public names on this page: 62._
