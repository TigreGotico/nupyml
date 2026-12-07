# nupyml.topic
<!-- agent-hint
covers: public classes and functions of nupyml.topic, with signatures
source: nupyml/topic/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 3 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BM25` | class | `(k1=1.5, b=0.75)` | Rank documents by relevance to a query. |
| `Doc2Vec` | class | `(n_dim=50, negative=5, learning_rate=0.025, n_epochs=20, min_count=1, random_state=None)` | Learn a vector per document by predicting the words it contains. |
| `LatentDirichletAllocation` | class | `(n_topics=10, alpha=0.1, beta=0.01, n_iter=200, random_state=None)` | Discover topics in a corpus of tokenised documents. |
| `LatentSemanticAnalysis` | class | `(n_topics=10)` | Topic extraction by truncated SVD of a tf-idf matrix. |
| `NGramLanguageModel` | class | `(n=2, smoothing='kneser_ney', k=1.0, discount=0.75)` | An n-gram language model with add-k or Kneser-Ney smoothing. |
| `SIFEmbedding` | class | `(a=0.001)` | Smooth Inverse Frequency sentence embeddings (Arora et al., 2017). |
| `textrank_keywords` | function | `(tokens, window=4, top_k=5, damping=0.85)` | Extract keywords by running PageRank on a word CO-OCCURRENCE graph. |
| `textrank_summary` | function | `(sentences, top_k=3, damping=0.85)` | Extractive summarisation: PageRank over a sentence-SIMILARITY graph. |
| `topic_coherence` | function | `(topics, documents, top_n=10)` | UMass coherence: do a topic's top words actually CO-OCCUR in the corpus? |

---
[← nupyml.timeseries](timeseries.md) · [Home](../index.md) · [nupyml.tree →](tree.md)
