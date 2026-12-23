# nupyml.topic
<!-- agent-hint
covers: public classes and functions of nupyml.topic, with signatures
source: nupyml/topic/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

9 classes and 7 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BM25` | class | `(k1=1.5, b=0.75)` | Rank documents by relevance to a query. |
| `BM25F` | class | `(weights=None, k1=1.2, b=0.75)` | BM25 for documents with several fields, such as title and body. |
| `BM25Plus` | class | `(k1=1.2, b=0.75, delta=1.0)` | BM25 with a lower bound on the gain of a matched term (Lv and Zhai, 2011). |
| `Doc2Vec` | class | `(n_dim=50, negative=5, learning_rate=0.025, n_epochs=20, min_count=1, random_state=None)` | Learn a vector per document by predicting the words it contains. |
| `LatentDirichletAllocation` | class | `(n_topics=10, alpha=0.1, beta=0.01, n_iter=200, random_state=None)` | Discover topics in a corpus of tokenised documents. |
| `LatentSemanticAnalysis` | class | `(n_topics=10)` | Topic extraction by truncated SVD of a tf-idf matrix. |
| `NGramLanguageModel` | class | `(n=2, smoothing='kneser_ney', k=1.0, discount=0.75)` | An n-gram language model with add-k or Kneser-Ney smoothing. |
| `QueryLikelihood` | class | `(mu=2000.0)` | Query likelihood with Dirichlet smoothing (Zhai and Lafferty, 2001). |
| `SIFEmbedding` | class | `(a=0.001)` | Smooth Inverse Frequency sentence embeddings (Arora et al., 2017). |
| `maximal_marginal_relevance` | function | `(relevance, similarity, k=None, lambda_=0.5)` | Order items so that each is relevant and unlike those before it (MMR). |
| `reciprocal_rank_fusion` | function | `(rankings, k=60)` | Join several rankings into one by rank alone (Cormack et al., 2009). |
| `rm3` | function | `(model, query, n_docs=10, n_terms=10, original_weight=0.5)` | Expand a query with the words of its best documents (RM3). |
| `rocchio` | function | `(query, relevant, nonrelevant=None, alpha=1.0, beta=0.75, gamma=0.15)` | Move a query vector towards relevant documents (Rocchio, 1971). |
| `textrank_keywords` | function | `(tokens, window=4, top_k=5, damping=0.85)` | Extract keywords by running PageRank on a word CO-OCCURRENCE graph. |
| `textrank_summary` | function | `(sentences, top_k=3, damping=0.85)` | Extractive summarisation: PageRank over a sentence-SIMILARITY graph. |
| `topic_coherence` | function | `(topics, documents, top_n=10)` | UMass coherence: do a topic's top words actually CO-OCCUR in the corpus? |

---
[← nupyml.timeseries](timeseries.md) · [Home](../index.md) · [nupyml.tree →](tree.md)
