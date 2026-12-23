# nupyml.embed
<!-- agent-hint
covers: public classes and functions of nupyml.embed, with signatures
source: nupyml/embed/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

31 classes and 2 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BPETokenizer` | class | `(vocab_size=100, end_of_word='</w>')` | Byte-Pair Encoding: merge the most frequent adjacent pair, repeatedly. |
| `CategoricalVectorizer` | class | `()` | One-hot encode a list of categorical feature DICTS. |
| `ComplEx` | class | `(n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5, batch_size=128, loss='logistic', margin=1.0, weight_decay=0.0, random_state=None)` | DistMult with complex vectors: ``Re(sum(h * r * conj(t)))``. |
| `DistMult` | class | `(n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5, batch_size=128, loss='margin', margin=1.0, weight_decay=0.0, random_state=None)` | The score is ``sum(h * r * t)``: a diagonal bilinear form. |
| `EntityEmbeddingEncoder` | class | `(embedding_dim=4, hidden=(32,), epochs=150, lr=0.01, batch_size=32, random_state=None)` | Learned dense vectors for high-cardinality categorical COLUMNS. |
| `FastText` | class | `(dim=32, min_n=3, max_n=5, bucket=2000, epochs=20, lr=0.025, n_negative=5, window=2, random_state=None)` | Word vectors from character n-grams, with a vector for each unseen word (Bojanowski et al., 2017). |
| `GloVe` | class | `(n_dim=50, window=5, x_max=100, alpha=0.75, learning_rate=0.05, n_epochs=50, min_count=1, random_state=None)` | Global Vectors: factor the log co-occurrence matrix. |
| `GraRep` | class | `(dim=16, max_order=3, beta=None)` | Preserve k-STEP proximity, one order at a time (Cao et al., 2015). |
| `GraphWave` | class | `(scales=(1.0,), n_samples=10, sample_max=2.0)` | Embed a node's structural ROLE from heat diffusion (Donnat et al., 2018). |
| `HNSW` | class | `(M=8, ef=32, random_state=None)` | A navigable graph index for fast approximate nearest neighbours |
| `HOPE` | class | `(dim=16, beta=0.01)` | High-Order Proximity preserved Embedding, asymmetry and all (Ou et al., 2016). |
| `HashEmbedding` | class | `(pool_size=64, dim=16, n_hashes=2, random_state=0)` | Embed an UNBOUNDED vocabulary into a fixed pool (Tito Svenstrup, 2017). |
| `IVFPQIndex` | class | `(n_cells=16, n_probe=3, n_subvectors=4, n_codes=64, random_state=None)` | Coarse partitioning + product quantisation for billion-scale ANN (Jégou, 2011). |
| `Item2Vec` | class | `(dim=32, epochs=20, lr=0.025, n_negative=5, random_state=None)` | word2vec's skip-gram applied to ITEM sets (Barkan & Koenigstein, 2016). |
| `LSHIndex` | class | `(n_bits=12, n_tables=8, random_state=None)` | Find near neighbours WITHOUT comparing to everything (Indyk & Motwani, 1998). |
| `LabelGuidedEmbeddings` | class | `(hidden=(32,), embedding_size=8, epochs=150, lr=0.01, batch_size=32, random_state=None)` | Embed categorical dicts via a label-trained MLP's hidden layer. |
| `LorentzEmbedding` | class | `(dim=2, epochs=100, lr=0.5, n_negative=5, random_state=None)` | Embed a HIERARCHY in hyperbolic space, the STABLE way (Nickel & Kiela, 2018). |
| `NetMF` | class | `(dim=16, window=3, negative=1.0)` | DeepWalk/node2vec are secretly MATRIX FACTORISATION (Qiu et al., 2018). |
| `PersonalizedPageRankEmbedding` | class | `(dim=16, alpha=0.15)` | Embed a node by WHERE a walk from it lands (Tsitsulin et al., 2018). |
| `PoincareEmbedding` | class | `(dim=2, epochs=100, lr=0.1, n_negative=5, random_state=None)` | Embed a HIERARCHY in HYPERBOLIC space (Nickel & Kiela, 2017). |
| `RESCAL` | class | `(n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5, batch_size=128, loss='margin', margin=1.0, weight_decay=0.0, random_state=None)` | The score is ``h.T @ M_r @ t`` with one full matrix per relation. |
| `RotatE` | class | `(n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5, batch_size=128, loss='logistic', margin=6.0, weight_decay=0.0, random_state=None)` | A relation is a rotation in the complex plane: ``-sum \|h * e^(i r) - t\|``. |
| `SDNE` | class | `(dim=16, hidden=64, epochs=200, lr=0.01, alpha=0.2, beta=5.0, random_state=None)` | Embed a graph with a DEEP autoencoder on its adjacency (Wang et al., 2016). |
| `Sent2Vec` | class | `(dim=64, epochs=5, lr=0.05, n_negative=5, min_count=1, random_state=None)` | A sentence embedding is the AVERAGE of learned word vectors (Pagliardini, 2018). |
| `SphericalTextEmbedding` | class | `(dim=64, window=5, epochs=5, lr=0.1, n_negative=5, min_count=1, random_state=None)` | Train word vectors on the SPHERE, where cosine is the native metric (Meng et al., 2019). |
| `StarSpace` | class | `(dim=32, epochs=20, lr=0.05, margin=0.1, n_negative=5, random_state=None)` | Embed EVERYTHING into one space and compare by similarity (Wu et al., 2018). |
| `TransE` | class | `(n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5, batch_size=128, loss='margin', margin=1.0, weight_decay=0.0, norm=1, random_state=None)` | A relation is a translation: the score is ``-\|h + r - t\|``. |
| `Word2Vec` | class | `(n_dim=50, window=2, negative=5, learning_rate=0.025, n_epochs=5, min_count=1, random_state=None)` | Skip-gram with negative sampling: predict a word's neighbours. |
| `WordPieceTokenizer` | class | `(vocab_size=100, continuation='##')` | WordPiece: like BPE, but merge by LIKELIHOOD gain, not raw frequency. |
| `feature_hashing` | function | `(records, n_features=256, seed=0)` | Vectorise arbitrary features into a fixed size by HASHING (Weinberger, 2009). |
| `metapath2vec` | class | `(metapath, n_dim=16, n_walks=20, walk_length=40, window=5, epochs=5, random_state=None)` | Embed a HETEROGENEOUS graph by walking typed paths (Dong et al., 2017). |
| `ppmi_svd` | function | `(sentences, dim=50, window=2, smoothing=0.75)` | Count-based word vectors: PPMI matrix truncated by SVD. |
| `struc2vec` | class | `(n_dim=16, n_walks=20, walk_length=20, window=5, n_hops=2, epochs=5, random_state=None)` | Embed nodes by their structural ROLE, not their location (Ribeiro, 2017). |

---
[← nupyml.dummy](dummy.md) · [Home](../index.md) · [nupyml.encoders →](encoders.md)
