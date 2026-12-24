# nupyml.sequence
<!-- agent-hint
covers: public classes and functions of nupyml.sequence, with signatures
source: nupyml/sequence/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BrillTagger` | class | `(base=None, templates=None, max_rules=200, min_gain=2, min_accuracy=None, cv=None, word_slot=0, n_labels=None)` | Transformation-based tagger over id rows (the id form of the input only). |
| `HMMTagger` | class | `(alpha=1.0, n_features=None, n_labels=None, word_slot=0)` | Bigram HMM tagger over id rows (the id form of the input only). |
| `HashedLinearTagger` | class | `(loss='logistic', l2=1.0, max_iter=100, tol=1e-05, n_features=None, n_labels=None, random_state=None)` | A linear classifier of tokens over hashed, sparse or dense features. |
| `LinearChainCRF` | class | `(solver='lbfgs', l2=1.0, max_iter=100, tol=1e-05, batch_size=512, learning_rate=0.1, n_features=None, n_labels=None, random_state=None)` | A linear-chain CRF over sentences of feature rows. |
| `MEMM` | class | `(l2=1.0, max_iter=100, tol=1e-05, n_features=None, n_labels=None, random_state=None)` | A locally normalised chain, trained with L-BFGS on gold previous labels. |
| `SPRING` | class | `(threshold=inf, metric='sqeuclidean')` | Find the parts of a stream that match a template under dynamic time |
| `StochasticEditDistance` | class | `(max_iter=100, tol=1e-06, pseudocount=0.1)` | Edit distance whose costs are learned from pairs (Ristad and Yianilos, 1998). |
| `StructuredPerceptron` | class | `(max_iter=10, n_features=None, n_labels=None, random_state=None)` | Averaged structured perceptron: one Viterbi and one update per sentence. |
| `TriangularChainCRF` | class | `(l2=1.0, max_iter=100, tol=1e-05, restrict_labels=True, n_features=None, n_labels=None)` | A CRF that labels the intent of a sentence and the slot of each token. |
| `damerau_levenshtein` | function | `(a, b, restricted=True)` | Levenshtein plus TRANSPOSITION of two adjacent characters as one edit. |
| `default_templates` | function | `(word_slot=0)` | The templates that ``templates=None`` gives, in order. |
| `dtw_distance` | function | `(a, b, window=None)` | Dynamic time warping: the cost of the best NONLINEAR alignment. |
| `dtw_path` | function | `(a, b)` | The warping path itself: which elements of ``a`` map to which of ``b``. |
| `hamming` | function | `(a, b)` | Positionwise mismatches. Requires equal length -- it does NOT realign. |
| `jaro` | function | `(a, b)` | Jaro similarity in [0, 1]: designed for short strings like names. |
| `jaro_winkler` | function | `(a, b, prefix_weight=0.1, max_prefix=4)` | Jaro, boosted for strings that share a PREFIX. |
| `levenshtein` | function | `(a, b)` | Edit distance: fewest single-character insert/delete/substitute edits. |
| `longest_common_subsequence` | function | `(a, b)` | Length of the longest subsequence common to both (not contiguous). |
| `needleman_wunsch` | function | `(a, b, match=1, mismatch=-1, gap=-1)` | Global sequence alignment -- edit distance's twin from bioinformatics. |

---
[← nupyml.semi_supervised](semi_supervised.md) · [Home](../index.md) · [nupyml.signal →](signal.md)
