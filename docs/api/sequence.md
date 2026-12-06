# nupyml.sequence
<!-- agent-hint
covers: public classes and functions of nupyml.sequence, with signatures
source: nupyml/sequence/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

2 classes and 9 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `LinearChainCRF` | class | `(n_states, learning_rate=0.1, n_epochs=50, l2=0.01, random_state=None)` | A conditional random field over a chain, trained by gradient ascent. |
| `StructuredPerceptron` | class | `(n_states, n_epochs=20, average=True, random_state=None)` | The CRF's cheap cousin: perceptron updates over whole sequences. |
| `damerau_levenshtein` | function | `(a, b)` | Levenshtein plus TRANSPOSITION of two adjacent characters as one edit. |
| `dtw_distance` | function | `(a, b, window=None)` | Dynamic time warping: the cost of the best NONLINEAR alignment. |
| `dtw_path` | function | `(a, b)` | The warping path itself: which elements of ``a`` map to which of ``b``. |
| `hamming` | function | `(a, b)` | Positionwise mismatches. Requires equal length -- it does NOT realign. |
| `jaro` | function | `(a, b)` | Jaro similarity in [0, 1]: designed for short strings like names. |
| `jaro_winkler` | function | `(a, b, prefix_weight=0.1, max_prefix=4)` | Jaro, boosted for strings that share a PREFIX. |
| `levenshtein` | function | `(a, b)` | Edit distance: fewest single-character insert/delete/substitute edits. |
| `longest_common_subsequence` | function | `(a, b)` | Length of the longest subsequence common to both (not contiguous). |
| `needleman_wunsch` | function | `(a, b, match=1, mismatch=-1, gap=-1)` | Global sequence alignment -- edit distance's twin from bioinformatics. |
