# Pattern Mining & Search

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.patterns` — tested in `test/test_patterns2.py`

- `apriori` — Level-wise frequent-itemset mining.
- `fpgrowth` — FP-Growth: mine frequent itemsets WITHOUT generating candidates.
- `eclat` — ECLAT: mine by intersecting TRANSACTION-ID sets.
- `association_rules` — Turn frequent itemsets into rules A => B, scored by confidence AND lift.
- `prefixspan` — Mine frequent SUBSEQUENCES by growing prefixes (Pei et al., 2001).
- `gsp` — Mine frequent SUBSEQUENCES level by level (Srikant & Agrawal, 1996).
- `high_utility_itemsets` — Mine itemsets by total UTILITY, where frequency misses the point (Yao et al., 2004).
- `frequent_subgraphs` — Find connected subgraphs recurring across many graphs (Yan & Han's gSpan, 2002).

## `nupyml.search` — tested in `test/test_scale_search.py`

- `LSHForest` — A convenience alias: an LSH index over random projections.
- `MinHashLSH` — LSH for SETS: banded MinHash signatures for near-duplicate detection.
- `RandomProjectionLSH` — LSH for Euclidean/cosine space: random hyperplanes as the hash.
- `IVFIndex` — Inverted file index: cluster once, then search only nearby clusters.
- `ProductQuantizer` — Compress vectors to a few bytes, so distances fit in cache.
- `BloomFilter` — Set membership with NO false negatives, in a bit array.
- `CountMinSketch` — Approximate frequency counts, always an OVER-estimate.
- `HyperLogLog` — Count DISTINCT items in kilobytes, however many billions there are.
- `ReservoirSampler` — A uniform sample of ``k`` items from a stream of unknown length.
- `TDigest` — Streaming quantiles, accurate at the TAILS where it matters most.
- `MinHash` — Estimate the Jaccard similarity of two SETS from tiny signatures.

_Total public names on this page: 19._
